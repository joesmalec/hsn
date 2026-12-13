"""The reader's short causal convolution (``model.reader_short_conv``,
``docs/amendments/reader_short_conv.md``; opt-in, 12 Dec 2026).

With the key at ``k``, every reader block mixes the output of its ``qkv`` map (the queries, keys
and values before the QK norm and the rotation) along the bytes with a depthwise causal
convolution of width ``k``: ``u_t = y_t + Σ_{j<k} W_j ⊙ y_{t−j}``, ``W`` starting at zero, each
tap reading only a byte of ``t``'s document. These tests check that the default leaves every
configuration hash, memory key, parameter and output as main (a16c5c3) has them, with main's
block and reader code written out here; that the convolution starts as the identity, equals a
written-out computation and reads no later byte and no byte of an earlier document; that windows
read with the carry equal one pass over the stream (the carried inputs ride in the cache); that
HSN-T with its memory and the carry equals the sighted reading with it; that the memory-off model
and the compiled reader compile once and match eager, also in the trainer with three windows a
gradient segment; that the trainer resumes the carried inputs bit for bit; that the gradient
reaches the new weights; the parameters it adds at the 10M arm; and the refusals. The CUDA tests
(``-m cuda``) check the default against main's code on the card, eager and compiled, and train
the recipe's CUDA path with the key: the compiled reader, the fused event block, three windows a
segment, and the CUDA-graph windows of the memory-off and the word-event recipes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pytest
import test_wev_fused_trainer as fused_tests
import torch
import torch.nn.functional as F
from hsn.config import (
    HASH_OMIT_AT_DEFAULT,
    ModelConfig,
    RunConfig,
    canonical_json,
    config_hash,
    load_config,
)
from hsn.device import resolve, seed_everything
from hsn.experiments.spec import config_view, memory_key
from hsn.model.hsn import (
    READER_CACHE_KEYS,
    READER_CONV_KEY,
    WindowCarry,
    reader_cache_keys,
    split_packed_carry,
)
from hsn.model.hsn_t import HSNT
from hsn.model.reader import (
    Cache,
    Reader,
    _attention_bias,
    _check_short,
    _head_norm,
    _keep_tail,
    _ReaderBlock,
    _rotate,
    word_bytes,
    word_ends,
)
from hsn.runner import build_model, make_trainer
from hsn.train import reader_compile as rc
from hsn.train.memory_plan import reader_param_count
from p1_11_support import restore_determinism  # noqa: F401
from p1_15_support import datasets, hsn_config
from test_hsn_t import CUT_C, _model, _reader_cfg
from test_p2_8_compile import _release_compiled_state  # noqa: F401
from test_reader_carry import _by_windows, _gap, _pairs_of, _reader, _sliding_visible, _stream
from test_reader_carry_memory import FORMS, _read, _sighted
from test_reader_carry_memory import C as MEMORY_C
from test_reader_carry_memory import _stream as _memory_stream
from test_reader_compile import KEY as READER_COMPILE
from test_reader_compile import _small as _small_compiled
from test_reader_compile import aot_reader, reference_block  # noqa: F401
from test_reader_qk_norm import (
    CONFIGS,
    MAIN_HASHES,
    MAIN_LAYOUTS,
    MAIN_MEMORY_KEYS,
    PROTOCOL,
    _layout,
)
from test_reader_top_words import _text_stream
from test_tbptt_windows import HSNT as HSNT_RECIPE
from test_tbptt_windows import STREAM, _assert_equal, _long_datasets, _trainer
from test_word_cells import _text_datasets
from test_write_events import NGRAM, STE
from torch import Tensor

pytestmark = pytest.mark.usefixtures("restore_determinism")

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO / "configs" / "experiments"
NOMEM = EXPERIMENTS / "hsn_t_nomem.yaml"
RECIPE_A6 = EXPERIMENTS / "hsn_recipe_a6.yaml"
WORDS_CARRY = EXPERIMENTS / "hsn_t_memory_words_carry.yaml"
QK_RECIPE = EXPERIMENTS / "hsn_t_memory_words_carry_bal_qk.yaml"
MEMORY = EXPERIMENTS / "hsn_t_memory.yaml"
CARRY_RECIPE = EXPERIMENTS / "hsn_t_memory_carry.yaml"
READER_LM = REPO / "configs" / "baselines" / "reader_w64l2.yaml"
TRANSFORMER = REPO / "configs" / "baselines" / "transformer_2m.yaml"
GRU = REPO / "configs" / "baselines" / "gru_2m.yaml"
#: the top0 reader of the text runs on a memory-off recipe
TOP0 = ("model.reader_width=160", "model.reader_layers=4", "model.reader_rotary_pairs=[20,20,20,0]")
K = 4  # the width the amendment is for (Gated DeltaNet's d_conv)
CONV = f"model.reader_short_conv={K}"
#: the 10M arm of fields_27k_scale10_d128.yaml (d128L6, code native) on the CPU profile
ARM_10M = (
    "data.dataset=fields_code_native",
    "data.manifest=data/fields_code_native/manifest.json",
    "data.tasks=[fields_code_native]",
    "data.variants=[out_of_range]",
    "model.word_contexts=[0,6,15]",
    "model.word_cells=hash",
    "model.word_cells_value=word",
    "model.n_units=2",
    "model.reader_width=320",
    "model.d=128",
    "model.reader_layers=6",
    "model.reader_rotary_pairs=[40,40,40,40,40,0]",
    "model.reader_qk_norm=[false,false,false,false,false,true]",
)
#: the 10M arm's trainable parameters on main (the spec's header)
ARM_10M_PARAMS = 9_771_195


def _conv_parameters(module: torch.nn.Module) -> dict[str, Tensor]:
    return {n: p for n, p in module.named_parameters() if n.endswith("short_conv.weight")}


# --------------------------------------------------------------------------------------------------
# Main's block and reader, written out (python/hsn/model/reader.py at a16c5c3)
# --------------------------------------------------------------------------------------------------


def _main_project(self: _ReaderBlock, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``_ReaderBlock._project`` as main has it."""
    B, T, w = x.shape
    q, k, v = self.qkv(self.norm_attn(x)).split(w, dim=-1)
    q = q.view(B, T, self.heads, -1).transpose(1, 2)
    k = k.view(B, T, self.heads, -1).transpose(1, 2)
    v = v.view(B, T, self.heads, -1).transpose(1, 2)
    if self.q_norm is not None and self.k_norm is not None:
        q, k = _head_norm(q, self.q_norm), _head_norm(k, self.k_norm)
    return q, k, v


def _main_block_forward(
    self: _ReaderBlock, x: Tensor, mask: Tensor | None, cos: Tensor | None, sin: Tensor | None
) -> Tensor:
    """``_ReaderBlock.forward`` as main has it."""
    B, T, w = x.shape
    q, k, v = self._project(x)
    if cos is not None and sin is not None:
        if self.rotate_in == "parameters":
            working = q.dtype
            q = _rotate(q.to(cos.dtype), cos, sin).to(working)
            k = _rotate(k.to(cos.dtype), cos, sin).to(working)
        else:
            cos, sin = cos.to(q.dtype), sin.to(q.dtype)
            q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
    if mask is None:
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + self.proj(attn.transpose(1, 2).reshape(B, T, w))
    out: Tensor = x + self.fc_out(F.gelu(self.fc_in(self.norm_mlp(x))))
    return out


def _main_block_forward_carry(
    self: _ReaderBlock,
    x: Tensor,
    mask: Tensor,
    cos: Tensor | None,
    sin: Tensor | None,
    keys: Tensor,
    values: Tensor,
    word_keys: Tensor | None = None,
    word_values: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """``_ReaderBlock.forward_carry`` as main has it."""
    B, T, w = x.shape
    C = keys.shape[2]
    q, k, v = self._project(x)
    all_k = torch.cat([keys.to(k.dtype), k], dim=2)
    all_v = torch.cat([values.to(v.dtype), v], dim=2)
    if cos is not None and sin is not None:
        if self.rotate_in == "parameters":
            working = q.dtype
            q = _rotate(q.to(cos.dtype), cos[C:], sin[C:]).to(working)
            all_k = _rotate(all_k.to(cos.dtype), cos, sin).to(working)
        else:
            cos, sin = cos.to(q.dtype), sin.to(q.dtype)
            q, all_k = _rotate(q, cos[C:], sin[C:]), _rotate(all_k, cos, sin)
    if word_keys is not None and word_values is not None:
        all_k = torch.cat([all_k, word_keys.to(all_k.dtype)], dim=2)
        all_v = torch.cat([all_v, word_values.to(all_v.dtype)], dim=2)
    attn = F.scaled_dot_product_attention(q, all_k, all_v, attn_mask=mask)
    x = x + self.proj(attn.transpose(1, 2).reshape(B, T, w))
    out: Tensor = x + self.fc_out(F.gelu(self.fc_in(self.norm_mlp(x))))
    return out, k, v


def _main_reader_forward(
    self: Reader,
    tokens: Tensor,
    reset: Tensor,
    short: tuple[Tensor, int] | None = None,
    *,
    blank: Tensor | None = None,
    unknown: Tensor | None = None,
) -> Tensor:
    """``Reader.forward`` as main has it (its argument checks left out)."""
    x = self._embed(tokens, blank, unknown)
    T = int(tokens.shape[1])
    cos: Tensor | None
    sin: Tensor | None
    if self.pos is not None:
        x = x + self.pos[:T]
        cos = sin = None
    else:
        cos, sin = self._rotation(T, x)
    mask: Tensor | None
    if self.causal:
        torch._assert_async(reset[:, 1:].any().logical_not(), "causal")
        mask = None
    else:
        mask = _attention_bias(self.attention_mask(reset, short), x)
    for i, block in enumerate(self.blocks):
        block_cos, block_sin = self._block_rotation(self._block_pairs[i], cos, sin)
        x = block(x, mask, block_cos, block_sin)
    out: Tensor = self.norm(x)
    return out


def _main_reader_read(
    self: Reader,
    tokens: Tensor,
    reset: Tensor,
    cache: Cache,
    short: tuple[Tensor, int] | None = None,
    *,
    blank: Tensor | None = None,
    unknown: Tensor | None = None,
) -> tuple[Tensor, Cache]:
    """``Reader.read`` as main has it (its argument checks left out)."""
    B, T = (int(n) for n in tokens.shape)
    cache = self.check_cache(cache, B)
    keys, values, valid = cache[:3]
    C, N = self.carry, self.top_words
    if short is not None:
        _check_short(short, B, T)
    x = self._embed(tokens, blank, unknown)
    cos_all, sin_all = self._rotation(max(T, C + 1), x)
    cos = torch.cat([cos_all[1 : C + 1].flip(0), cos_all[:T]])
    sin = torch.cat([-sin_all[1 : C + 1].flip(0), sin_all[:T]])
    mask = self.carry_mask(reset, valid, short)
    word_keys = word_values = None
    top_mask = mask
    if N:
        word_keys, word_values, word_valid, word_pos, last_letter = cache[3:]
        ends = word_ends(tokens, reset, last_letter)
        window_words, cached_words = self.word_masks(reset, ends, word_valid, word_pos)
        spans = mask[:, 0]
        window_reads = spans[:, :, C:] | window_words
        top_mask = torch.cat([spans[:, :, :C], window_reads, cached_words], dim=-1)[:, None]
    mask = _attention_bias(mask, x)
    top_mask = _attention_bias(top_mask, x) if N else mask
    kept_keys: list[Tensor] = []
    kept_values: list[Tensor] = []
    top = len(self.blocks) - 1
    for i, module in enumerate(self.blocks):
        block = cast(_ReaderBlock, module)
        block_cos, block_sin = self._block_rotation(self._block_pairs[i], cos, sin)
        words = N > 0 and i == top
        x, k, v = block.forward_carry(
            x,
            top_mask if words else mask,
            block_cos,
            block_sin,
            keys[i],
            values[i],
            word_keys if words else None,
            word_values if words else None,
        )
        kept_keys.append(_keep_tail(keys[i], k, C, dim=2))
        kept_values.append(_keep_tail(values[i], v, C, dim=2))
    segment = reset.to(torch.int64).cumsum(dim=1)
    last = segment[:, -1:]
    still = valid & (last == 0)
    valid_next = _keep_tail(still, segment == last, C, dim=1).contiguous()
    out: Tensor = self.norm(x)
    kept: Cache = (
        torch.stack(kept_keys).detach(),
        torch.stack(kept_values).detach(),
        valid_next,
    )
    if N:
        assert word_keys is not None and word_values is not None
        index = torch.arange(T, device=tokens.device)
        position = torch.cat([word_pos, index.expand(B, T)], dim=1)
        ok = torch.cat([word_valid & (last == 0), ends & (segment == last)], dim=1)
        pick = torch.where(ok, position, -(2**62)).topk(N, dim=1).indices
        ok_next = ok.gather(1, pick)
        pos_next = torch.where(ok_next, position.gather(1, pick) - T, -(2**62))
        rows = pick[:, None, :, None].expand(-1, self.heads, -1, word_keys.shape[-1])
        all_keys = torch.cat([word_keys, k.to(word_keys.dtype)], dim=2)
        all_values = torch.cat([word_values, v.to(word_values.dtype)], dim=2)
        kept += (
            all_keys.gather(2, rows).detach(),
            all_values.gather(2, rows).detach(),
            ok_next,
            pos_next,
            word_bytes(tokens[:, -1]),
        )
    return out, kept


def _use_mains_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_ReaderBlock, "_project", _main_project)
    monkeypatch.setattr(_ReaderBlock, "forward", _main_block_forward)
    monkeypatch.setattr(_ReaderBlock, "forward_carry", _main_block_forward_carry)
    monkeypatch.setattr(Reader, "forward", _main_reader_forward)
    monkeypatch.setattr(Reader, "read", _main_reader_read)


# --------------------------------------------------------------------------------------------------
# The convolution and the reader, written out (independent references)
# --------------------------------------------------------------------------------------------------


def _conv_direct(y: Tensor, weight: Tensor, reset: Tensor) -> Tensor:
    """``u_t = y_t + Σ_j W_j ⊙ y_{t−j}`` over a whole stream ``y [B, S, ch]``, written as loops:
    tap ``j`` reads ``y_{t−j}`` when ``t − j`` is at or after the start of ``t``'s document."""
    B, S, _ = y.shape
    out = y.clone()
    for b in range(B):
        start = 0
        for t in range(S):
            if bool(reset[b, t]):
                start = t
            for j in range(weight.shape[1]):
                if t - j >= start:
                    out[b, t] = out[b, t] + weight[:, j] * y[b, t - j]
    return out


def _direct(reader: Reader, tokens: Tensor, reset: Tensor, visible: Tensor) -> Tensor:
    """The reader with the key over a whole stream in one pass, written out: every block's
    ``qkv`` output convolved (:func:`_conv_direct`), the enabled blocks' queries and keys
    normalised, rotated by their position in the stream, the attention over the keys
    ``visible [B, S, S]`` names, softmax and the residual MLP."""
    B, S = tokens.shape
    w, H = reader.width, reader.heads
    half = w // H // 2
    freq = reader.rotary_base ** (-torch.arange(half, dtype=torch.float64) / half)
    angles = torch.arange(S, dtype=torch.float64)[:, None] * freq
    x = reader.emb(tokens)
    for i, block in enumerate(reader.blocks):
        n = _pairs_of(reader, i, half)
        ang = angles.clone()
        ang[:, n:] = 0.0
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        y = block.qkv(block.norm_attn(x))
        assert block.short_conv is not None
        q, k, v = _conv_direct(y, block.short_conv.weight, reset).split(w, dim=-1)
        q, k, v = (t.view(B, S, H, -1).transpose(1, 2) for t in (q, k, v))
        if block.q_norm is not None and block.k_norm is not None:
            eps = block.norm_attn.eps
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + eps) * block.q_norm.weight
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + eps) * block.k_norm.weight
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        weights = scores.masked_fill(~visible[:, None], -math.inf).softmax(dim=-1)
        x = x + block.proj((weights @ v).transpose(1, 2).reshape(B, S, w))
        x = x + block.fc_out(F.gelu(block.fc_in(block.norm_mlp(x))))
    out: Tensor = reader.norm(x)
    return out


def _whole(reset: Tensor, span: int | None = None) -> Tensor:
    """Bool ``[B, S, S]``: the document-causal mask, with a span when given."""
    S = reset.shape[1]
    index = torch.arange(S)
    segment = reset.cumsum(dim=1)
    seen = (segment[:, :, None] == segment[:, None, :]) & (index[:, None] >= index[None, :])
    if span is not None:
        seen = seen & (index[:, None] - index[None, :] < span)
    return seen


# --------------------------------------------------------------------------------------------------
# The default: main's hashes, memory keys, parameters and outputs
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_default_keeps_mains_hashes_and_memory_keys(name: str) -> None:
    assert "model.reader_short_conv" in HASH_OMIT_AT_DEFAULT
    assert ModelConfig().reader_short_conv == 0
    path, overrides = CONFIGS[name]
    base = load_config(path, list(overrides))
    assert config_hash(base) == MAIN_HASHES[name]
    assert "reader_short_conv" not in json.loads(canonical_json(base))["model"]
    assert "reader_short_conv" not in config_view(base).get("model", {})
    named = load_config(path, [*overrides, "model.reader_short_conv=0"])
    assert config_hash(named) == config_hash(base) and config_view(named) == config_view(base)
    assert memory_key(base, "none", PROTOCOL) == MAIN_MEMORY_KEYS[name]
    assert memory_key(named, "none", PROTOCOL) == MAIN_MEMORY_KEYS[name]
    if base.model.reader == "none":
        return
    cfg = load_config(path, [*overrides, CONV])
    assert config_hash(cfg) != config_hash(base)
    assert config_view(cfg)["model"]["reader_short_conv"] == K
    assert memory_key(cfg, "none", PROTOCOL) != MAIN_MEMORY_KEYS[name]


@pytest.mark.parametrize("name", list(MAIN_LAYOUTS))
def test_the_default_keeps_mains_parameters_and_the_key_adds_the_taps(name: str) -> None:
    """The same names, shapes and state-dict keys as main; the key adds one ``[3 w, k]`` weight
    of zeros to every block and nothing else: every other parameter starts as without it."""
    path, overrides = CONFIGS[name]
    cfg = load_config(path, list(overrides))
    seed_everything(0)
    base = build_model(cfg)
    assert _layout(base) == MAIN_LAYOUTS[name] and not _conv_parameters(base)
    on = load_config(path, [*overrides, CONV])
    seed_everything(0)
    model = build_model(on)
    extra = _conv_parameters(model)
    w, layers = cfg.model.reader_width, cfg.model.reader_layers
    assert len(extra) == layers
    assert all(p.shape == (3 * w, K) and not bool(p.any()) for p in extra.values())
    plain = dict(base.named_parameters())
    rest = {n: p for n, p in model.named_parameters() if n not in extra}
    assert list(rest) == list(plain) and all(torch.equal(rest[n], plain[n]) for n in plain)
    added = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters())
    assert added == layers * 3 * w * K
    assert reader_param_count(on.model) - reader_param_count(cfg.model) == added
    if isinstance(model, HSNT):
        assert model.param_report()["reader"] == reader_param_count(on.model)


#: the reader paths of the default's bit-for-bit test: the keys and whether the cache is read
PATHS: list[dict[str, object]] = [
    {},
    {"reader_rotary_pairs": [4, 2, 0]},
    {"reader_rotary_dtype": "parameters"},
    {"reader_position": "learned"},
    {"reader_span": 5},
    {"reader_mask": "causal"},
    {"reader_qk_norm": [False, False, True]},
    {"reader_carry": 6},
    {"reader_carry": 6, "reader_qk_norm": True},
    {"reader_carry": 6, "reader_rotary_pairs": [4, 4, 0], "reader_top_words": 3},
]


def _default_run(
    reader: Reader, keys: dict[str, object], device: str, autocast: bool
) -> tuple[Tensor, list[Tensor]]:
    tokens, reset = _text_stream(2, 24, 3)
    tokens, reset = tokens.to(device), reset.to(device)
    if keys.get("reader_mask") == "causal":
        reset = torch.zeros_like(reset)
        reset[0, 0] = True
    dtype = torch.bfloat16
    with torch.no_grad(), torch.autocast(device, dtype=dtype, enabled=autocast):
        if not reader.carry:
            return reader(tokens, reset), []
        cache = reader.init_cache(2, device)
        assert cache is not None
        outs = []
        for lo in range(0, 24, 8):
            out, cache = reader.read(tokens[:, lo : lo + 8], reset[:, lo : lo + 8], cache)
            outs.append(out)
        return torch.cat(outs, dim=1), list(cache)


def _assert_default_is_mains(
    keys: dict[str, object], device: str, autocast: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = _reader(torch.float32, **keys).to(device)
    assert reader.short_conv == 0 and not _conv_parameters(reader)
    got, got_cache = _default_run(reader, keys, device, autocast)
    with monkeypatch.context() as patch:
        _use_mains_code(patch)
        want, want_cache = _default_run(reader, keys, device, autocast)
    assert got.dtype == want.dtype and torch.equal(got, want)
    assert len(got_cache) == len(want_cache)
    for a, b in zip(got_cache, want_cache, strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.parametrize("keys", PATHS)
@pytest.mark.parametrize("autocast", [False, True], ids=["float32", "bf16_autocast"])
def test_the_default_reader_is_mains_computation_bit_for_bit(
    keys: dict[str, object], autocast: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the default every reader path runs main's computation (main's block and reader code,
    written out above), bit for bit, in float32 and under bf16 autocast: the output and the
    cache."""
    _assert_default_is_mains(keys, "cpu", autocast, monkeypatch)


@pytest.mark.parametrize("form", ["per_byte", "word_events"])
def test_the_default_hsn_t_with_its_memory_is_mains(
    form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HSN-T with its memory and the carry: the key absent or 0 builds the same model, and three
    windows give main's logits and carries, bit for bit; the carry is main's three tensors."""
    cfg = _reader_cfg(f"model.reader_carry={MEMORY_C}", STE, CUT_C, *NGRAM, *FORMS[form])
    named = _reader_cfg(
        f"model.reader_carry={MEMORY_C}",
        STE,
        CUT_C,
        *NGRAM,
        *FORMS[form],
        "model.reader_short_conv=0",
    )
    assert (
        config_hash(named) == config_hash(cfg) and reader_cache_keys(cfg.model) == READER_CACHE_KEYS
    )
    model = _model(cfg).eval()
    stream = _memory_stream(cfg, 3)
    got, got_carries = _read(model, stream, cfg.train.unroll)
    with monkeypatch.context() as patch:
        _use_mains_code(patch)
        want, want_carries = _read(model, stream, cfg.train.unroll)
    assert torch.equal(got, want)
    for a, b in zip(got_carries, want_carries, strict=True):
        assert isinstance(a, WindowCarry) and isinstance(b, WindowCarry) and len(a.reader) == 3
        _assert_equal(tuple(a.reader), tuple(b.reader), "carry")


# --------------------------------------------------------------------------------------------------
# The convolution
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "keys", [{}, {"reader_carry": 6}, {"reader_qk_norm": [False, False, True]}]
)
@pytest.mark.parametrize("autocast", [False, True], ids=["float32", "bf16_autocast"])
def test_the_convolution_starts_as_the_identity(keys: dict[str, object], autocast: bool) -> None:
    """With its taps at their start (zero) the reader computes what the reader without the key
    computes, bit for bit, from the same other weights: the output, and the cache's keys and
    values."""
    cfg = ModelConfig(reader="transformer", reader_width=16, reader_heads=2, reader_layers=3)
    base = Reader(cfg.model_copy(update=keys), seed=0)
    conv = Reader(cfg.model_copy(update={**keys, "reader_short_conv": K}), seed=0)
    assert all(not bool(p.any()) for p in _conv_parameters(conv).values())
    others = dict(conv.named_parameters())
    assert all(torch.equal(p, others[n]) for n, p in base.named_parameters())
    a, a_cache = _default_run(base, keys, "cpu", autocast)
    b, b_cache = _default_run(conv, keys, "cpu", autocast)
    assert torch.equal(a, b)
    assert len(b_cache) == len(a_cache) + (1 if base.carry else 0)
    for x, y in zip(a_cache, b_cache[: len(a_cache)], strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize("k", [2, 3, K])
def test_the_whole_window_is_the_direct_computation(k: int) -> None:
    """A window with document starts inside it and rows that go on from a window before (whose
    first positions read zeros before the window): the reader equals the written-out
    computation, with and without a span, with the QK norm and the unrotated top block."""
    keys = {"reader_short_conv": k, "reader_qk_norm": [True, False, True]}
    for pairs in (None, [4, 4, 0]):
        reader = _reader(reader_rotary_pairs=pairs, **keys)
        assert all(bool(p.any()) for p in _conv_parameters(reader).values())
        tokens, reset = _stream(3, 20, 5, resets=0.1)
        reset[1, 0] = False  # a row that goes on from a window before
        reset[2, 7] = True
        with torch.no_grad():
            assert (
                _gap(reader(tokens, reset), _direct(reader, tokens, reset, _whole(reset))) <= 1e-11
            )
            reader.span = 4
            got = reader(tokens, reset)
            assert _gap(got, _direct(reader, tokens, reset, _whole(reset, 4))) <= 1e-11


def test_the_convolution_reads_its_last_k_bytes_of_the_document() -> None:
    """One block that reads itself alone (span 1): ``c_t`` is a function of ``x_{t−k+1} …
    x_t`` of ``t``'s document. A change at ``t − k + 1`` changes it, at ``t − k`` it does not,
    a later byte never does, and nothing before a document start reaches past it."""
    reader = _reader(layers=1, reader_span=1, reader_short_conv=K)
    tokens, _ = _stream(2, 16, 1)
    reset = torch.zeros(2, 16, dtype=torch.bool)
    reset[:, 0] = True
    reset[1, 8] = True
    t = 11
    with torch.no_grad():
        out = reader(tokens, reset)
        for s, moves in ((t - K, False), (t - K + 1, True), (t + 1, False)):
            other = tokens.clone()
            other[:, s] = (other[:, s] + 7) % 256
            changed = reader(other, reset)
            assert torch.equal(changed[0, t], out[0, t]) != moves, s
        # row 1: its document starts at 8, so the bytes before 8 do not reach t = 9
        other = tokens.clone()
        other[1, :8] = (other[1, :8] + 7) % 256
        changed = reader(other, reset)
        assert torch.equal(changed[1, 8:], out[1, 8:])
        assert _gap(changed[0], out[0]) == 0.0


@pytest.mark.parametrize("carry", [0, 6], ids=["window", "carried"])
def test_no_later_byte_is_read(carry: int) -> None:
    reader = _reader(reader_carry=carry, reader_short_conv=K)
    tokens, reset = _stream(3, 32, 9)
    t0 = 13
    later = tokens.clone()
    later[:, t0:] = (later[:, t0:] + 11) % 256
    with torch.no_grad():
        if carry:
            out, changed = (
                _by_windows(reader, tokens, reset, 8),
                _by_windows(reader, later, reset, 8),
            )
        else:
            out, changed = reader(tokens, reset), reader(later, reset)
    assert torch.equal(changed[:, :t0], out[:, :t0])
    assert _gap(changed[:, t0:], out[:, t0:]) > 1e-6


# --------------------------------------------------------------------------------------------------
# The carry: windows read as one pass
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("T", "C"), [(8, 8), (8, 3), (5, 12), (2, 3), (1, 5), (48, 8)])
@pytest.mark.parametrize("k", [2, K])
@pytest.mark.parametrize("pairs", [None, [4, 2, 0]])
def test_windows_with_the_carry_equal_one_pass(T: int, C: int, k: int, pairs: object) -> None:
    """The stream read window by window with the cache (windows shorter than the convolution
    included, so that its carried inputs span several windows) equals the reader of
    ``reader_span = C + 1`` over the whole stream in one pass, and the written-out
    computation; documents start inside windows and at their first column."""
    keys = {
        "reader_short_conv": k,
        "reader_rotary_pairs": pairs,
        "reader_qk_norm": [False, True, True],
    }
    reader = _reader(reader_carry=C, **keys)
    span = _reader(reader_span=C + 1, **keys)
    span.load_state_dict(reader.state_dict())
    tokens, reset = _stream(3, 48, 7)
    reset[1, 16] = reset[2, 8] = reset[2, 9] = True
    with torch.no_grad():
        got = _by_windows(reader, tokens, reset, T)
        one = span(tokens, reset)
        direct = _direct(reader, tokens, reset, _sliding_visible(reset, C))
    assert _gap(got, one) <= 1e-11
    assert _gap(got, direct) <= 1e-11


def test_the_cache_holds_the_inputs_of_the_last_positions() -> None:
    """The cache's last tensor is every block's ``qkv`` output at the window's last ``k − 1``
    positions, detached, in the parameters' dtype; its validity is the cache's last ``k − 1``
    slots."""
    C = 6
    reader = _reader(torch.float32, reader_carry=C, reader_short_conv=K).train()
    tokens, reset = _stream(2, 10, 4, 0.0)
    cache = reader.init_cache(2, "cpu")
    assert cache is not None and len(cache) == 4 and cache[3].shape == (3, 2, K - 1, 48)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, kept = reader.read(tokens, reset, cache)
    assert out.requires_grad and not kept[3].requires_grad and kept[3].dtype == torch.float32
    x = reader.emb(tokens)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i, module in enumerate(reader.blocks):
            block = cast(_ReaderBlock, module)
            y = block.qkv(block.norm_attn(x))
            assert torch.equal(kept[3][i], y[:, -(K - 1) :].float())
            x = _reader_block_step(reader, i, x, tokens, reset, cache)
    reader.check_cache(kept, 2)


def _reader_block_step(
    reader: Reader, i: int, x: Tensor, tokens: Tensor, reset: Tensor, cache: Cache
) -> Tensor:
    """Block ``i`` of :meth:`Reader.read` on ``x`` (the window ``tokens`` after ``cache``)."""
    C = reader.carry
    T = int(tokens.shape[1])
    cos_all, sin_all = reader._rotation(max(T, C + 1), x)
    cos = torch.cat([cos_all[1 : C + 1].flip(0), cos_all[:T]])
    sin = torch.cat([-sin_all[1 : C + 1].flip(0), sin_all[:T]])
    block_cos, block_sin = reader._block_rotation(reader._block_pairs[i], cos, sin)
    mask = _attention_bias(reader.carry_mask(reset, cache[2]), x)
    block = cast(_ReaderBlock, reader.blocks[i])
    conv = (cache[3][i], reader.conv_reads(reset, cache[2]))
    out = block.forward_carry(x, mask, block_cos, block_sin, cache[0][i], cache[1][i], conv=conv)
    return out[0]


def test_a_document_start_reads_nothing_carried() -> None:
    """A row whose document starts at the next window's first column, or whose cache was
    cleared (``reset_cache``), reads that window as a fresh cache does; a row that goes on reads
    the carried inputs."""
    reader = _reader(reader_carry=5, reader_short_conv=K)
    tokens, reset = _stream(3, 16, 2, 0.0)
    first = (tokens[:, :8], reset[:, :8])
    second = (tokens[:, 8:], reset[:, 8:].clone())
    second[1][1, 0] = True  # row 1: a document starts with the second window
    fresh = reader.init_cache(3, "cpu")
    assert fresh is not None
    with torch.no_grad():
        _, cache = reader.read(*first, fresh)
        carried, _ = reader.read(*second, cache)
        alone, _ = reader.read(*second, fresh)
        assert _gap(carried[1], alone[1]) <= 1e-12
        assert _gap(carried[0], alone[0]) > 1e-6 and _gap(carried[2], alone[2]) > 1e-6
        cleared = reader.reset_cache(cache, torch.tensor([False, False, True]))
        again, _ = reader.read(tokens[:, 8:], reset[:, 8:], cleared)
        alone, _ = reader.read(tokens[:, 8:], reset[:, 8:], fresh)
        assert _gap(again[2], alone[2]) <= 1e-12 and _gap(again[0], alone[0]) > 1e-6


@pytest.mark.parametrize("form", ["per_byte", "word_events"])
def test_hsn_t_with_its_memory_and_the_carry_equals_the_sighted_reading(form: str) -> None:
    """HSN-T with its memory, the carry and the key: three windows read with the carry equal
    the same weights' sighted reading (the reader over the whole stream with a span of
    ``C + 1``, handed in window by window), and the carry holds the convolutions' inputs as its
    fourth tensor."""
    extra = (STE, CUT_C, *NGRAM, *FORMS[form], "model.reader_short_conv=3")
    cfg = _reader_cfg(f"model.reader_carry={MEMORY_C}", *extra)
    carried = _model(cfg).eval()
    plain = _model(_reader_cfg(*extra)).eval()
    plain.load_state_dict(carried.state_dict())
    assert all(bool(p.any()) for p in _conv_parameters(carried).values())
    assert reader_cache_keys(cfg.model) == (*READER_CACHE_KEYS, READER_CONV_KEY)
    T = cfg.train.unroll
    stream = _memory_stream(cfg, 3)
    got, carries = _read(carried, stream, T)
    want, _ = _read(plain, stream, T, reader_out=_sighted(plain, stream, MEMORY_C + 1))
    assert _gap(got, want) <= 1e-12
    for carry in carries:
        assert isinstance(carry, WindowCarry) and len(carry.reader) == 4
        assert carry.reader[3].shape == (2, 3, 2, 3 * 8) and not carry.reader[3].requires_grad
    # a later byte changes nothing before it
    tokens, ctx, reset = stream
    t0 = T + 5
    later = tokens.clone()
    later[:, t0:] = (later[:, t0:] + 3) % 256
    changed, _ = _read(carried, (later, ctx, reset), T)
    assert _gap(changed[:, :t0], got[:, :t0]) <= 1e-12 and _gap(changed[:, t0:], got[:, t0:]) > 0


# --------------------------------------------------------------------------------------------------
# Compiled
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("carry", [0, 6], ids=["window", "carried"])
def test_the_memory_off_model_compiles_as_one_graph_and_matches_eager(carry: int) -> None:
    """The memory-off model (the reader inside the compiled window, as
    ``hardware.baseline_compile`` compiles it) with the key: ``aot_eager`` with ``fullgraph``
    gives eager's logits, cache and gradients (the taps' included), and the next windows reuse
    the graph."""
    from torch._dynamo.utils import counters

    tiny = ("model.d=8", "model.context_dim=8", "model.hidden=16", "model.reader_width=16")
    cfg = load_config(
        NOMEM,
        [
            *tiny,
            "model.reader_heads=2",
            "model.reader_qk_norm=[false,true]",
            CONV,
            f"model.reader_carry={carry}",
        ],
    )
    seed_everything(0)
    model = build_model(cfg).train()
    with torch.no_grad():
        for p in _conv_parameters(model).values():
            p.normal_(std=0.3)
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    g = torch.Generator().manual_seed(3)
    try:
        graphs = None
        states = [model.init_state(3, "cpu"), model.init_state(3, "cpu")]
        for _ in range(3):
            tokens = torch.randint(0, 256, (3, 8), generator=g)
            ctx = torch.randint(0, cfg.model.n_context, (3, 8), generator=g)
            reset = torch.rand(3, 8, generator=g) < 0.1
            results = []
            for i, forward in enumerate((model, compiled)):
                model.zero_grad(set_to_none=True)
                logits, states[i], _ = forward(tokens, ctx, states[i], reset)
                logits.square().mean().backward()
                grads = {n: p.grad.clone() for n, p in model.named_parameters()}
                results.append((logits.detach(), grads))
            (ref, ref_grads), (got, got_grads) = results
            assert _gap(got, ref) <= 1e-6
            assert all(float(ref_grads[n].abs().sum()) > 0 for n in _conv_parameters(model))
            assert all(_gap(got_grads[n], ref_grads[n]) <= 1e-6 for n in ref_grads)
            if carry:
                assert len(states[0]) == 4
                assert all(_gap(a.float(), b.float()) <= 1e-6 for a, b in zip(*states, strict=True))
            if graphs is not None:
                assert counters["stats"]["unique_graphs"] == graphs, "the next window recompiled"
            graphs = counters["stats"]["unique_graphs"]
    finally:
        torch._dynamo.reset()


def test_the_compiled_read_equals_the_eager_read_and_compiles_once() -> None:
    """``hardware.reader_compile``'s compiled read (``aot_eager``) with the key: over three
    windows with a gradient the output, the next cache (the convolutions' inputs included) and
    the gradients equal the eager read's, and no window recompiles."""
    cfg = _small_compiled(CONV)
    seed_everything(0)
    model = build_model(cfg)
    assert isinstance(model, HSNT) and model.reader is not None
    reader = model.reader
    with torch.no_grad():
        for p in _conv_parameters(reader).values():
            p.normal_(std=0.3)
    compiled = rc.CompiledReader(reader, resolve(cfg.hardware), "default", backend="aot_eager")
    B, T = 3, 12
    g = torch.Generator().manual_seed(1)
    cache = reader.init_cache(B, "cpu")
    assert cache is not None and len(cache) == 4
    params = [p for p in reader.parameters() if p.requires_grad]
    try:
        for i in range(3):
            tokens = torch.randint(0, 256, (B, T), generator=g)
            reset = torch.rand(B, T, generator=g) < 0.1
            outs = []
            for read in (reader.read, compiled.read):
                if i:
                    with torch.compiler.set_stance("fail_on_recompile"):
                        out, kept = read(tokens, reset, cache)
                else:
                    out, kept = read(tokens, reset, cache)
                grads = torch.autograd.grad(out.square().sum(), params, allow_unused=True)
                outs.append((out.detach(), kept, grads))
            (a, ka, ga), (b, kb, gb) = outs
            assert float((a - b).abs().max()) <= 1e-12
            for x, y in zip(ka, kb, strict=True):
                assert x.dtype == y.dtype and float((x.double() - y.double()).abs().max()) <= 1e-12
            for x, y in zip(ga, gb, strict=True):
                assert x is not None and y is not None
                assert float((x - y).abs().max()) <= 1e-10 * max(1.0, float(x.abs().max()))
            cache = ka
        assert compiled.calls == 3 and len(compiled._variants) == 1
    finally:
        torch._dynamo.reset()


@pytest.mark.usefixtures("aot_reader")
@pytest.mark.parametrize("segments", [1, 3])
def test_the_trainer_with_the_compiled_reader_equals_the_eager_reader(
    segments: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recipe's training path on the CPU (float64): the fused event block on its reference,
    lazy AdamW, the keyed cells' HSN write, ``train.tbptt_windows = train.grad_accum`` (1 and
    the arm's 3), with the key: the compiled reader's run equals the eager reader's, and the
    taps train."""
    monkeypatch.setattr(fused_tests, "_long_datasets", _text_datasets)
    accumulate = (f"train.grad_accum={segments}", f"train.tbptt_windows={segments}")
    ref = fused_tests._fit(_small_compiled(*accumulate, CONV), tmp_path / "eager", 4)
    got = fused_tests._fit(
        _small_compiled(*accumulate, CONV, READER_COMPILE), tmp_path / "compiled", 4
    )
    trainer = got["trainer"]
    assert isinstance(trainer._reader_compiled, rc.CompiledReader)
    assert len(trainer._reader_compiled._variants) == 1
    fused_tests._assert_same_run(got, ref, loss=1e-9, grad=1e-8, param=1e-9, stats=1e-8)
    taps = _conv_parameters(trainer.model)
    assert taps and all(bool(p.any()) for p in taps.values())
    carry = trainer._prev_tokens
    assert isinstance(carry, WindowCarry) and len(carry.reader) == 4


# --------------------------------------------------------------------------------------------------
# The trainer: gradients, weight decay, resume
# --------------------------------------------------------------------------------------------------


def test_the_gradient_reaches_the_taps() -> None:
    """Through the plain and the carried reader (not across windows: the carried inputs are
    detached, as the keys and values are), and through HSN-T with its memory."""
    tokens, reset = _stream(2, 24, 3)
    for reader in (_reader(reader_short_conv=K), _reader(reader_short_conv=K, reader_carry=5)):
        reader.train()
        out = _by_windows(reader, tokens, reset, 8) if reader.carry else reader(tokens, reset)
        out.square().mean().backward()
        grads = [p.grad for p in _conv_parameters(reader).values()]
        assert len(grads) == 3 and all(
            g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0
            for g in grads
        )
    cfg = _reader_cfg(CONV)
    model = _model(cfg)
    stream = _memory_stream(cfg, 1)
    logits, _, _ = model(stream[0], stream[1], model.init_state(3), stream[2])
    logits.square().mean().backward()
    taps = _conv_parameters(model)
    assert len(taps) == 2 and all(float(p.grad.abs().sum()) > 0 for p in taps.values())


def test_the_taps_decay_with_the_reader_matrices(tmp_path: Path) -> None:
    """The taps are a two-dimensional weight, so the trainers' rule decays them, as the reader's
    matrices: in the identity-plus-filter form that pulls the filter towards no mixing."""
    cfg = load_config(WORDS_CARRY, [CONV])
    seed_everything(0)
    model = build_model(cfg)
    trainer = make_trainer(model, cfg, resolve(cfg.hardware), run_dir=tmp_path / "run")
    decay = {
        id(p): group["weight_decay"]
        for group in trainer.optimizer.param_groups
        for p in group["params"]
    }
    taps = _conv_parameters(model)
    assert len(taps) == 4 and all(decay[id(p)] == cfg.train.weight_decay > 0 for p in taps.values())


@pytest.mark.parametrize("segments", [1, 2])
def test_resume_continues_bit_for_bit(segments: int, tmp_path: Path) -> None:
    """A run resumed from its step-2 checkpoint continues the uninterrupted run bit for bit
    with the key: records, weights, optimiser moments and the carry, whose reader part holds
    the convolutions' inputs as its fourth tensor (on the CPU in the checkpoint)."""
    cfg = hsn_config(
        4,
        *HSNT_RECIPE,
        STREAM,
        f"model.reader_carry={MEMORY_C}",
        "model.reader_short_conv=3",
        f"train.grad_accum={2 * segments}",
        f"train.tbptt_windows={segments}",
        "train.ckpt_every=2",
        "train.stats_every=2",
    )
    train_ds, dev_ds = _long_datasets()
    trainer_a = _trainer(cfg, tmp_path / "a")
    history_a = trainer_a.fit(train_ds, dev_ds, 4)
    checkpoint = tmp_path / "a" / "step_00000002.pt"
    payload = torch.load(checkpoint, weights_only=True)["extra"]["prev_tokens"]
    assert len(payload["reader"]) == 4
    tails = payload["reader"][3]
    assert tails.device.type == "cpu" and tails.shape[2] == 2 and bool(tails.any())
    trainer_b = _trainer(cfg, tmp_path / "b", seed=1)
    assert trainer_b.resume(checkpoint) == 2
    history_b = trainer_b.fit(train_ds, dev_ds, 4)
    for a, b in zip(history_a.steps[2:], history_b.steps, strict=True):
        assert (a.step, a.loss, a.total, a.grad_norm) == (b.step, b.loss, b.total, b.grad_norm)
    _assert_equal(trainer_a.model.state_dict(), trainer_b.model.state_dict(), "weights")
    _assert_equal(trainer_a.optimizer.state_dict(), trainer_b.optimizer.state_dict(), "optimiser")
    carry_a, carry_b = trainer_a._prev_tokens, trainer_b._prev_tokens
    assert isinstance(carry_a, WindowCarry) and isinstance(carry_b, WindowCarry)
    _assert_equal(tuple(carry_a), tuple(carry_b), "carry")
    # a checkpoint of three reader tensors (written without the key) is refused by name
    payload["reader"] = payload["reader"][:3]
    with pytest.raises(ValueError, match="must be 4 tensors"):
        split_packed_carry(cfg.model, payload, str(checkpoint))


# --------------------------------------------------------------------------------------------------
# The 10M arm, refusals and accepted settings
# --------------------------------------------------------------------------------------------------


def test_the_parameters_added_at_the_10M_arm() -> None:
    """The d128L6 arm of fields_27k_scale10_d128.yaml: 9,771,195 trainable parameters on main;
    with ``k = 4`` six blocks of ``3 · 320 · 4`` taps, 23,040 more."""
    base = load_config(QK_RECIPE, list(ARM_10M))
    on = load_config(QK_RECIPE, [*ARM_10M, CONV])
    added = reader_param_count(on.model) - reader_param_count(base.model)
    assert added == 6 * 3 * 320 * K == 23_040
    seed_everything(0)
    model = build_model(on)
    assert isinstance(model, HSNT)
    assert model.param_report()["total_trainable"] == ARM_10M_PARAMS + added


@pytest.mark.parametrize(
    ("path", "overrides", "message"),
    [
        (RECIPE_A6, [CONV], "convolves the queries, keys and values of model.reader"),
        (TRANSFORMER, [CONV], "set model.reader=transformer"),
        (GRU, [CONV], "convolves"),
        (NOMEM, ["model.reader_short_conv=1"], "width 1 mixes no bytes"),
        (NOMEM, ["model.reader_short_conv=-2"], "greater than or equal to 0"),
        (NOMEM, ["model.reader_carry=2", CONV], "reads 3 positions back"),
        (WORDS_CARRY, ["model.reader_short_conv=258"], "reads 257 positions back"),
    ],
)
def test_refusals(path: Path, overrides: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_config(path, overrides)


def test_the_reader_refuses_what_the_configuration_refuses() -> None:
    cfg = ModelConfig(reader="transformer", reader_width=16, reader_heads=2)
    with pytest.raises(ValueError, match="width of 2 or more"):
        Reader(cfg.model_copy(update={"reader_short_conv": 1}), seed=0)
    with pytest.raises(ValueError, match="more than model.reader_carry=2"):
        Reader(cfg.model_copy(update={"reader_short_conv": 4, "reader_carry": 2}), seed=0)
    reader = Reader(cfg.model_copy(update={"reader_short_conv": 2}), seed=0)
    block = cast(_ReaderBlock, reader.blocks[0])
    with pytest.raises(ValueError, match="needs its conv input"):
        block._project(torch.zeros(1, 3, 16))


@pytest.mark.parametrize(
    ("path", "overrides"),
    [
        (NOMEM, (CONV,)),
        (NOMEM, (*TOP0, CONV, "model.reader_mask=causal")),
        (NOMEM, (*TOP0, CONV, "model.reader_carry=16", "model.reader_top_words=8")),
        (NOMEM, (CONV, "model.reader_position=learned")),
        (NOMEM, (CONV, "model.reader_span=3")),
        (READER_LM, (CONV, "model.reader_carry=8")),
        (MEMORY, (CONV,)),
        (WORDS_CARRY, (CONV,)),
        (CARRY_RECIPE, (CONV, "train.reach_dropout=0.25")),
        (WORDS_CARRY, (CONV, "train.content_dropout=0.1")),
        (QK_RECIPE, (*ARM_10M, CONV)),
    ],
)
def test_accepted_settings_build_and_read(path: Path, overrides: tuple[str, ...]) -> None:
    cfg: RunConfig = load_config(path, list(overrides))
    seed_everything(0)
    model = build_model(cfg).eval()
    assert _conv_parameters(model)
    B, T = 2, 16
    tokens, reset = _stream(B, T, 0, resets=0.0)
    ctx = torch.zeros(B, T, dtype=torch.int64)
    with torch.no_grad():
        if isinstance(model, HSNT):
            logits, _, _ = model(tokens, ctx, model.init_state(B), reset)
        else:
            logits, _, _ = model(tokens, ctx, model.init_state(B, "cpu"), reset)
    assert logits.shape == (B, T, 256) and bool(torch.isfinite(logits).all())


# --------------------------------------------------------------------------------------------------
# On the card (skipped without one)
# --------------------------------------------------------------------------------------------------


def _cuda_or_skip() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device on this machine")


@pytest.mark.cuda
@pytest.mark.parametrize("keys", PATHS)
@pytest.mark.parametrize("autocast", [False, True], ids=["float32", "bf16_autocast"])
def test_the_default_reader_is_mains_on_the_card(
    keys: dict[str, object], autocast: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bit-for-bit test of the default against main's code, on the card (the
    memory-efficient attention kernel; the flash kernel for the causal mask)."""
    _cuda_or_skip()
    _assert_default_is_mains(keys, "cuda", autocast, monkeypatch)


@pytest.mark.cuda
def test_the_default_compiled_read_is_mains_on_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """``hardware.reader_compile``'s compiled read (inductor) of the 10M arm's reader at the
    default, under bf16 autocast, against main's read compiled the same way: the output and the
    next cache bit for bit, from one compiled variant each. The gradients differ from run to run
    on the card (the memory-efficient attention's backward adds with atomics), so they are held
    to main's own spread: main's read run twice."""
    _cuda_or_skip()
    cfg = load_config(QK_RECIPE, list(ARM_10M)).model
    reader = Reader(cfg, seed=0).cuda().train()
    ctx = resolve(load_config(QK_RECIPE, ["profile=rtx3060"]).hardware)
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 256, (8, 256), generator=g).cuda()
    reset = (torch.rand(8, 256, generator=g) < 0.003).cuda()
    reset[:, 0] = True
    params = [p for p in reader.parameters() if p.requires_grad]

    def run() -> tuple[Tensor, Cache, list[Tensor]]:
        torch._dynamo.reset()
        compiled = rc.CompiledReader(reader, ctx, "default")
        cache = reader.init_cache(8, "cuda")
        assert cache is not None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, cache = compiled.read(tokens, reset, cache)
            out, kept = compiled.read(tokens.roll(1, 1), reset.roll(1, 1), cache)
            grads = torch.autograd.grad(out.float().square().mean(), params)
        assert compiled.calls == 2 and len(compiled._variants) == 1
        assert _cache_entries(compiled) == 1
        return out.detach(), kept, list(grads)

    def apart(a: list[Tensor], b: list[Tensor]) -> float:
        return max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))

    try:
        got = run()
        with monkeypatch.context() as patch:
            _use_mains_code(patch)
            want = run()
            again = run()
    finally:
        torch._dynamo.reset()
    for other in (want, again):
        assert torch.equal(got[0], other[0])
        for a, b in zip(got[1], other[1], strict=True):
            assert torch.equal(a, b)
    spread, gap = apart(want[2], again[2]), apart(got[2], want[2])
    scale = max(float(x.abs().max()) for x in want[2])
    assert gap <= 4 * spread and gap <= 1e-2 * scale, (gap, spread, scale)


@pytest.mark.cuda
def test_windows_with_the_carry_equal_one_pass_on_the_card() -> None:
    _cuda_or_skip()
    reader = _reader(torch.float32, reader_carry=8, reader_short_conv=K).cuda()
    span = _reader(torch.float32, reader_span=9, reader_short_conv=K).cuda()
    span.load_state_dict(reader.state_dict())
    tokens, reset = _stream(3, 48, 7)
    tokens, reset = tokens.cuda(), reset.cuda()
    with torch.no_grad():
        assert _gap(_by_windows(reader, tokens, reset, 2), span(tokens, reset)) <= 1e-5


#: a few steps on the card: batch 8, no warm-up, no evaluation
CARD_STEPS = (
    "train.steps=4",
    "train.batch=8",
    "train.micro_batch=8",
    "train.warmup_steps=0",
    "train.eval_every=1000",
    "train.ckpt_every=1000",
    "train.stats_every=1",
)


def _cache_entries(compiled: rc.CompiledReader) -> int:
    """The compiled variants dynamo holds for the compiled reader's function (a copy of
    ``reader_compile._read`` with its own code object, :func:`hsn.train.compile._compiler`):
    more than one is a recompile."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list

    return len(_debug_get_cache_entry_list(compiled._fn._torchdynamo_orig_callable.__code__))


@pytest.mark.cuda
def test_the_recipe_arm_trains_with_the_key_on_the_card(tmp_path: Path) -> None:
    """hsn_t_memory_words_carry_bal_qk.yaml's CUDA arm as the 10M runs train it: the compiled
    reader (inductor), ``hardware.compile_mode=default``, the fused event block, the keyed
    cells' HSN write, three windows a gradient segment and ``train.grad_accum=3``, bf16, with
    ``k = 4``: finite losses within 5 % of the same steps without the key (its taps start at
    zero), every training window read compiled from one compiled variant (no recompile), the
    taps trained and the carry's convolution inputs on the card."""
    import test_p2_8_compile as p28
    from cards import CUDA_PROFILE
    from hsn.kernels import window as window_kernels
    from test_reader_compile import CARD
    from test_word_cells import QUIET

    p28._cuda_ctx()
    if not window_kernels.available():
        pytest.skip("needs the window kernels (scripts/build_window_kernels.py)")
    card = [f"profile={CUDA_PROFILE}", *CARD[1:], READER_COMPILE, *CARD_STEPS[:4], *QUIET]
    runs = {}
    for name, extra in (("plain", []), ("conv", [CONV])):
        torch._dynamo.reset()
        cfg = load_config(QK_RECIPE, [*card, *extra])
        seed_everything(0)
        model = build_model(cfg)
        trainer = make_trainer(model, cfg, resolve(cfg.hardware), run_dir=tmp_path / name)
        runs[name] = (trainer, trainer.fit(*_text_datasets(64, 900), cfg.train.steps))
    (_, ref), (trainer, got) = runs["plain"], runs["conv"]
    assert len(got.steps) == len(ref.steps) == 4
    for a, b in zip(got.steps, ref.steps, strict=True):
        assert math.isfinite(a.loss) and abs(a.loss - b.loss) <= 0.05 * abs(b.loss), (a.step,)
    compiled = trainer._reader_compiled
    assert compiled is not None and compiled.calls >= 4 * 3 and len(compiled._variants) == 1
    assert _cache_entries(compiled) == 1, "the compiled reader recompiled"
    assert trainer._fused_events is not None and trainer._fused_events.calls == 4 * 3
    taps = _conv_parameters(trainer.model)
    assert len(taps) == 4 and all(p.is_cuda and bool(p.detach().any()) for p in taps.values())
    carry = trainer._prev_tokens
    assert isinstance(carry, WindowCarry) and len(carry.reader) == 4
    assert carry.reader[3].is_cuda and carry.reader[3].dtype == torch.float32
    torch._dynamo.reset()


@pytest.mark.cuda
def test_cuda_graph_windows_train_with_the_key_on_the_card(tmp_path: Path) -> None:
    """Under CUDA graphs: the memory-off top0 recipe with the carry (the reader inside the
    graph, ``hardware.baseline_compile=reduce-overhead``) and the word-event carry recipe
    (``hardware.compile_mode=reduce-overhead``, the CUDA arm's speed keys) with the key, three
    bf16 steps each: finite losses and the taps trained."""
    from cards import CUDA_PROFILE

    _cuda_or_skip()
    bf16 = ("train.precision=bf16", "hardware.autocast_dtype=bf16", *CARD_STEPS[1:])
    nomem = load_config(
        NOMEM,
        [
            *TOP0,
            CONV,
            "model.reader_carry=64",
            f"profile={CUDA_PROFILE}",
            "hardware.baseline_compile=reduce-overhead",
            "train.steps=3",
            *bf16,
        ],
    )
    words = load_config(
        WORDS_CARRY,
        [
            CONV,
            f"profile={CUDA_PROFILE}",
            "hardware.compile_mode=reduce-overhead",
            "hardware.graph_alias_index=true",
            "hardware.message_gradients=state",
            "hardware.round_products=merged",
            "train.steps=3",
            *bf16,
        ],
    )
    for name, cfg in (("nomem", nomem), ("words", words)):
        torch._dynamo.reset()
        seed_everything(0)
        model = build_model(cfg)
        trainer = make_trainer(model, cfg, resolve(cfg.hardware), run_dir=tmp_path / name)
        history = trainer.fit(*datasets(), cfg.train.steps)
        assert len(history.steps) == 3 and any(math.isfinite(s.loss) for s in history.steps)
        assert all(math.isfinite(s.loss) or s.loss_positions == 0 for s in history.steps)
        taps = _conv_parameters(model)
        assert taps and all(p.is_cuda and bool(p.detach().any()) for p in taps.values()), name
    torch._dynamo.reset()
