"""The reader-shift recipe at about 10M parameters with the memory core at ``d = 128``
(``configs/experiments/hsn_t_memory_words_carry_bal_qk_write_d128_10m.yaml``, the user's decision
of 12 Dec 2026, keeping three-window steps), with the reader's short causal convolution of width 4
(added in place by the user's decision of 13 Dec 2026, ``docs/amendments/reader_short_conv.md``).

It is ``hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml`` (unchanged) with seven keys changed,
``model.d=128`` (``model.context_dim`` stays 64), ``model.reader_width=320``,
``model.reader_layers=6``, ``model.reader_rotary_pairs=[40,40,40,40,40,0]``,
``model.reader_qk_norm=[false,false,false,false,false,true]`` (the parent's pattern: only the top
block unrotated, only it normalised), ``model.reader_short_conv=4`` and ``train.lr=6.25e-4``, and
nothing else: the same configuration once the run's name and notes are aligned, on the CPU
profile, with the card's lines and with the whole CUDA arm. It builds on the CPU with the measured
runs' 9,794,235 trainable parameters and their parameter report (9,771,195 without the
convolution). The CUDA arm's lines are the parent's; the fused event block takes ``d = 128`` since
PR #120 (``docs/kernel_width.md``).

A spec on it with a set's data lines and the CUDA arm's lines expands to the four arm ids the
measured runs recorded (specs ``fields_27k_rsc`` and ``fields_27k_rsc_s1``, arms ``*_rsc4``, run
at 36dc483 with the compiled reader): code native ``7f4944a07ff5b30a`` (seed 0) and
``0343fd5b2d5ab2d2`` (seed 1), chem prose ``e3f61b41e19eee32`` and ``5abc86609a257d87``. With
``model.reader_short_conv=0`` it still expands to the arm ids of the recipe before the convolution
(specs ``fields_27k_scale10_d128`` and ``fields_27k_scale10_d128_s1``, arms ``*d128L6*``, run at
66b783d): code native ``a4ab3f88a732961a`` and ``45f0afeb3b318204``, chem prose
``e42e7e143fb30e4e`` and ``a20166e7608b99bb``. Those specs set every key as an arm override on
``hsn_t_memory_words_carry_bal_qk.yaml``; they live outside the repository
(``~/hsn-experiments/fm10b/specs`` and ``~/hsn-experiments/kw-runs/specs``), and what they pass is
written out here.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from hsn.config import (
    REPO_ROOT,
    config_hash,
    event_kernel_scope_error,
    load_config,
    reader_compile_scope_error,
)
from hsn.experiments.spec import SpecError, config_view, expand, family_of, load_spec
from hsn.model.hsn import reader_carried
from hsn.model.hsn_t import HSNT
from p1_11_support import fake_repo, write_yaml
from test_hsn_t_memory_carry_recipes import _changed
from test_hsn_t_memory_words_carry_bal_qk_write_r7u2_recipe import SHIFT, SHIFT_PARAMS
from test_hsn_t_memory_words_carry_bal_qk_write_recipe import (
    ARM_LINES,
    CARD,
    CUDA_ARM,
    FAMILY,
    HARDWARE,
    MODE,
    RC,
    WRITE,
)
from test_hsn_t_memory_words_carry_bal_recipe import CODE_NATIVE
from test_hsn_t_memory_words_recipe import _named_as

EXPERIMENTS = REPO_ROOT / "configs" / "experiments"
DATA = REPO_ROOT / "configs" / "data"
RECIPE = EXPERIMENTS / "hsn_t_memory_words_carry_bal_qk_write_d128_10m.yaml"
PARENT = EXPERIMENTS / "hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml"
#: the parent's parent's parent, on which the measured arms set every key
BASE = EXPERIMENTS / "hsn_t_memory_words_carry_bal_qk.yaml"
#: the reader's short convolution (added in place on 13 Dec 2026), as an arm override
CONV = "model.reader_short_conv=4"
#: the same key at its default: the recipe before the convolution
NO_CONV = "model.reader_short_conv=0"
#: the seven keys this recipe changes on its parent, as arm overrides
SCALE = (
    "model.d=128",
    "model.reader_width=320",
    "model.reader_layers=6",
    "model.reader_rotary_pairs=[40,40,40,40,40,0]",
    "model.reader_qk_norm=[false,false,false,false,false,true]",
    CONV,
    "train.lr=0.000625",
)
#: the same keys as configuration keys: (this recipe, its parent)
SCALE_KEYS: dict[str, tuple[Any, Any]] = {
    "model.d": (128, 64),
    "model.reader_width": (320, 160),
    "model.reader_layers": (6, 7),
    "model.reader_rotary_pairs": ([40, 40, 40, 40, 40, 0], [20, 20, 20, 20, 20, 20, 0]),
    "model.reader_qk_norm": (
        [False, False, False, False, False, True],
        [False, False, False, False, False, False, True],
    ),
    "model.reader_short_conv": (4, 0),
    "train.lr": (6.25e-4, 1.25e-3),
}
#: the measured runs' param_count
SCALE_PARAMS = 9_794_235
#: the convolution's taps: 3 x 320 x 4 in each of the six blocks
CONV_PARAMS = 6 * 3 * 320 * 4
#: the param_count of the runs without the convolution
NO_CONV_PARAMS = 9_771_195
#: the measured runs' param_report (all four runs recorded the same)
REPORT = {
    "byte_emb": 32_768,
    "ctx_emb": 1_024,
    "encoder": 131_712,
    "predictor": 131_712,
    "shared": 393_856,
    "units": 656_640,
    "w_out": 16_384,
    "v_msg": 16_384,
    "gate": 65_664,
    "cell_norm": 512,
    "cand_norm": 128,
    "scorer": 1_818,
    "halting": 257,
    "decoder": 558_848,
    "total": 2_007_707,
    "edges": 256,
    "reader": 7_503_520,
    "word_cells": 282_752,
    "total_trainable": SCALE_PARAMS,
}
#: chem prose's data lines (its contexts: the text and its padding, and its own)
CHEM_PROSE = (
    "data.dataset=fields_chem_prose",
    "data.manifest=data/fields_chem_prose/manifest.json",
    "data.tasks=[fields_chem_prose]",
    "data.variants=[out_of_range]",
    "model.word_contexts=[0,6,10]",
)
#: what the arms without the convolution passed on hsn_t_memory_words_carry_bal_qk.yaml after the
#: data lines, in their order (spec fields_27k_scale10_d128, arms ``*d128L6*``); the measured arms
#: with it passed these and then ``CONV`` (spec fields_27k_rsc, arms ``*_rsc4``)
AS_RUN_NO_CONV = (
    "model.word_cells=hash",
    "model.word_cells_value=word",
    "model.n_units=2",
    MODE,
    "train.grad_accum=3",
    "train.tbptt_windows=3",
    RC,
    "model.reader_width=320",
    "train.lr=0.000625",
    "model.d=128",
    "model.reader_layers=6",
    "model.reader_rotary_pairs=[40,40,40,40,40,0]",
    "model.reader_qk_norm=[false,false,false,false,false,true]",
)
AS_RUN = (*AS_RUN_NO_CONV, CONV)
#: the measured runs, 9,000 steps x 3 windows with the compiled reader: seed 0 (spec
#: fields_27k_rsc) and seed 1 (spec fields_27k_rsc_s1)
CODE_LABEL = "f27_code_native_word_xw3_r7u2w320d128L6_rc_lr6p25e4_rsc4"
CHEM_LABEL = "f27_chem_prose_word_xw3_r7u2w320d128L6_rc_lr6p25e4_rsc4"
MEASURED_CODE = {f"{CODE_LABEL}/s0": "7f4944a07ff5b30a", f"{CODE_LABEL}/s1": "0343fd5b2d5ab2d2"}
MEASURED_CHEM = {f"{CHEM_LABEL}/s0": "e3f61b41e19eee32", f"{CHEM_LABEL}/s1": "5abc86609a257d87"}
#: the runs of the recipe before the convolution: seed 0 (spec fields_27k_scale10_d128) and seed 1
#: (spec fields_27k_scale10_d128_s1)
BEFORE_CODE = {f"{CODE_LABEL}/s0": "a4ab3f88a732961a", f"{CODE_LABEL}/s1": "45f0afeb3b318204"}
BEFORE_CHEM = {f"{CHEM_LABEL}/s0": "e42e7e143fb30e4e", f"{CHEM_LABEL}/s1": "a20166e7608b99bb"}


def test_recipe_loads_at_10m_with_the_wide_core_and_the_conv() -> None:
    cfg, parent = load_config(RECIPE), load_config(PARENT)
    assert cfg.model_name == "hsn_t" and family_of(cfg) == "hsn_t"
    m, p, t = cfg.model, parent.model, cfg.train
    assert (m.d, m.context_dim, m.reader_width, m.reader_layers) == (128, 64, 320, 6)
    assert (p.d, p.context_dim, p.reader_width, p.reader_layers) == (64, 64, 160, 7)
    # the parent's pattern: only the top block unrotated, and only it normalised
    assert m.reader_rotary_pairs == [40] * 5 + [0] and m.reader_qk_norm == [False] * 5 + [True]
    # the reader's short convolution of width 4; the parent has none
    assert m.reader_short_conv == 4 and p.reader_short_conv == 0
    # the memory core's other sizes are the parent's: cells, the bank, graph, the router's K
    assert (m.n_cells, m.n_units, m.in_degree, m.k_select, m.hidden) == (64, 2, 4, 12, 512)
    # three windows a step, as the parent (the user's decision of 12 Dec 2026)
    assert (t.tbptt_windows, t.grad_accum, t.steps) == (3, 3, 9000)
    assert t.lr == 6.25e-4 and parent.train.lr == 1.25e-3
    # the parent's keyed cells, carry, word events and loss
    assert (m.word_cells, m.word_cells_value) == ("hash", "word")
    assert m.reader_span is None and m.reader_carry == 256 and reader_carried(m)
    assert (m.write_events, m.word_address, m.word_contexts) == ("word", "exact", [0, 6])
    assert m.cell_attention_heads == 0
    assert t.aux_enabled == ["balance"] and t.lambda_b == 0.02
    assert (t.batch, t.micro_batch, t.unroll) == (32, 32, 256)
    # the CUDA arm's lines stay overrides of the spec, as in the parent
    hw = cfg.hardware
    assert (hw.compile_mode, hw.message_gradients, hw.round_products) == (
        "none",
        "autocast",
        "separate",
    )
    assert (hw.event_kernel, hw.reader_compile) == ("compiled", "none")


@pytest.mark.parametrize("hardware", HARDWARE, ids=["cpu", "card", "cuda_arm"])
def test_recipe_is_r7u2_plus_seven_keys(hardware: tuple[str, ...]) -> None:
    cfg = load_config(RECIPE, list(hardware))
    parent = load_config(PARENT, list(hardware))
    # the seven keys, the run's name and its notes, and nothing else in the whole configuration
    changed = _changed(cfg, parent)
    assert {k: v for k, v in changed.items() if k not in ("run_id", "notes")} == SCALE_KEYS
    assert {"run_id", "notes"} <= changed.keys()
    # so it is the parent with those overrides, and the base with every key the runs set
    on_parent = load_config(PARENT, [*hardware, *SCALE])
    assert config_view(cfg) == config_view(on_parent)  # what the arm id reads
    assert config_hash(_named_as(cfg, PARENT)) == config_hash(on_parent)
    on_base = load_config(BASE, [*hardware, *WRITE, *SHIFT, *SCALE])
    assert config_view(cfg) == config_view(on_base)
    assert config_hash(_named_as(cfg, BASE)) == config_hash(on_base)
    assert config_hash(cfg) != config_hash(parent)
    # the keys set again change nothing
    assert config_hash(load_config(RECIPE, [*hardware, *SCALE])) == config_hash(cfg)
    # without the convolution it is the parent with the other six keys (the recipe of 12 Dec 2026)
    before = load_config(RECIPE, [*hardware, NO_CONV])
    six = [k for k in SCALE if k != CONV]
    assert config_view(before) == config_view(load_config(PARENT, [*hardware, *six]))


def test_recipe_takes_the_cuda_arm_lines_on_the_card() -> None:
    """The parent's CUDA arm: on the card's lines the two speed keys, the fused event block and
    the compiled reader change those four keys only, and both scopes take the recipe at
    ``d = 128`` (the block's limit is 256 since PR #120). The CPU profile of the file refuses
    the block and the reader compile, and the family lines' reduce-overhead refuses the
    segments."""
    card = load_config(RECIPE, list(CARD))
    fast = load_config(RECIPE, list(CUDA_ARM))
    assert _changed(fast, card) == {
        "hardware.message_gradients": ("state", "autocast"),
        "hardware.round_products": ("merged", "separate"),
        "hardware.event_kernel": ("fused", "compiled"),
        "hardware.reader_compile": ("default", "none"),
    }
    assert fast.model.d == 128
    assert event_kernel_scope_error(fast) is None
    assert reader_compile_scope_error(fast) is None
    with pytest.raises(ValueError, match="CUDA only"):
        load_config(RECIPE, ["hardware.event_kernel=fused"])
    with pytest.raises(ValueError, match="compile_mode=none"):
        load_config(RECIPE, [RC])
    with pytest.raises(ValueError, match="CUDA graphs"):
        load_config(RECIPE, ["profile=rtx3060", "hardware.compile_mode=reduce-overhead"])


def test_recipe_builds_on_the_cpu_with_the_measured_parameters() -> None:
    """The model builds on the CPU with the measured runs' parameter count and report. Against
    the parent every module but the context embedding (``context_dim`` stays 64) and the
    graph's edges changes size: the core is twice as wide and the reader 320 x 6 with the
    convolution. Without the convolution it has the earlier runs' 9,771,195: the reader is
    23,040 smaller and nothing else changes."""
    cfg, parent = load_config(RECIPE), load_config(PARENT)
    model, before = HSNT.from_config(cfg), HSNT.from_config(parent)
    report, was = model.param_report(), before.param_report()
    assert report == REPORT
    assert was["total_trainable"] == SHIFT_PARAMS
    assert {k for k in report if report[k] == was[k]} == {"ctx_emb", "edges"}
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == SCALE_PARAMS
    assert model.word_cells is not None
    plain = HSNT.from_config(load_config(RECIPE, [NO_CONV])).param_report()
    assert plain["total_trainable"] == NO_CONV_PARAMS == SCALE_PARAMS - CONV_PARAMS
    assert {k: report[k] - plain[k] for k in report if report[k] != plain[k]} == {
        "reader": CONV_PARAMS,
        "total_trainable": CONV_PARAMS,
    }


def _arms(
    tmp_path: Path,
    name: str,
    config: Path,
    arm: list[str],
    *,
    label: str,
    data: tuple[str, ...],
    family: tuple[str, ...] = FAMILY,
    seeds: tuple[int, ...] = (0, 1),
) -> dict[str, str]:
    """The arm ids of a spec with ``fields_27k_scale10_d128``'s base lines and protocol, the
    ``family`` lines of hsn_t and one arm ``label`` on ``config`` with the ``data`` lines of a
    field set and ``arm`` after them, at ``seeds``."""
    repo = fake_repo(tmp_path)
    dataset = data[0].split("=", 1)[1]
    built = repo / "data" / dataset
    built.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DATA / f"{dataset}.manifest.json", built / "manifest.json")
    raw = {
        "name": name,
        "timing": False,
        "base": {
            "config": "configs/experiments/hsn_t_nomem.yaml",
            "overrides": [
                "profile=rtx3060",
                "train.batch=32",
                "train.micro_batch=32",
                "train.steps=9000",
                "train.ckpt_every=9000",
                "train.eval_every=3000",
            ],
        },
        "families": {
            "hsn_t": {
                "config": str(BASE.relative_to(REPO_ROOT)),
                "overrides": list(family),
            }
        },
        "protocol": {
            "name": "train_eval",
            "steps": 9000,
            "diagnostics": False,
            "diag_every": 250,
            "diag_docs": 32,
            "eval_batch": 32,
            "checkpoint": "retained",
            "keep_every": 9000,
            "keep_last": 1,
        },
        "seeds": list(seeds),
        "arms": [
            {
                "name": label,
                "family": "hsn_t",
                "config": str(config.relative_to(REPO_ROOT)),
                "overrides": [*data, *arm],
            }
        ],
    }
    path = write_yaml(tmp_path / f"{name}.yaml", raw)
    return {a.label: a.arm_id for a in expand(load_spec(path)[0], repo=repo)}


@pytest.mark.parametrize(
    ("label", "data", "measured", "before"),
    [
        (CODE_LABEL, CODE_NATIVE, MEASURED_CODE, BEFORE_CODE),
        (CHEM_LABEL, CHEM_PROSE, MEASURED_CHEM, BEFORE_CHEM),
    ],
    ids=["code_native", "chem_prose"],
)
def test_recipe_arms_are_the_measured_runs(
    tmp_path: Path,
    label: str,
    data: tuple[str, ...],
    measured: dict[str, str],
    before: dict[str, str],
) -> None:
    """A spec on the recipe with a set's data lines and the arm's compile mode and compiled
    reader expands, at seeds 0 and 1, to the arm ids of the measured runs with the convolution,
    as the specs that ran them do (every key as an arm override on
    hsn_t_memory_words_carry_bal_qk.yaml); so does a spec on the parent with the seven keys, and
    one whose family lines are the CUDA arm. With ``model.reader_short_conv=0`` the recipe still
    expands to the arm ids of the runs before the convolution, as their specs do. Without the
    arm's compile mode the family lines' reduce-overhead refuses the segments, and the parent
    alone is another arm."""
    kw: dict[str, Any] = {"label": label, "data": data}
    as_run = _arms(tmp_path, "as_run", BASE, list(AS_RUN), **kw)
    from_recipe = _arms(tmp_path, "from_recipe", RECIPE, [MODE, RC], **kw)
    on_parent = _arms(tmp_path, "on_parent", PARENT, [*SCALE, MODE, RC], **kw)
    assert from_recipe == as_run == on_parent == measured
    # the CUDA arm as the family lines (its profile line is the base's)
    header = _arms(tmp_path, "header", RECIPE, [], family=ARM_LINES, **kw)
    assert header == measured
    # the recipe before the convolution: the earlier runs' ids
    as_run_before = _arms(tmp_path, "as_run_before", BASE, list(AS_RUN_NO_CONV), **kw)
    no_conv = _arms(tmp_path, "no_conv", RECIPE, [MODE, RC, NO_CONV], **kw)
    assert no_conv == as_run_before == before
    assert not set(before.values()) & set(measured.values())
    with pytest.raises(SpecError, match="CUDA graphs"):
        _arms(tmp_path, "no_mode", RECIPE, [], **kw)
    parent = _arms(tmp_path, "parent", PARENT, [MODE, RC], **kw)
    assert not set(parent.values()) & (set(measured.values()) | set(before.values()))
