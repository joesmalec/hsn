"""A wider memory core under the fused word-event block (``docs/kernel_width.md``): the event
kernels take ``model.d`` up to 256 at the recipe's shape (64 cells, 2 units, 12 slots, hidden
512), where ``hsn_ev_finish``'s staged state stopped them at 119.

* The limit functions take the recipe's shape at ``d = 128`` (and name what stops ``d`` and
  ``hidden`` beyond); at ``d = 64`` the launches are the ones of before (the staged layout, the
  same shared memory).
* The configuration loads with the CUDA arm's lines at ``d = 128``.
* On the card: ``hsn_ev_finish``'s ``direct`` layout equals its staged one bit for bit where
  both fit, and at ``d = 96``, ``128`` and ``256`` on the recipe's shape the kernels' window
  equals the PyTorch reference's and the autograd event loop's within the fp32 bounds of
  ``tests/test_wev_fused_event.py``, forward and backward. Under bf16 the first slot's logits
  hold that file's bound, and the window the floors this shape needs (:data:`BF16_DECISIONS`).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pytest
import torch
from hsn.config import EVENT_KERNEL_MAX_WIDTH, REPO_ROOT, event_kernel_scope_error, load_config
from hsn.kernels import event as ek
from hsn.kernels import window as window_kernels
from hsn.model.hsn import _Controls
from hsn.model.hsn_t import HSNT
from hsn.train import event_fused as ef
from hsn.train.state_gradient import cell_constants
from hsn.train.state_sweep import SweepShape, out_adjacency
from test_hsn_t_memory_words_carry_bal_qk_write_recipe import CUDA_ARM
from test_wev_fused_event import (
    MIN_MARGIN,
    Window,
    _assert_same,
    _identical,
    _inputs,
    _least_margin,
    _model,
    _objective_live,
    _run,
    needs_card,
)
from test_wev_fused_event import deterministic as deterministic  # noqa: PLC0414 (a fixture)

RECIPE = REPO_ROOT / "configs" / "experiments" / "hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml"
#: The widths: the recipe's, the two asked for, and the widest the kernels take at its shape.
WIDTHS = (64, 96, 128, 256)
#: ``hsn_ev_finish``'s shared memory at the recipe's ``d = 64`` (the staged layout), as before.
FINISH_BYTES_D64 = 26_624


def _recipe_spec(d: int) -> tuple[ef.EventSpec, int, SweepShape]:
    """The recipe's event round at width ``d`` (the model built on the CPU): its spec, the
    scorer's scalars, and the reverse sweep's shape with the graph's own out-degree."""
    model = HSNT.from_config(load_config(RECIPE, overrides=[f"model.d={d}"]))
    spec = ef.event_spec(model, _Controls("ste", model.schedule.temperature_end, 0.0, True))
    n_scalars = model.scorer.in_features - 3 * spec.d - 1
    consts = cell_constants(model.cell, torch.float32)
    assert consts.pad_mask is not None
    d_out = int(out_adjacency(consts.pad_src, consts.pad_mask)[0].shape[1])
    shape = SweepShape(
        B=32, T=64, K=spec.K, N=spec.N, d=spec.d, H=spec.H, M=spec.M, n_fast=0, n_read=0,
        in_dim=spec.in_dim, d_out=d_out,
    )  # fmt: skip
    return spec, n_scalars, shape


def _refusals(spec: ef.EventSpec, n_scalars: int, shape: SweepShape) -> list[str]:
    checks = (
        ek.unsupported(spec, n_scalars),
        ek.local_unsupported(spec, n_scalars),
        window_kernels.back_unsupported(shape),
    )
    return [reason for reason in checks if reason is not None]


@pytest.mark.parametrize("d", WIDTHS)
def test_limits_take_the_recipe_shape(d: int) -> None:
    """Every limit function of the fused block's kernels (the forward sweep's, the parameters'
    backward's, the reverse sweep's) takes the recipe's shape at ``d``, 128 among them."""
    spec, n_scalars, shape = _recipe_spec(d)
    assert (spec.N, spec.M, spec.K, spec.H, spec.D, spec.d) == (64, 2, 12, 512, 4, d)
    assert _refusals(spec, n_scalars, shape) == []
    # the staged state fits to d = 119; from 120 on the kernel runs direct
    assert ek.finish_staged(spec) == (d < 120)
    words = ek.finish_shared_words(spec, staged=ek.finish_staged(spec))
    assert 4 * words <= window_kernels._MAX_SHARED_BYTES
    assert 4 * ek.decide_shared_words(spec, n_scalars) <= window_kernels._MAX_SHARED_BYTES


def test_the_recipe_width_launches_as_before() -> None:
    """``d = 64``: the staged layout with the shared memory of before (bit-identical results
    need the same launches)."""
    spec, _, _ = _recipe_spec(64)
    assert ek.finish_staged(spec)
    assert 4 * ek.finish_shared_words(spec) == FINISH_BYTES_D64
    assert ek.finish_shared_words(spec, staged=True) == ek.finish_shared_words(spec)
    assert ek.finish_shared_words(spec) - ek.finish_shared_words(spec, staged=False) == 64 * 65


def test_what_stops_the_width_and_the_hidden_layer() -> None:
    """Beyond: ``d = 119`` was the widest staged state, ``d = 256`` is the widest now (a thread
    per value of ``[u; z_hat]``, the cell input's ``4d`` threads), and ``hidden`` stops at 1024
    (a thread per column of the bias sums)."""
    spec, n_scalars, shape = _recipe_spec(64)

    def at(d: int, hidden: int = 512) -> tuple[ef.EventSpec, SweepShape]:
        return (
            spec._replace(d=d, in_dim=4 * d, H=hidden),
            shape._replace(d=d, in_dim=4 * d, H=hidden),
        )

    staged = [d for d in range(64, 260) if ek.finish_staged(at(d)[0])]
    assert max(staged) == 119
    taken = [d for d in range(64, 300) if not _refusals(at(d)[0], n_scalars, at(d)[1])]
    assert taken == list(range(64, 257))
    assert "512 threads" in (ek.unsupported(at(257)[0], n_scalars) or "")
    assert "1024" in (ek.local_unsupported(at(260)[0], n_scalars) or "")
    for hidden in (512, 768, 1024):
        assert not _refusals(at(128, hidden)[0], n_scalars, at(128, hidden)[1])
    assert "1024" in (ek.local_unsupported(at(128, 1056)[0], n_scalars) or "")
    assert EVENT_KERNEL_MAX_WIDTH == 1024


@pytest.mark.parametrize("d", (96, 128, 256))
def test_configuration_takes_the_cuda_arm_at_the_width(d: int) -> None:
    cfg = load_config(RECIPE, overrides=[*CUDA_ARM, f"model.d={d}"])
    assert cfg.hardware.event_kernel == "fused" and cfg.model.d == d
    assert event_kernel_scope_error(cfg) is None
    wider = cfg.model_copy(update={"model": cfg.model.model_copy(update={"d": 260})})
    assert "d <= 256" in (event_kernel_scope_error(wider) or "")


# --------------------------------------------------------------------------------------------------
# On the card
# --------------------------------------------------------------------------------------------------

#: The small shape of ``tests/test_wev_fused_event.py``'s card cases.
SMALL: tuple[str, ...] = (
    "model.d=16", "model.context_dim=16", "model.n_cells=16", "model.in_degree=3",
    "model.n_units=4", "model.k_select=5", "model.hidden=32", "model.reader_width=16",
    "model.age_max=4", "train.unroll=32",
)  # fmt: skip


def _recipe_shape(d: int, hidden: int = 512) -> tuple[str, ...]:
    """The recipe's memory core at width ``d``: 64 cells, in-degree 4, 2 units, 12 slots."""
    return (
        f"model.d={d}", f"model.context_dim={d}", "model.n_cells=64", "model.in_degree=4",
        "model.n_units=2", "model.k_select=12", f"model.hidden={hidden}",
        "model.reader_width=32", "model.age_max=4", "train.unroll=32",
    )  # fmt: skip


def _case(shape: tuple[str, ...], *, margin: bool = True) -> tuple[HSNT, tuple[Any, ...]]:
    """A model of ``shape`` on the card (the card cases' perturbation of
    ``tests/test_wev_fused_event.py``) and inputs whose every decision has a margin
    (``margin=False``: any inputs, for two runs of the same kernels)."""
    model = _model(*shape, dtype=torch.float32, scale=0.15).to("cuda")
    for seed in range(3, 43):
        inputs = _inputs(model, seed=seed, b=6, t=32)
        if not margin:
            return model, inputs
        runs: list[ef.EventRun] = []
        with torch.no_grad():
            ef.forward_events(model, *inputs, runs=runs)
        if _least_margin(runs[0].tape, model.cfg.k_select) > MIN_MARGIN:
            return model, inputs
    raise AssertionError("no inputs with a margin at every decision")


def _on(
    model: HSNT,
    kernels: ek.EventKernelSet,
    product: torch.dtype,
    *,
    trim: bool = True,
    local: bool = True,
) -> Window:
    """The window on ``kernels`` as the trainer runs it (``trim``, the parameters' backward on
    the card), its products in ``product``."""
    half = product == torch.bfloat16

    def window(*a: Any) -> Any:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
            logits, final, info = ef.forward_events(
                model, *a, forward=kernels.forward, sweep=kernels.sweep, pairs=kernels.pairs,
                product_dtype=product if half else None, trim=trim,
                local=kernels.local if local else None,
            )  # fmt: skip
        return logits.float(), final, info

    return window


def _reference(model: HSNT, product: torch.dtype, *, trim: bool = True) -> Window:
    """The PyTorch reference of the same window (:func:`hsn.train.event_fused.forward_events`
    without kernels)."""
    half = product == torch.bfloat16

    def window(*a: Any) -> Any:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
            logits, final, info = ef.forward_events(
                model, *a, product_dtype=product if half else None, trim=trim
            )
        return logits.float(), final, info

    return window


@needs_card
@pytest.mark.parametrize("product", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("shape", ["small", "recipe_d64", "recipe_d96"])
def test_direct_finish_equals_the_staged_one_bit_for_bit_cuda(
    shape: str, local: bool, product: torch.dtype, deterministic: None
) -> None:
    """``hsn_ev_finish`` without the staged state (the layout of ``d >= 120``) against the
    staged kernel on a shape that fits both, the recipe's at ``d = 64`` among them: the loss,
    the logits, the final state, every record and every gradient are the same bits, trimmed
    and not, and again from the replayed graphs."""
    lines = {"small": SMALL, "recipe_d64": _recipe_shape(64), "recipe_d96": _recipe_shape(96)}
    model, inputs = _case(lines[shape], margin=False)
    spec = ef.event_spec(model, _Controls("ste", model.schedule.temperature_end, 0.0, True))
    assert ek.finish_staged(spec)  # the shape fits both layouts
    staged = ek.EventKernelSet(local=local)
    direct = ek.EventKernelSet(local=local, stage_state=False)
    for trim in (True, False, True):
        want = _run(model, _on(model, staged, product, trim=trim, local=local), inputs,
                    _objective_live)  # fmt: skip
        got = _run(model, _on(model, direct, product, trim=trim, local=local), inputs,
                   _objective_live)  # fmt: skip
        _identical(want, got)
    (kern,) = staged.kernels.values()
    (other,) = direct.kernels.values()
    # (the blocks of fewer slots, which trim runs, take their buffers' layout)
    assert all(k.staged for k in kern.blocks()) and not any(k.staged for k in other.blocks())
    assert len(other.blocks()) > 1
    assert kern.describe()["staged"] and not other.describe()["staged"]
    assert other.describe()["shared_bytes"] <= kern.describe()["shared_bytes"]


@needs_card
def test_a_staged_state_that_does_not_fit_is_refused_cuda() -> None:
    model, inputs = _case(_recipe_shape(128), margin=False)
    forced = ek.EventKernelSet(local=True, stage_state=True)
    with pytest.raises(ValueError, match="staged state does not fit"):
        _run(model, _on(model, forced, torch.float32), inputs, _objective_live)


@needs_card
@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize(("d", "hidden"), [(96, 512), (128, 512), (128, 1024), (256, 512)])
def test_wide_kernels_equal_the_reference_fp32_cuda(d: int, hidden: int, trim: bool) -> None:
    """The recipe's shape at ``d = 96`` (staged), ``128`` and ``256`` (direct), fp32 products,
    forward and backward with the parameters' backward on the card: the kernels' window equals
    the PyTorch reference's and the autograd event loop's within the bounds of
    ``test_local_kernels_equal_the_reference_fp32_cuda``, with identical decisions."""
    model, inputs = _case(_recipe_shape(d, hidden))
    kernels = ek.EventKernelSet(local=True)
    ref = _run(model, model, inputs, _objective_live)
    plain = _run(model, partial(ef.forward_events, model, trim=trim), inputs, _objective_live)
    got = _run(model, _on(model, kernels, torch.float32, trim=trim), inputs, _objective_live)
    (kern,) = kernels.kernels.values()
    assert kern.staged == (d < 120) and kern.spec.d == d and kern.spec.H == hidden
    slots = ef.live_slots(ref["info"]["event_valid"]) if trim else None
    scale = max(1.0, float(ref["logits"].abs().max()))
    for other in (ref, plain):
        _assert_same(other, got, value=1.5e-5 * scale, grad=2e-4, slots=slots)
    again = _run(model, _on(model, kernels, torch.float32, trim=trim), inputs, _objective_live)
    _assert_same(got, again, value=1.5e-5 * scale, grad=2e-4)  # the replayed graphs


#: Under bf16 the logits are quantised, and at the recipe's shape (the twelve best of 64 cells)
#: near-ties part the decisions of two implementations that round differently
#: (``docs/wev_fused_event.md``, "bf16, on the card"): the kernels and the reference agreed in
#: 0.83 to 0.96 of the slot entries at ``d = 64`` (the kernels of before), 0.76 to 0.92 at 96
#: and 0.89 to 0.98 at 128, and their gradients differed by 3 to 15 % (relative L2), on twelve
#: inputs each (``docs/kernel_width.md``). So the small shape's bound on the decisions (0.9) is
#: not this shape's: the floors here are what a kernel that reads a wrong value would miss
#: (it agrees nowhere), and the bounds of ``test_trimmed_kernels_under_bf16_cuda`` hold on the
#: first slot (one round from the same state) and wherever every decision agrees.
BF16_DECISIONS = 0.6
BF16_GRADIENTS = 0.3


@needs_card
@pytest.mark.parametrize("d", [64, 96, 128])
def test_wide_kernels_under_bf16_cuda(d: int) -> None:
    """The recipe's shape under bf16 autocast (a training step's products) against the PyTorch
    reference with the same rounding, forward and backward, on three inputs."""
    model, _ = _case(_recipe_shape(d), margin=False)
    for seed in (3, 4, 5):
        inputs = _inputs(model, seed=seed, b=6, t=32)
        kernels = ek.EventKernelSet(local=True)
        plain = _run(model, _reference(model, torch.bfloat16), inputs, _objective_live)
        got = _run(model, _on(model, kernels, torch.bfloat16), inputs, _objective_live)
        (kern,) = kernels.kernels.values()
        assert kern.staged == (d < 120) and kern.half
        have, want = got["info"]["unit_logits"].float(), plain["info"]["unit_logits"].float()
        scale = float(want.abs().max())
        # one round from the same state: the logits of the first slot
        assert float((have[:, 0] - want[:, 0]).abs().max()) < 0.02 * scale
        same = float((got["info"]["cell_idx"] == plain["info"]["cell_idx"]).float().mean())
        num = sum(float((got["grads"][n] - g).square().sum()) for n, g in plain["grads"].items())
        den = sum(float(g.square().sum()) for g in plain["grads"].values())
        assert same > BF16_DECISIONS
        assert (num / den) ** 0.5 < BF16_GRADIENTS
        if same == 1.0:
            assert float((got["logits"] - plain["logits"]).abs().max()) < 0.02 * float(
                plain["logits"].abs().max()
            )
            assert (num / den) ** 0.5 < 0.05
