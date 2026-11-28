"""The HSN write of the keyed word cells with the size-matched reader shift, a reader of seven
blocks and a bank of two units
(``configs/experiments/hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml``, the user's decision of
28 Nov 2026).

It is ``hsn_t_memory_words_carry_bal_qk_write.yaml`` (unchanged) with four keys changed,
``model.reader_layers=7``, ``model.reader_rotary_pairs=[20,20,20,20,20,20,0]``,
``model.reader_qk_norm=[false,false,false,false,false,false,true]`` (the parent's pattern: only
the top block unrotated, only it normalised) and ``model.n_units=2``, and nothing else: the same
configuration and so the same configuration hash once the run's name and notes are aligned, on
the CPU profile, with the card's lines and with the whole CUDA arm. It loads, validates and builds
on the CPU with the measured runs' 3,344,267 trainable parameters (the parent's 3,405,689: the
parameters move from the unit bank to the reader). The CUDA arm's lines are the parent's.

A spec on it with a set's data lines and the CUDA arm's lines expands to the arm ids the measured
runs recorded: code native without ``hardware.reader_compile`` (spec ``fields_27k_fm_shift``, run
at 115cbaf: 0.9328 dev bits per byte, 81.66 % next-byte accuracy) and bio prose with it (spec
``fields_27k_fm_shift_all``, run at 115cbaf: 1.2102, 74.82 %). Both specs set the keys as arm
overrides on ``hsn_t_memory_words_carry_bal_qk.yaml``, the parent's parent. They live outside the
repository (``~/hsn-experiments/first-mention/specs``); what they pass is written out here.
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
from test_hsn_t_memory_words_carry_bal_qk_recipe import FUSED
from test_hsn_t_memory_words_carry_bal_qk_write_recipe import (
    ARM_LINES,
    AS_RUN,
    CARD,
    CUDA_ARM,
    FAMILY,
    HARDWARE,
    MODE,
    RC,
    WRITE,
    WRITE_PARAMS,
)
from test_hsn_t_memory_words_carry_bal_recipe import CODE_NATIVE
from test_hsn_t_memory_words_recipe import _named_as

EXPERIMENTS = REPO_ROOT / "configs" / "experiments"
DATA = REPO_ROOT / "configs" / "data"
RECIPE = EXPERIMENTS / "hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml"
PARENT = EXPERIMENTS / "hsn_t_memory_words_carry_bal_qk_write.yaml"
#: the parent's parent, on which the measured arms set every key
GRANDPARENT = EXPERIMENTS / "hsn_t_memory_words_carry_bal_qk.yaml"
#: the four keys this recipe changes on its parent, as arm overrides (the measured arms' order)
SHIFT = (
    "model.reader_layers=7",
    "model.reader_rotary_pairs=[20,20,20,20,20,20,0]",
    "model.reader_qk_norm=[false,false,false,false,false,false,true]",
    "model.n_units=2",
)
#: the same keys as configuration keys: (this recipe, its parent)
SHIFT_KEYS: dict[str, tuple[Any, Any]] = {
    "model.reader_layers": (7, 4),
    "model.reader_rotary_pairs": ([20, 20, 20, 20, 20, 20, 0], [20, 20, 20, 0]),
    "model.reader_qk_norm": (
        [False, False, False, False, False, False, True],
        [False, False, False, True],
    ),
    "model.n_units": (2, 8),
}
#: the measured runs' param_count
SHIFT_PARAMS = 3_344_267
#: where the parameters go: (this recipe, its parent) for the modules that change
MOVED = {
    "reader": (2_206_320, 1_278_480),
    "units": (328_832, 1_315_328),
    "scorer": (922, 3_688),
}
#: bio prose's data lines (its contexts: the text and its padding, as code native's, and its own)
BIO_PROSE = (
    "data.dataset=fields_bio_prose",
    "data.manifest=data/fields_bio_prose/manifest.json",
    "data.tasks=[fields_bio_prose]",
    "data.variants=[out_of_range]",
    "model.word_contexts=[0,6,10]",
)
#: what the measured arms passed on hsn_t_memory_words_carry_bal_qk.yaml after the data lines:
#: the keyed cells' two keys, the shift, the compile mode and the segments (``AS_RUN`` is the
#: parent's arm, with the shift before the compile mode)
AS_RUN_SHIFT = (*AS_RUN[:2], *SHIFT, *AS_RUN[2:])
#: the measured runs, 9,000 steps x 3 windows, seed 0: code native without the compiled reader
#: (spec fields_27k_fm_shift) and bio prose with it (spec fields_27k_fm_shift_all)
MEASURED = {"f27_code_native_word_xw3_r7u2/s0": "8ad2ae49e2f57f7a"}
MEASURED_RC = {"f27_bio_prose_word_xw3_r7u2_rc/s0": "dcfded8be9f7f36e"}


def test_recipe_loads_with_the_reader_shift() -> None:
    cfg, parent = load_config(RECIPE), load_config(PARENT)
    assert cfg.model_name == "hsn_t" and family_of(cfg) == "hsn_t"
    m, p, t = cfg.model, parent.model, cfg.train
    assert (m.reader_width, m.reader_layers, m.n_units) == (160, 7, 2)
    assert (p.reader_width, p.reader_layers, p.n_units) == (160, 4, 8)
    # the parent's pattern: only the top block unrotated, and only it normalised
    assert m.reader_rotary_pairs == [20] * 6 + [0] and p.reader_rotary_pairs == [20] * 3 + [0]
    assert m.reader_qk_norm == [False] * 6 + [True] and p.reader_qk_norm == [False] * 3 + [True]
    # the memory core's other sizes are the parent's: cells, graph, the router's K
    assert (m.d, m.n_cells, m.in_degree, m.k_select) == (64, 64, 4, 12)
    # the parent's keyed cells, segments, carry, word events and loss
    assert (m.word_cells, m.word_cells_value) == ("hash", "word")
    assert (t.tbptt_windows, t.grad_accum) == (3, 3)
    assert m.reader_span is None and m.reader_carry == 256 and reader_carried(m)
    assert (m.write_events, m.word_address, m.word_contexts) == ("word", "exact", [0, 6])
    assert m.cell_attention_heads == 0
    assert t.aux_enabled == ["balance"] and t.lambda_b == 0.02 and t.lr == 1.25e-3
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
def test_recipe_is_its_parent_with_the_shift(hardware: tuple[str, ...]) -> None:
    cfg = load_config(RECIPE, list(hardware))
    parent = load_config(PARENT, list(hardware))
    # the four keys, the run's name and its notes, and nothing else in the whole configuration
    changed = _changed(cfg, parent)
    assert {k: v for k, v in changed.items() if k not in ("run_id", "notes")} == SHIFT_KEYS
    assert {"run_id", "notes"} <= changed.keys()
    # so it is the parent with those overrides, and the parent's parent with the eight
    on_parent = load_config(PARENT, [*hardware, *SHIFT])
    assert config_view(cfg) == config_view(on_parent)  # what the arm id reads
    assert config_hash(_named_as(cfg, PARENT)) == config_hash(on_parent)
    on_grandparent = load_config(GRANDPARENT, [*hardware, *WRITE, *SHIFT])
    assert config_view(cfg) == config_view(on_grandparent)
    assert config_hash(_named_as(cfg, GRANDPARENT)) == config_hash(on_grandparent)
    assert config_hash(cfg) != config_hash(parent)
    # the keys set again change nothing
    assert config_hash(load_config(RECIPE, [*hardware, *SHIFT])) == config_hash(cfg)


def test_recipe_takes_the_cuda_arm_lines_on_the_card() -> None:
    """The parent's CUDA arm: on the card's lines the two speed keys, the fused event block and
    the compiled reader change those four keys only, and both scopes take the recipe with a bank
    of two units and seven blocks. The CPU profile of the file refuses the block and the reader
    compile, and the family lines' reduce-overhead refuses the segments."""
    card = load_config(RECIPE, list(CARD))
    fast = load_config(RECIPE, list(CUDA_ARM))
    assert _changed(fast, card) == {
        "hardware.message_gradients": ("state", "autocast"),
        "hardware.round_products": ("merged", "separate"),
        "hardware.event_kernel": ("fused", "compiled"),
        "hardware.reader_compile": ("default", "none"),
    }
    assert event_kernel_scope_error(fast) is None
    assert reader_compile_scope_error(fast) is None
    with pytest.raises(ValueError, match="CUDA only"):
        load_config(RECIPE, [FUSED])
    with pytest.raises(ValueError, match="compile_mode=none"):
        load_config(RECIPE, [RC])
    with pytest.raises(ValueError, match="CUDA graphs"):
        load_config(RECIPE, ["profile=rtx3060", "hardware.compile_mode=reduce-overhead"])


def test_recipe_builds_on_the_cpu_with_the_shift() -> None:
    """The model builds on the CPU with the measured runs' parameter count. Against the parent
    only the reader (three more blocks), the unit bank (two units of eight) and the scorer's
    unit outputs change size; the keyed cells, the decoder and the rest are the parent's."""
    cfg, parent = load_config(RECIPE), load_config(PARENT)
    model, before = HSNT.from_config(cfg), HSNT.from_config(parent)
    report, was = model.param_report(), before.param_report()
    assert report["total_trainable"] == SHIFT_PARAMS
    assert was["total_trainable"] == WRITE_PARAMS
    changed = {k: (report[k], was[k]) for k in report if k != "total" and report[k] != was[k]}
    assert changed == {**MOVED, "total_trainable": (SHIFT_PARAMS, WRITE_PARAMS)}
    moved = sum(new - old for new, old in MOVED.values())
    assert moved == SHIFT_PARAMS - WRITE_PARAMS == -61_422
    # the reader: three more blocks of the parent's size, its parts outside the blocks unchanged
    new, old = MOVED["reader"]
    per_block, rest = divmod(new - old, 3)
    assert rest == 0 and old - 4 * per_block == new - 7 * per_block > 0
    # the bank: a quarter of the parent's units
    assert MOVED["units"][1] == 4 * MOVED["units"][0]
    assert report["word_cells"] == was["word_cells"] and model.word_cells is not None


def _arms(
    tmp_path: Path,
    name: str,
    config: Path,
    arm: list[str],
    *,
    label: str,
    family: tuple[str, ...],
    data: tuple[str, ...],
) -> dict[str, str]:
    """The arm ids of a spec with ``fields_27k_fm_shift``'s base lines and protocol, the
    ``family`` lines of hsn_t and one arm ``label`` on ``config`` with the ``data`` lines of a
    field set and ``arm`` after them."""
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
                "config": str(GRANDPARENT.relative_to(REPO_ROOT)),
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
        "seeds": [0],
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


def test_recipe_arms_are_the_measured_runs(tmp_path: Path) -> None:
    """A spec on the recipe with code native's data lines and the arm's compile mode expands to
    the arm id of the run without the compiled reader (spec fields_27k_fm_shift), and with bio
    prose's data lines and ``hardware.reader_compile`` to the run with it (spec
    fields_27k_fm_shift_all), as the specs that ran them do (every key as an arm override on the
    parent's parent); so does a spec whose family lines are the CUDA arm. Without the arm's
    compile mode the family lines' reduce-overhead refuses the segments, and the parent alone is
    another arm."""
    code, bio = "f27_code_native_word_xw3_r7u2", "f27_bio_prose_word_xw3_r7u2_rc"
    kw: dict[str, Any] = {"label": code, "family": FAMILY, "data": CODE_NATIVE}
    as_run = _arms(tmp_path, "as_run", GRANDPARENT, list(AS_RUN_SHIFT), **kw)
    from_recipe = _arms(tmp_path, "from_recipe", RECIPE, [MODE], **kw)
    on_parent = _arms(tmp_path, "on_parent", PARENT, [*SHIFT, MODE], **kw)
    assert from_recipe == as_run == on_parent == MEASURED
    rc_kw: dict[str, Any] = {"label": bio, "family": FAMILY, "data": BIO_PROSE}
    rc_as_run = _arms(tmp_path, "rc_as_run", GRANDPARENT, [*AS_RUN_SHIFT, RC], **rc_kw)
    rc_recipe = _arms(tmp_path, "rc", RECIPE, [MODE, RC], **rc_kw)
    assert rc_recipe == rc_as_run == MEASURED_RC
    # the CUDA arm as the family lines (its profile line is the base's)
    header = _arms(tmp_path, "header", RECIPE, [], label=bio, family=ARM_LINES, data=BIO_PROSE)
    assert header == MEASURED_RC
    with pytest.raises(SpecError, match="CUDA graphs"):
        _arms(tmp_path, "no_mode", RECIPE, [], **kw)
    parent = _arms(tmp_path, "parent", PARENT, [MODE], **kw)
    assert not set(parent.values()) & {*MEASURED.values(), *MEASURED_RC.values()}
