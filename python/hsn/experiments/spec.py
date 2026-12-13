"""Sweep specs (P1.11): one YAML file per sweep, expanded deterministically into arms with stable
ids. Imports without torch.

::

    name: p1_11_validation
    base: {config: configs/experiments/g1_ref_a1.yaml, overrides: [profile=rtx3060, ...]}
    families:                      # optional: per-family config + overrides, after base
      gru: {config: configs/baselines/gru_2m.yaml, overrides: [train.warmup_steps=200]}
    protocol: {name: reads_state, diag_every: 500, eval_batch: 128, probe_batch: 64}
    timing: false                  # true: the arm runs alone on an idle card and an idle CPU
    constants: {chance: 0.0208333}
    seeds: [0]
    rules: {verdicts: {...}, early_stop: [...]}     # hsn.experiments.rules
    arms:
      - name: bridge
        family: hsn                # checked against the resolved model_name (family_of)
        variant: pdg               # or {name: cell_offset, offset_std: 0.5}
        overrides: [train.lr=0.001]
        grid: {model.d: [64, 128]} # optional, cartesian product in the declared order
        seeds: [0, 1, 2]
        protocol: {diag_every: 25} # merged over the sweep's protocol (unless it names another)
        timing: true
        constants: {ref_dev: 0.0696}

**Expansion** goes arm entry, grid point (in declared order), seed. The configuration overrides are
applied in the order base, family, arm, grid, ``seed=<s>``, and ``run_id=<slug>-s<seed>-<id12>``
(set by the harness), later winning; :func:`hsn.config.load_config` validates the result, so an
unknown key raises. Config paths are relative to the repository root of the imported ``hsn``.
Labels (``name[k=v,...]/s<seed>``) are unique within a sweep.

**Arm id** (:func:`arm_identity`): the first 16 hex digits of blake2b over the canonical JSON of the
resolved configuration's non-default values (``model_dump(exclude_defaults=True)``, without
``run_id`` and ``notes``: a new configuration key with a default leaves every id unchanged; a
changed default is a code change, tracked like any code change by the recorded commit), the data
(blake2b of the manifest file), the model family, the variant and its parameters, the protocol's
name, version and science parameters (not the execution-only :data:`EXECUTION_ONLY` ones, which
change speed and rounding only), and the early-stop rules that apply to the arm, with the arm's
constants substituted (two arms whose stops differ only by a constant are different arms). The seed
sits in the configuration. Verdict rules are not part of the id: they are pure functions of the
stored record. The *group id* is the same hash without the seed (seeds of one recipe); the *memory
key* hashes what sets the device memory (model and baseline blocks, batch, unroll, hardware,
variant, protocol execution parameters).

**Checks at expansion** (errors over silence): a CUDA arm that does not pin
``hardware.compile_mode`` in its overrides (profile defaults change: ``profile:rtx3060`` compiles by
default once P2.8 is merged), a compile mode on a baseline (P2.8 compiles the HSN window only; a
baseline would train eager under a compiled label; a baseline arm compiles with
``hardware.baseline_compile``, which an HSN arm may not set), a family that does not match the
configuration's
``model_name``, a variant on a baseline, a variant other than ``pdg`` with ``hardware.compile_mode``
set (untested under P2.8's compiled window), ``routing=random`` with the reads-state protocol (its
evaluation draws batch-shaped random numbers, so the batched probe would not match), protocol steps
beyond the schedule, duplicate labels, and every check of :func:`hsn.experiments.rules.check_rules`.

**P1.14 protocol keys** (approved with the P1.14 plan):
- ``max_step_s`` and ``step_time_approval``: the step-time guard. Execution-only, so not in the id.
- ``diag_dense_every`` and ``diag_windows``: the mixed cadence. The windows are derived from the
  arm's rules at expansion; both keys are in the id only when not at their defaults, see
  :data:`IDENTITY_DEFAULTS`.
- reads_state ``version``: 2 adds probe v2. It fills the id's existing protocol-version slot, so
  version 1 is today's payload. P1.15: 3 adds probe v3 after v1 and v2 (the same slot: version 1
  and 2 arms keep their ids).

The step-time refusals happen at enqueue (:func:`hsn.experiments.db.enqueue_arms`), not here, so
expansion of every existing spec is unchanged.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from hsn.config import (
    HASH_EXCLUDED,
    REPO_ROOT,
    GatedDeltaNetBaselineConfig,
    RunConfig,
    config_hash,
    load_config,
)
from hsn.experiments.rules import (
    Cadence,
    RuleSet,
    check_rules,
    merge_windows,
    parse_rules,
    resolved_early_stop,
    rule_windows,
)
from hsn.experiments.steptime import STEP_TIME_LIMIT_S

__all__ = [
    "EXECUTION_ONLY",
    "FAMILIES",
    "PROTOCOL_PARAMS",
    "PROTOCOL_SOURCES",
    "Arm",
    "SpecError",
    "SweepSpec",
    "arm_identity",
    "canonical",
    "digest",
    "expand",
    "family_of",
    "load_spec",
    "slug",
]

FAMILIES = (
    "hsn",
    "hsn_t",
    "hsn_t_nomem",
    "reader",
    "gru",
    "transformer",
    "selective_ssm",
    "gated_deltanet",
)
Family = Literal[
    "hsn", "hsn_t", "hsn_t_nomem", "reader", "gru", "transformer", "selective_ssm", "gated_deltanet"
]
#: The families trained by the HSN's window trainer: the HSN and HSN-T (``docs/hsn_t.md``).
#: ``hsn_t_nomem`` (HSN-T without its memory) is not one: the generic trainer trains it.
HSN_FAMILIES = ("hsn", "hsn_t")
# P1.14: the step-time guard's limit and approval decide whether an arm may run, not what it
# computes; P1.16: neither do the kept mid-run checkpoints (keep_every, keep_last)
EXECUTION_ONLY = frozenset(
    {
        "eval_batch",
        "probe_batch",
        "checkpoint",
        "sleep_s",
        "max_step_s",
        "step_time_approval",
        "keep_every",
        "keep_last",
        "diagnostics",
        "gc_freeze",
    }
)
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_NAME_RE = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"


class SpecError(ValueError):
    """A sweep spec that cannot be expanded."""


def canonical(obj: Any) -> str:
    """Canonical JSON: sorted keys, compact, ASCII, no NaN."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def digest(obj: Any, n: int = 16) -> str:
    """The first ``n`` hex digits of blake2b over :func:`canonical` of ``obj``."""
    return hashlib.blake2b(canonical(obj).encode(), digest_size=32).hexdigest()[:n]


def slug(text: str) -> str:
    """``text`` mapped to the run-id alphabet ``[A-Za-z0-9._-]`` (config.py's run_id rule)."""
    out = _SLUG_RE.sub("-", text).strip("-._")
    return out or "arm"


# --------------------------------------------------------------------------------------------------
# Protocol parameters (torch-free; the protocols themselves are hsn.experiments.protocols)
# --------------------------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _TrainParams(_Strict):
    steps: int | None = Field(default=None, ge=1)  # None: train.steps (the schedule horizon)
    eval_batch: int | None = Field(default=None, ge=1)  # None: train.batch
    # retained also keeps intermediate evidence after success, including the best evaluated
    # checkpoint. This is storage policy only; final metrics still come from the final weights.
    checkpoint: Literal["final", "retained", "none"] = "final"
    # The switch of the in-training diagnostics (10 Nov 2026; execution-only: the training is the
    # same with or without them, so the arm keeps its id). False: no diagnostic sample is taken
    # during training whatever diag_every, diag_dense_every, diag_windows and diag_stability say
    # (no hooks, no state window, nothing compiled for them); the record's ``diagnostics`` is
    # empty and ``diagnostics_enabled`` false. Evaluations, kept checkpoints, the end-of-run state
    # statistics and the probes are not diagnostics in this sense and still run. A rule that reads
    # a ``diag:`` value then has nothing to read, which expansion refuses (errors over silence).
    diagnostics: bool = True
    # Execution-only: freeze the garbage collector's long-lived objects once the compiled graphs
    # are warm (hsn.experiments.protocols). A compiled run holds about a million tracked objects;
    # every full collector pass walked them for 0.3 s with the card idle, some ten times a
    # thousand steps. False: the collector is left alone.
    gc_freeze: bool = True
    diag_window_docs: int = Field(default=4, ge=1)  # documents of the diagnostics window
    diag_stability: bool = False
    diag_sensitivity_epsilon: float = Field(default=1e-3, gt=0, allow_inf_nan=False)
    diag_sensitivity_position: int = Field(default=64, ge=0)
    diag_sensitivity_horizon: int = Field(default=8, ge=1)
    # P1.14, the step-time guard (hsn.experiments.steptime): the limit on the median step time,
    # and the approval note ("<who, when>") an arm above the 0.5 s rule (or an eager CUDA HSN arm)
    # needs at enqueue; both execution-only
    max_step_s: float = Field(default=STEP_TIME_LIMIT_S, gt=0.0)
    step_time_approval: str = ""
    # P1.16, kept checkpoints (hsn.experiments.protocols): a mid-run checkpoint every keep_every
    # steps (0: off; a harness setting of the trainer, never train.ckpt_every, so the configuration
    # and the training are unchanged), of which the newest keep_last stay on disk beside the final
    # one; a failed run is re-scored from the newest one before its first guard event (the
    # record's "partial"). Both execution-only
    keep_every: int = Field(default=0, ge=0)
    keep_last: int = Field(default=2, ge=1)


Window = tuple[int, int]


class _DiagCadence(_TrainParams):
    """P1.14's mixed diagnostic cadence: with ``diag_dense_every`` > 0, diagnostics every
    ``diag_dense_every`` steps inside ``diag_windows`` (the windows the arm's rules read, derived at
    expansion and merged with any the spec gives) and every ``diag_every`` steps elsewhere."""

    diag_dense_every: int = Field(default=0, ge=0)
    diag_windows: tuple[Window, ...] = ()

    @field_validator("diag_windows")
    @classmethod
    def _windows(cls, value: tuple[Window, ...]) -> tuple[Window, ...]:
        for lo, hi in value:
            if lo < 1 or hi < lo:
                raise ValueError(f"a diagnostics window [lo, hi] needs 1 <= lo <= hi, got {lo, hi}")
        return value


class ReadsStateParams(_DiagCadence):
    """The 5(b) training recipe (in the spec's overrides) plus the 5(c) edit probe."""

    name: Literal["reads_state"]
    # P1.14: version 2 adds probe v2, the vocabulary-matched edit (hsn.experiments.probe); the
    # version is the arm id's protocol version, so version 1 arms keep their ids. P1.15: version
    # 3 adds probe v3 (key-addressed edits of the later queries) after v1 and v2
    version: Literal[1, 2, 3] = 1
    diag_every: int = Field(default=500, ge=0)  # 0: no diagnostics during training
    diag_docs: int = Field(default=32, ge=1)  # documents of trained_state
    n_train: int = Field(default=0, ge=0)  # 0: the whole split
    n_dev: int = Field(default=0, ge=0)
    probe_batch: int = Field(default=64, ge=2)


class TrainEvalParams(_DiagCadence):
    name: Literal["train_eval"]
    diag_every: int = Field(default=0, ge=0)
    diag_docs: int = Field(default=32, ge=1)
    n_train: int = Field(default=0, ge=0)
    n_dev: int = Field(default=0, ge=0)


class OverfitParams(_DiagCadence):
    """The G1 overfit recipe: the first ``n_docs`` training documents as train and dev."""

    name: Literal["overfit"]
    n_docs: int = Field(default=64, ge=1)
    diag_every: int = Field(default=50, ge=0)
    thresholds: tuple[float, ...] = (0.90, 0.99)


class DryRunParams(_TrainParams):
    """No training: a synthetic record (queue tests, end-to-end checks of a spec)."""

    name: Literal["dry_run"]
    sleep_s: float = Field(default=0.0, ge=0.0)
    fail: bool = False
    accuracy: float = 0.5
    record: dict[str, Any] = Field(default_factory=dict)  # merged into the synthetic record


class CheckpointCaptureParams(_Strict):
    """Replay a recorded prefix on disposable weights, capturing selected pre-update states."""

    steps: tuple[int, ...]
    trace: str = Field(min_length=1)
    trace_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rtol: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    atol: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @field_validator("steps")
    @classmethod
    def _steps(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or value != tuple(sorted(set(value))) or value[0] < 1:
            raise ValueError("capture steps must be positive, unique and increasing")
        return value


class SpikeDiagnosticParams(_TrainParams):
    """Bounded investigations; capture advances disposable copies only, never production."""

    name: Literal["spike_diagnostic"]
    steps: Literal[1] = 1
    checkpoint: Literal["none"] = "none"
    parent_exp: int = Field(ge=1)
    dump: str = Field(min_length=1)
    dump_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    stage: Literal["reproduce", "isolate", "trace", "update", "compare", "capture"]
    capture: CheckpointCaptureParams | None = None
    modes: tuple[Literal["eager", "compiled"], ...] = ("eager",)
    repeats: int = Field(default=2, ge=2, le=4)
    deterministic: bool = True
    target_doc: int | None = Field(default=None, ge=0)
    monitor_docs: int = Field(default=32, ge=1)
    timeout_s: int = Field(default=300, ge=10, le=1200)
    reference_checkpoint: str | None = None
    reference_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    reference_mode: Literal["next_window", "same_window_weights"] = "next_window"
    reference_selectors: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()  # earlier labels in this sweep; all must have succeeded

    @model_validator(mode="after")
    def _capture(self) -> SpikeDiagnosticParams:
        if self.reference_selectors and (
            self.reference_checkpoint is None or self.reference_mode != "same_window_weights"
        ):
            raise ValueError("reference selectors require same_window_weights and a checkpoint")
        if any(not selector.strip() for selector in self.reference_selectors) or len(
            set(self.reference_selectors)
        ) != len(self.reference_selectors):
            raise ValueError("reference selectors must be nonempty and unique")
        if (self.stage == "capture") != (self.capture is not None):
            raise ValueError("capture settings are required only for the capture stage")
        if self.capture is not None and (
            len(self.modes) != 1
            or self.reference_checkpoint is not None
            or self.target_doc is not None
        ):
            raise ValueError(
                "capture uses one original mode without reference/document interventions"
            )
        return self

    @field_validator("modes")
    @classmethod
    def _modes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("modes must be nonempty and unique")
        return value


ProtocolParams = Annotated[
    ReadsStateParams | TrainEvalParams | OverfitParams | DryRunParams | SpikeDiagnosticParams,
    Field(discriminator="name"),
]
PROTOCOL_PARAMS: dict[str, type[_TrainParams]] = {
    "reads_state": ReadsStateParams,
    "train_eval": TrainEvalParams,
    "overfit": OverfitParams,
    "dry_run": DryRunParams,
    "spike_diagnostic": SpikeDiagnosticParams,
}
PROTOCOL_VERSION = {name: 1 for name in PROTOCOL_PARAMS}
#: P1.16: the training protocols also write ``partial`` (a failed arm's re-scored kept checkpoint)
PROTOCOL_SOURCES: dict[str, tuple[str, ...]] = {
    "reads_state": ("trained", "probe", "final", "partial"),
    "train_eval": ("trained", "final", "partial"),
    "overfit": ("overfit", "final"),
    "dry_run": ("trained", "probe", "probe_v2", "probe_v3", "overfit", "final", "partial"),
    "spike_diagnostic": (),
}


def protocol_sources(params: Any) -> tuple[str, ...]:
    """The scalar rule sources a protocol writes (P1.14: reads_state version 2 adds probe_v2;
    P1.15: version 3 adds probe_v3 too)."""
    sources = PROTOCOL_SOURCES[params.name]
    version = getattr(params, "version", 1)
    if params.name == "reads_state" and version >= 2:
        sources = (*sources, "probe_v2")
    if params.name == "reads_state" and version >= 3:
        sources = (*sources, "probe_v3")
    return sources


def protocol_params(
    raw: Mapping[str, Any],
) -> ReadsStateParams | TrainEvalParams | OverfitParams | DryRunParams | SpikeDiagnosticParams:
    name = raw.get("name")
    if name not in PROTOCOL_PARAMS:
        raise SpecError(f"protocol name must be one of {sorted(PROTOCOL_PARAMS)}, got {name!r}")
    try:
        params = PROTOCOL_PARAMS[str(name)].model_validate(dict(raw))
    except ValidationError as exc:
        raise SpecError(f"protocol {name}: {exc}") from exc
    assert isinstance(
        params,
        (ReadsStateParams, TrainEvalParams, OverfitParams, DryRunParams, SpikeDiagnosticParams),
    )
    return params


# --------------------------------------------------------------------------------------------------
# Spec schema
# --------------------------------------------------------------------------------------------------


class BaseRecipe(_Strict):
    config: str
    overrides: list[str] = Field(default_factory=list)


class FamilyRecipe(_Strict):
    config: str | None = None
    overrides: list[str] = Field(default_factory=list)


class VariantSpec(_Strict):
    name: str
    offset_std: float | None = None


Scalar = float | int | str | bool


class ArmSpec(_Strict):
    name: str = Field(pattern=_NAME_RE)
    family: Family | None = None
    config: str | None = None
    variant: str | VariantSpec | None = None
    overrides: list[str] = Field(default_factory=list)
    grid: dict[str, list[Any]] = Field(default_factory=dict)
    seeds: list[int] | None = None
    protocol: dict[str, Any] = Field(default_factory=dict)
    timing: bool | None = None
    constants: dict[str, Scalar] = Field(default_factory=dict)

    @field_validator("grid")
    @classmethod
    def _grid(cls, value: dict[str, list[Any]]) -> dict[str, list[Any]]:
        for key, values in value.items():
            if not values:
                raise ValueError(f"grid {key}: no values")
            if key != "variant" and "=" in key:
                raise ValueError(f"grid key {key!r} must be a dotted config key")
        return value


class SweepSpec(_Strict):
    name: str = Field(pattern=_NAME_RE)
    description: str = ""
    base: BaseRecipe
    families: dict[str, FamilyRecipe] = Field(default_factory=dict)
    protocol: dict[str, Any]
    timing: bool = False
    constants: dict[str, Scalar] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=lambda: [0])
    rules: dict[str, Any] | None = None
    arms: list[ArmSpec] = Field(min_length=1)

    @field_validator("families")
    @classmethod
    def _families(cls, value: dict[str, FamilyRecipe]) -> dict[str, FamilyRecipe]:
        unknown = set(value) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown model families {sorted(unknown)}; known: {FAMILIES}")
        return value


def load_spec(path: str | Path) -> tuple[SweepSpec, str]:
    """Parse a spec file; returns the spec and its text (stored at enqueue)."""
    text = Path(path).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise SpecError(f"{path}: a sweep spec is a mapping")
    try:
        return SweepSpec.model_validate(raw), text
    except ValidationError as exc:
        raise SpecError(f"{path}: {exc}") from exc


# --------------------------------------------------------------------------------------------------
# Expansion
# --------------------------------------------------------------------------------------------------


@dataclass
class Arm:
    """One expanded arm: everything a worker needs to run it, and its identity."""

    label: str
    name: str
    position: int
    family: str
    variant: str
    variant_params: dict[str, Any]
    seed: int
    config_path: str
    overrides: list[str]
    config: RunConfig
    protocol: (
        ReadsStateParams | TrainEvalParams | OverfitParams | DryRunParams | SpikeDiagnosticParams
    )
    timing: bool
    constants: dict[str, Any]
    data_hash: str
    arm_id: str
    group_id: str
    memory_key: str
    run_id: str
    early_stop: list[dict[str, Any]] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return self.protocol.steps or self.config.train.steps


def _value_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value)


def _label_value(value: Any) -> str:
    if isinstance(value, Mapping):
        return ",".join(f"{k}={_label_value(v)}" for k, v in value.items())
    if isinstance(value, float):
        return f"{value:g}"
    return _value_text(value)


def _resolve_path(path: str, repo: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else repo / p


def data_hash(cfg: RunConfig, repo: Path, *, required: bool) -> str:
    """blake2b of the data manifest (the data's identity: the manifest holds the shard hashes)."""
    manifest = cfg.data.manifest
    if manifest is None:
        if required:
            raise SpecError("data.manifest is not set")
        return "none"
    path = _resolve_path(str(manifest), repo)
    if not path.exists():
        if required:
            raise SpecError(f"data manifest {path} does not exist (build the dataset first)")
        return "none"
    return hashlib.blake2b(path.read_bytes(), digest_size=32).hexdigest()[:16]


def config_view(cfg: RunConfig) -> dict[str, Any]:
    """The non-default values of the resolved configuration, without ``run_id`` and ``notes``
    and without the evaluation-only sections (:data:`hsn.config.HASH_EXCLUDED`: ``eval.*``
    changes nothing a run trains, so it is not part of an arm's identity)."""
    view = cfg.model_dump(mode="json", exclude_defaults=True)
    view.pop("run_id", None)
    view.pop("notes", None)
    for section in HASH_EXCLUDED:
        view.pop(section, None)
    return view


#: P1.14: protocol keys that enter the arm id only when they differ from these values, so that every
#: arm from before them keeps its id
IDENTITY_DEFAULTS: dict[str, Any] = {
    "diag_stability": False,
    "diag_sensitivity_epsilon": 1e-3,
    "diag_sensitivity_position": 64,
    "diag_sensitivity_horizon": 8,
    "diag_dense_every": 0,
    "diag_windows": [],
    "capture": None,
    "reference_selectors": [],
}


def arm_identity(
    cfg: RunConfig,
    *,
    family: str,
    variant: str,
    variant_params: Mapping[str, Any],
    protocol: Mapping[str, Any],
    early_stop: Sequence[Mapping[str, Any]],
    data: str,
) -> tuple[str, str]:
    """``(arm_id, group_id)`` (module docstring). ``protocol`` is the protocol's full parameter
    dump; the execution-only parameters are dropped here."""
    name = str(protocol["name"])
    science = {
        k: v
        for k, v in protocol.items()
        if k not in EXECUTION_ONLY
        and k != "version"
        and not (k in IDENTITY_DEFAULTS and _plain(v) == IDENTITY_DEFAULTS[k])
    }
    # Prefix caps used to silently omit later task shards. Capped arms using the corrected
    # stratified selection are different experiments; uncapped and explicit overfit ids stay.
    if name in ("reads_state", "train_eval") and (
        protocol.get("n_train", 0) or protocol.get("n_dev", 0)
    ):
        science["data_subset"] = "stratified_v1"
    version = int(protocol.get("version", PROTOCOL_VERSION[name]))  # P1.14: reads_state v2
    payload: dict[str, Any] = {
        "config": config_view(cfg),
        "data": data,
        "family": family,
        "variant": {"name": variant, **dict(variant_params)},
        "protocol": {**science, "version": version},
        "early_stop": list(early_stop),
    }
    arm_id = digest(payload)
    payload["config"] = {k: v for k, v in payload["config"].items() if k != "seed"}
    return arm_id, digest(payload)


def family_of(cfg: RunConfig) -> str:
    """The experiment family of a configuration: its ``model_name``, except that HSN-T without
    its memory (``model_name: hsn_t`` with ``model.memory = false``,
    ``docs/hsn_t_no_memory.md``) is ``hsn_t_nomem``, a family of its own: a stateless model on
    the generic trainer, kept apart from the HSN-T arms in reports and rule scopes and treated
    as a baseline by every check of the expansion (variant ``none``, no compile mode)."""
    if cfg.model_name == "hsn_t" and not cfg.model.memory:
        return "hsn_t_nomem"
    return cfg.model_name


def _plain(value: Any) -> Any:
    """Tuples as lists (a dumped protocol and a stored one compare alike)."""
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


#: The reader's position keys and their defaults: :func:`memory_key` leaves them out at these.
_READER_POSITION_DEFAULTS: dict[str, Any] = {
    "reader_position": "rotary",
    "reader_positions": 256,
    "reader_rotary_pairs": None,
    "reader_rotary_dtype": "working",
    "reader_rotary_base": 10_000.0,
    "reader_carry": 0,  # the reader's carried context (15 Nov 2026), likewise
    "reader_top_words": 0,
    "reader_mask": "document",  # the reader's attention mask (17 Nov 2026), likewise
    "reader_qk_norm": False,  # the reader's normalised queries and keys (21 Nov 2026), likewise
    "reader_short_conv": 0,  # the reader's short convolution (12 Dec 2026), likewise
}
#: The Transformer baseline's Transformer-XL keys (``baseline.transformer.*``, 17 Nov 2026) and
#: their defaults: :func:`memory_key` leaves them out at these.
_TRANSFORMER_XL_DEFAULTS: dict[str, Any] = {"position": "learned", "carry": 0}


def memory_key(cfg: RunConfig, variant: str, protocol: Mapping[str, Any]) -> str:
    dump = cfg.model_dump(mode="json")
    if dump["hardware"]["baseline_compile"] == "none":
        # the key at its default leaves every memory key as it was before the key existed (the
        # stored memory and step-time estimates of the eager baselines still apply); a compiled
        # baseline has a key of its own
        del dump["hardware"]["baseline_compile"]
    if dump["hardware"]["round_products"] == "separate":
        # likewise: the compiled round's products at their default (17 Nov 2026) stay out; with
        # the key set the step time changes, and the arm has a memory key of its own
        del dump["hardware"]["round_products"]
    if dump["hardware"]["message_gradients"] == "autocast":
        # likewise (18 Nov 2026): the messages' gradient dtype at its default stays out
        del dump["hardware"]["message_gradients"]
    if dump["hardware"]["event_kernel"] == "compiled":
        # likewise (21 Nov 2026): the event loop's kernel at its default stays out; with the
        # fused block the step time and the memory change, and the arm has a key of its own
        del dump["hardware"]["event_kernel"]
    if dump["hardware"]["reader_compile"] == "none":
        # likewise (25 Nov 2026): the reader's compile at its default stays out; compiled, the
        # step time changes, and the arm has a key of its own
        del dump["hardware"]["reader_compile"]
    if dump["model"]["memory"] is True:
        # model.memory at its default stays out, so the arms from before the key keep their
        # memory key and with it their stored step-time and memory estimates
        del dump["model"]["memory"]
    for key, default in _READER_POSITION_DEFAULTS.items():
        # the reader's position keys (15 Nov 2026) at their defaults stay out, for the same reason
        if dump["model"][key] == default:
            del dump["model"][key]
    if dump["model"]["cell_attention_heads"] == 0:
        # likewise: without the attention read of the cells an arm keeps its memory key
        del dump["model"]["cell_attention_heads"]
    if dump["model"]["write_events"] == "byte":
        # likewise: a model that writes at every byte keeps its memory key
        del dump["model"]["write_events"]
    if dump["model"]["word_address"] == "none":
        # likewise: without the word address (and its contexts, read only with it)
        del dump["model"]["word_address"]
        del dump["model"]["word_contexts"]
    if dump["model"]["word_cells"] == "off":
        # likewise (22 Nov 2026): without the keyed word cells (and their sizes, read only
        # with them) an arm keeps its memory key
        for key in [name for name in dump["model"] if name.startswith("word_cells")]:
            del dump["model"][key]
    else:
        # stage 2's two numbers stay out where they are not read or at their defaults (the
        # address prior's weight: model.word_cells=address only; the keyed gate's start), so
        # the hash arms keep the memory key they had before the keys existed
        if dump["model"]["word_cells"] == "hash":
            del dump["model"]["word_cells_kappa"]
        if dump["model"]["word_cells_gate_bias"] == 3.0:
            del dump["model"]["word_cells_gate_bias"]
    for key, default in _TRANSFORMER_XL_DEFAULTS.items():
        # the Transformer baseline's positions and cache (17 Nov 2026) at their defaults stay
        # out: every arm, of every family, keeps its memory key
        if dump["baseline"]["transformer"][key] == default:
            del dump["baseline"]["transformer"][key]
    if cfg.baseline.gated_deltanet == GatedDeltaNetBaselineConfig():
        # likewise: the Gated DeltaNet baseline's sizes (17 Nov 2026) at their defaults stay
        # out, so the arms from before the family keep their memory key (a gated_deltanet arm
        # of the default size is told apart by its model_name)
        del dump["baseline"]["gated_deltanet"]
    if dump["model"]["zero_unseen_bytes"] is False:
        # model.zero_unseen_bytes (docs/key_content.md) at its default stays out, for the same
        # reason; train.content_dropout is a train.* key and so never in the memory key
        del dump["model"]["zero_unseen_bytes"]
    if dump["model"]["unseen_bytes_as"] == "own":
        # model.unseen_bytes_as at its default stays out too; train.content_dropout_target is a
        # train.* key (the unknown rows it adds are d + reader_width parameters)
        del dump["model"]["unseen_bytes_as"]
    return digest(
        {
            "model_name": cfg.model_name,
            "model": dump["model"],
            "baseline": dump["baseline"],
            "batch": cfg.train.batch,
            "unroll": cfg.train.unroll,
            "gate_mode": cfg.train.gate_mode,  # forks a compiled graph (P2.8)
            "hardware": dump["hardware"],
            "variant": variant,
            "protocol": {
                k: protocol.get(k) for k in ("name", "eval_batch", "probe_batch", "diag_docs")
            },
            # the windows per step and per gradient segment (train.tbptt_windows, 16 Nov 2026):
            # they set the step time and the activations held; at their defaults (one window,
            # one per segment) they stay out, so every earlier arm keeps its memory key
            **({"grad_accum": cfg.train.grad_accum} if cfg.train.grad_accum != 1 else {}),
            **({"tbptt_windows": cfg.train.tbptt_windows} if cfg.train.tbptt_windows != 1 else {}),
            # the generic trainer's host reads and fused optimiser (17 Nov 2026) set the step
            # time too; at their defaults they stay out, likewise
            **({"host_sync": cfg.train.host_sync} if cfg.train.host_sync != "per_step" else {}),
            **({"fused_adamw": True} if cfg.train.fused_adamw else {}),
        }
    )


def _variant(arm: ArmSpec, family: str) -> tuple[str, dict[str, Any]]:
    from hsn.experiments.variant_names import variant_params  # torch-free

    raw = arm.variant
    if raw is None:
        name, params = ("pdg" if family in HSN_FAMILIES else "none"), dict[str, Any]()
    elif isinstance(raw, str):
        name, params = raw, {}
    else:
        name = raw.name
        params = {} if raw.offset_std is None else {"offset_std": raw.offset_std}
    if family not in HSN_FAMILIES and name != "none":
        raise SpecError(f"arm {arm.name}: variant {name!r} needs model family hsn, not {family}")
    if family in HSN_FAMILIES and name == "none":
        raise SpecError(f"arm {arm.name}: an hsn arm takes variant pdg (the model as configured)")
    try:
        return name, variant_params(name, params)
    except (ValueError, NotImplementedError) as exc:
        raise SpecError(f"arm {arm.name}: {exc}") from exc


def expand(
    spec: SweepSpec, *, repo: Path = REPO_ROOT, diagnostics: bool | None = None
) -> list[Arm]:
    """Every arm of ``spec`` in a deterministic order (module docstring); raises
    :class:`SpecError`. ``diagnostics`` overrides the protocol's switch of the in-training
    diagnostics for every training arm (``enqueue --diagnostics on|off``; ``None``: as the spec
    says). The switch is execution-only, so the arms and their ids are the same either way."""
    try:
        rules = parse_rules(spec.rules)
    except ValueError as exc:
        raise SpecError(f"rules: {exc}") from exc
    arms: list[Arm] = []
    labels: set[str] = set()
    for entry in spec.arms:
        grid_keys = list(entry.grid)
        points = list(itertools.product(*(entry.grid[k] for k in grid_keys))) or [()]
        for point in points:
            assignment = dict(zip(grid_keys, point, strict=True))
            for seed in entry.seeds if entry.seeds is not None else spec.seeds:
                arm = _expand_one(
                    spec, entry, assignment, seed, rules, repo, len(arms), diagnostics
                )
                if arm.label in labels:
                    raise SpecError(f"duplicate arm label {arm.label!r}")
                labels.add(arm.label)
                arms.append(arm)
    return arms


def _grid_label(assignment: Mapping[str, Any]) -> str:
    if not assignment:
        return ""
    short = [k.rsplit(".", 1)[-1] for k in assignment]
    keys = short if len(set(short)) == len(short) else list(assignment)
    return (
        "["
        + ",".join(f"{k}={_label_value(v)}" for k, v in zip(keys, assignment.values(), strict=True))
        + "]"
    )


def _expand_one(
    spec: SweepSpec,
    entry: ArmSpec,
    assignment: dict[str, Any],
    seed: int,
    rules: RuleSet,
    repo: Path,
    position: int,
    diagnostics: bool | None = None,
) -> Arm:
    label = f"{entry.name}{_grid_label(assignment)}/s{seed}"
    config_overrides = dict(assignment)
    if "variant" in config_overrides:
        value = config_overrides.pop("variant")
        variant_spec = VariantSpec.model_validate(value) if isinstance(value, Mapping) else value
        entry = entry.model_copy(update={"variant": variant_spec})
    grid_overrides = [f"{k}={_value_text(v)}" for k, v in config_overrides.items()]
    head = [*spec.base.overrides]
    tail = [*entry.overrides, *grid_overrides, f"seed={seed}"]
    family: str
    try:
        if entry.family is None:
            path = entry.config or spec.base.config
            family = family_of(load_config(_resolve_path(path, repo), [*head, *tail]))
        else:
            family = entry.family
        recipe = spec.families.get(family)
        config_path = entry.config or (recipe.config if recipe else None) or spec.base.config
        overrides = [*head, *(recipe.overrides if recipe else []), *tail]
        cfg = load_config(_resolve_path(config_path, repo), overrides)
    except (ValueError, OSError) as exc:
        raise SpecError(f"arm {entry.name}: {exc}") from exc
    if family not in FAMILIES:
        raise SpecError(f"arm {entry.name}: unknown model family {family!r}")
    if cfg.hardware.device == "cuda" and not any(
        o.split("=", 1)[0].strip() == "hardware.compile_mode" for o in overrides
    ):
        raise SpecError(
            f"arm {entry.name}: a CUDA arm must pin hardware.compile_mode (none or "
            "reduce-overhead) in its overrides: profile:rtx3060 compiles by default once P2.8 is "
            "merged, and an unpinned arm would change its id (and what it computes) with it"
        )
    if family_of(cfg) != family:
        raise SpecError(
            f"arm {entry.name}: family {family} but the configuration's model_name is "
            f"{cfg.model_name}"
            + ("" if cfg.model.memory else " with model.memory=false (family hsn_t_nomem)")
        )
    if family not in HSN_FAMILIES and cfg.hardware.compile_mode != "none":
        # P2.8: the generic trainer ignores the compile mode and trains a baseline eager, so a
        # record would claim a compile that never ran (a baseline compiles under its own key,
        # hardware.baseline_compile, which an arm sets next to the pinned compile_mode=none)
        raise SpecError(
            f"arm {entry.name}: hardware.compile_mode={cfg.hardware.compile_mode} compiles the HSN "
            f"training window only; a {family} baseline trains eager: pin "
            "hardware.compile_mode=none (hardware.baseline_compile compiles a baseline)"
        )
    variant, vparams = _variant(entry, family)
    # (HSN-T without its memory keeps selected_readout for the decoder's width and has no cell)
    a5 = cfg.model.memory and (cfg.model.key_address or cfg.model.selected_readout)
    if a5 and variant != "pdg":
        raise SpecError(
            f"arm {entry.name}: A5 requires variant pdg; variant {variant} may replace its "
            "scorer, cell, or readout. Ablate A5 with key_address / selected_readout flags"
        )
    if cfg.model.fast_cells and variant != "pdg":
        raise SpecError(
            f"arm {entry.name}: model.fast_cells (A8) requires variant pdg; variant {variant} "
            "may replace the router or the readout"
        )
    if cfg.model.ablate_shared_u and variant not in ("pdg", "none"):
        raise SpecError(
            f"arm {entry.name}: model.ablate_shared_u requires variant pdg; variant {variant} "
            "is written for the 4d cell input [u; eps; h_i; m_i]"
        )
    if cfg.hardware.compile_mode != "none" and variant not in ("pdg", "none"):
        raise SpecError(
            f"arm {entry.name}: variant {variant} with hardware.compile_mode="
            f"{cfg.hardware.compile_mode} is untested (P2.8's compiled window changes the cell's "
            "call); run variants eager: add hardware.compile_mode=none (profile:rtx3060 compiles "
            "by default once P2.8 is merged)"
        )
    # an arm that names another protocol starts from that protocol's defaults, not the sweep's
    other = "name" in entry.protocol and entry.protocol["name"] != spec.protocol.get("name")
    protocol = protocol_params(
        dict(entry.protocol) if other else {**spec.protocol, **entry.protocol}
    )
    if diagnostics is not None and hasattr(protocol, "diagnostics"):
        protocol = protocol.model_copy(update={"diagnostics": diagnostics})
    timing = entry.timing if entry.timing is not None else spec.timing
    if isinstance(protocol, SpikeDiagnosticParams) and (family not in HSN_FAMILIES or not timing):
        raise SpecError(
            "spike_diagnostic requires family hsn and timing: true (exclusive execution)"
        )
    if protocol.name == "reads_state" and family in HSN_FAMILIES and cfg.model.routing == "random":
        raise SpecError(
            f"arm {entry.name}: routing=random with reads_state: its evaluation draws batch-shaped "
            "random numbers, so the batched edit probe would not match the per-document one"
        )
    steps = protocol.steps or cfg.train.steps
    if steps > cfg.train.steps:
        raise SpecError(f"arm {entry.name}: protocol steps {steps} > train.steps {cfg.train.steps}")
    constants = {**spec.constants, **entry.constants}
    diag_every = int(getattr(protocol, "diag_every", 0))
    dense = int(getattr(protocol, "diag_dense_every", 0))
    windows: list[list[int]] = []
    explicit = list(getattr(protocol, "diag_windows", ()))
    if explicit and not dense:
        raise SpecError(f"arm {label}: diag_windows needs diag_dense_every (P1.14's mixed cadence)")
    if dense:
        try:
            derived = rule_windows(rules, family, protocol.name, steps)
        except ValueError as exc:
            raise SpecError(f"arm {label}: {exc}") from exc
        windows = merge_windows([*explicit, *derived])
        if not windows:
            # no rule of this arm reads a diag: window (a GRU arm beside hsn-only rules, say): the
            # single cadence, recorded as such, so that its id is the plain arm's
            dense = 0
        protocol = protocol.model_copy(
            update={
                "diag_dense_every": dense,
                "diag_windows": tuple((lo, hi) for lo, hi in windows),
            }
        )
    # The diagnostics switch (execution-only: the identity above is the sampled arm's) leaves the
    # rules nothing to read at a diagnostic step, and check_rules says so
    sampled = bool(getattr(protocol, "diagnostics", True))
    cadence = Cadence.of(
        steps,
        cfg.train.eval_every,
        diag_every if sampled else 0,
        protocol_sources(protocol),
        protocol.name,
        dense_every=dense if sampled else 0,
        windows=windows if sampled else [],
    )
    try:
        check_rules(rules, cadence, constants, family)
    except ValueError as exc:
        raise SpecError(f"arm {label}: {exc}") from exc
    stops = resolved_early_stop(rules, family, protocol.name, constants)
    data = data_hash(cfg, repo, required=protocol.name != "dry_run")
    pdump = protocol.model_dump(mode="json")
    arm_id, group_id = arm_identity(
        cfg,
        family=family,
        variant=variant,
        variant_params=vparams,
        protocol=pdump,
        early_stop=stops,
        data=data,
    )
    run_id = f"{slug(entry.name)}-s{seed}-{arm_id[:12]}"
    cfg = load_config(_resolve_path(config_path, repo), [*overrides, f"run_id={run_id}"])
    return Arm(
        label=label,
        name=entry.name,
        position=position,
        family=family,
        variant=variant,
        variant_params=vparams,
        seed=seed,
        config_path=config_path,
        overrides=overrides,
        config=cfg,
        protocol=protocol,
        timing=timing,
        constants=constants,
        data_hash=data,
        arm_id=arm_id,
        group_id=group_id,
        memory_key=memory_key(cfg, variant, pdump),
        run_id=run_id,
        early_stop=stops,
    )


def config_identity(cfg: RunConfig) -> str:
    """The full configuration hash (provenance; changes with every key, unlike the arm id)."""
    return config_hash(cfg)
