"""Configuration schema (Appendix A), YAML loading, dotted overrides, hashing and the run manifest.

P0.2. Every key of Appendix A exists here with the same name and default. Configs are the single
source of truth: nothing in code hard-codes a dimension, and nothing *derived* (parameter counts,
measured memory, tokens/s) is stored in a config; those are measured and recorded in the run
manifest (:func:`write_run_manifest`). Thresholds are not config either: they live in
``configs/metrics_freeze.json``.

Defaults where Appendix A lists alternatives without naming one are the first alternative listed
(``edge_norm=softmax``, ``scorer=linear``, ``routing=dense``, ``predictor_target=fixed_embedding``,
``optimizer=adamw``, ``precision=bf16``, ``gate_mode=soft``, ``activation_checkpoint=none``,
``stream.policy=utility_lru``, ``serve.encryption=none``, ``serve.capture_policy=disabled``).
One default follows another key: ``train.optimizer`` left unset resolves to ``lazy_adamw`` when
``model.routing`` is a selection mode (P2.6: per-unit lazy Adam is the default of sparse runs) and
stays ``adamw`` for dense routing, so a dense configuration such as ``configs/ref_a1.yaml`` keeps
its resolved values and hash; an explicit ``train.optimizer`` is always kept.
Schedules, exploration and auxiliary loss weights default to neutral (off) so that nothing is
active unless a config asks for it (global rule 4: one auxiliary term at a time); ``lambda_p``
defaults to 1.0 because ``L_pred`` is part of the base objective (Plan §2.6), not an auxiliary term.

Unknown keys are rejected everywhere (``extra="forbid"``): a misspelt key raises instead of being
ignored. Models are frozen; a config never changes after it has been hashed.

Keys beyond Appendix A, added by later chunks with the same conventions: ``baseline.*`` (P0.5, the
sizes of the GRU and Transformer baselines), ``train.search_trials`` (P0.5, the hyperparameter
search budget every method gets), ``data.align_docs`` (P0.5, documents start at window
boundaries when streams are built), ``train.ema_tau`` / ``train.variance_floor_gamma`` (P1.6,
the EMA rate of the target encoder and the per-dimension standard-deviation floor on the batch
that ``model.predictor_target=ema_encoder`` uses; a fixed-embedding target ignores both) and
``model.cost_profile`` (P2.1, the cost profile the router's cost table is read from; ``null`` is
the uniform placeholder) and ``train.reinforce_baseline_decay`` (P2.2, the EMA rate of the REINFORCE
reward baseline; the P2.2 schedule keys ``gate_mode``, ``soft_until_step``, ``temperature_*``,
``epsilon_*`` and ``p_dense`` are Appendix A.3 keys that P2.2 validates and reads through
:class:`hsn.train.schedules.SelectionSchedule`). The P2.3 keys ``probe_fraction``, ``n_probe``,
``probe_horizon`` and ``ema_decay`` act only when ``train.lambda_u > 0`` (counterfactual probes,
the utility term and the scorer's EMA features; :mod:`hsn.train.probes`), so their defaults leave
every other configuration unchanged; such a configuration must be routed, probe at least some
windows, keep the horizon inside the window and not run soft gates throughout. P1.16's rollback
keys (``train.rollback_*``, :data:`ROLLBACK_KEYS`) are off by default and, at their defaults, left
out of the hash (:data:`HASH_OMIT_AT_DEFAULT`), so every configuration written before them keeps its
``config_hash``. ``eval.*`` (18 Nov 2026) holds opt-in evaluation reports
(``eval.by_distance``, :mod:`hsn.eval.distance`); the whole section is evaluation-only and never
enters the hash or an arm id, whatever it holds (:data:`HASH_EXCLUDED`).

Override values (``load_config(path, overrides=["model.k_select=4"])``) are parsed as YAML scalars
(``4``, ``0.5``, ``true``, ``null``, ``[0, 1]``, ``{a: 1}``) unless the target field is a string, a
string ``Literal`` or a path, in which case the text is taken verbatim; pydantic then validates and
coerces the value exactly as it does for the YAML file.
"""

import hashlib
import json
import platform
import re
import shutil
import subprocess
import types
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from pathlib import Path
from typing import Annotated, Any, Literal, Self, Union, get_args, get_origin

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

__all__ = [
    "AUX_TERMS",
    "BASELINE_COMPILE_MODEL_NAMES",
    "HARDWARE_PROFILE_DIR",
    "HASH_EXCLUDED",
    "HASH_OMIT_AT_DEFAULT",
    "HSN_MODEL_NAMES",
    "RETIRED_KEYS",
    "MEASURED_KEYS",
    "PROFILES",
    "REPO_ROOT",
    "ROLLBACK_KEYS",
    "BaselineConfig",
    "ByDistanceConfig",
    "DataConfig",
    "DistanceSetConfig",
    "EvalConfig",
    "FastConfig",
    "GRUBaselineConfig",
    "GatedDeltaNetBaselineConfig",
    "GrowthConfig",
    "HardwareConfig",
    "ModelConfig",
    "RecipeConfig",
    "ReplayConfig",
    "RunConfig",
    "RunManifest",
    "SanConfig",
    "ScorerFeaturesConfig",
    "ServeConfig",
    "ServeLimitsConfig",
    "StreamConfig",
    "TrainConfig",
    "TransformerBaselineConfig",
    "canonical_json",
    "config_hash",
    "dump_resolved",
    "load_config",
    "load_hardware_profile",
    "profile_path",
    "write_run_manifest",
    "wsd_decay_steps",
]

# --------------------------------------------------------------------------------------------------
# Enumerations: Literal strings so YAML stays readable (chunk P0.2 pitfalls).
# --------------------------------------------------------------------------------------------------

EdgeNorm = Literal["softmax", "sigmoid"]
Scorer = Literal["linear", "mlp"]
Routing = Literal["dense", "topk", "greedy_budget", "random", "fixed"]
PredictorTarget = Literal["fixed_embedding", "ema_encoder"]
Tokenizer = Literal["bytes"]
Split = Literal["train", "dev", "test"]
Variant = Literal["in_range", "out_of_range"]  # P0.4 dependency-length variants
Optimizer = Literal["adamw", "lazy_adamw"]
Precision = Literal["bf16", "fp16", "fp32", "fp64"]
GradNormPrecision = Literal["native", "float64"]
#: A6: the state's feedback reads a backward pass can leave out (``train.feedback_detach``).
FeedbackPath = Literal["summary", "eps", "state", "router"]
FEEDBACK_PATHS: tuple[str, ...] = ("summary", "eps", "state", "router")
GateMode = Literal["soft", "ste", "reinforce"]
ActivationCheckpoint = Literal["none", "per_round", "per_window"]
StreamPolicy = Literal["lru", "utility_lru", "pinned"]
Encryption = Literal["none", "aes_gcm"]
CapturePolicy = Literal["disabled", "local_only", "shared_candidates"]
Profile = Literal["rtx3060", "a100", "dgx_spark", "m_series", "cpu", "gpu8gb"]
Device = Literal["cuda", "mps", "cpu"]
AutocastDtype = Literal["bf16", "fp16", "fp32"]
MasterDtype = Literal["fp32", "fp64"]
CompileMode = Literal["none", "default", "reduce-overhead", "max-autotune"]
#: The values of ``hardware.compile_mode`` that replay the HSN's compiled window as CUDA graphs on
#: CUDA (``default`` compiles without them).
CUDA_GRAPH_COMPILE_MODES: tuple[str, ...] = ("reduce-overhead", "max-autotune")
#: Opt-in: the ``torch.compile`` mode of a baseline's training and evaluation windows
#: (``hardware.baseline_compile``, :mod:`hsn.train.baseline_compile`). ``none`` runs the baseline
#: eager, as before the key; the other values are passed to ``torch.compile`` as its mode
#: (``reduce-overhead`` and ``max-autotune`` replay the compiled graphs as CUDA graphs on CUDA).
BaselineCompileMode = Literal[
    "none", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"
]
#: The model names whose windows ``hardware.baseline_compile`` compiles; ``hsn_t`` is one more
#: with ``model.memory = false`` (HSN-T without its memory: stateless, on the generic trainer).
BASELINE_COMPILE_MODEL_NAMES: tuple[str, ...] = ("gru", "transformer", "selective_ssm", "reader")
#: P2.10: how a routed training window runs. ``autograd`` is the window of P1.7 / P2.8 (one
#: autograd graph over the positions); ``split`` is the forward sweep without autograd plus one
#: batched replay (:mod:`hsn.train.split`; needs the full A6 feedback cut); ``fused`` is ``split``
#: with the sweep's cell round as one fused CUDA op (:mod:`hsn.kernels.window`): experimental,
#: correct but slower than ``split`` as measured on 11 Nov 2026 (docs/p2_10_split_window.md).
WindowMode = Literal["autograd", "split", "fused"]
#: Opt-in (``hardware.round_products``, ``docs/word_event_speed.md``): how the compiled autograd
#: window's sparse round takes its matrix products. ``separate``: one product per map and every
#: unit on every selected pair, as since P2.8. ``merged``: the same dot products in fewer and
#: smaller products (equal to rounding).
RoundProducts = Literal["separate", "merged"]
#: Opt-in (``hardware.message_gradients``, ``docs/perbyte_speed.md``): the dtype in which the
#: sparse round's messages accumulate the two gradients of their gathers (the edge weights' and
#: ``V h``'s). ``autocast``: in the autocast dtype, as before. ``state``: in the state's dtype
#: (fp32 under bf16 autocast). The forward values are the same bit for bit.
MessageGradients = Literal["autocast", "state"]
#: Opt-in (``hardware.event_kernel``, ``docs/wev_fused_event.md``): how a training window of the
#: event loop (``model.write_events``) runs its event slots. ``compiled``: the compiled autograd
#: window's blocks, as before. ``fused``: the slots that hold an event as one forward sweep of
#: CUDA kernels without autograd, one autograd node and a backward pass written by hand
#: (:mod:`hsn.train.event_fused`). The same equations; equal to rounding, not bit for bit.
EventKernel = Literal["compiled", "fused"]
#: Opt-in (``hardware.reader_compile``, ``docs/wcells_speed.md``): how a training window of an
#: HSN-T with its memory runs the carried reader (``model.reader_carry``). ``none``: eager, as
#: before. ``default``: the reader's read of a training window as one ``torch.compile`` graph
#: (inductor's default mode, no CUDA graphs; its backward is compiled with it). The same
#: equations; fused kernels round differently, so equal to rounding, not bit for bit.
ReaderCompile = Literal["none", "default"]
PowerMeter = Literal["nvml", "powermetrics", "wall", "none"]
ModelName = Literal[
    "hsn", "hsn_t", "reader", "gru", "transformer", "selective_ssm", "gated_deltanet", "moe"
]
#: ``baseline.transformer.position``: the learned position table (default) or rotary positions.
TransformerPosition = Literal["learned", "rotary"]
#: The model names built on the HSN's cells: the HSN, and HSN-T, the family of its own that puts
#: a Transformer reader in front of the HSN's memory core (``model.reader``, ``docs/hsn_t.md``).
#: Everything "HSN-only" in this schema applies to both; ``model.reader`` separates them.
HSN_MODEL_NAMES: tuple[str, ...] = ("hsn", "hsn_t")

#: Auxiliary loss terms that ``train.aux_enabled`` may name (Appendix A.3: cost / balance / graph).
#: P2.4 registers its term names here.
AUX_TERMS: tuple[str, ...] = ("cost", "balance", "graph")


#: P1.16: the rollback's keys (``train.*``), ``rollback_every`` first (None: off).
ROLLBACK_KEYS: tuple[str, ...] = (
    "rollback_every",
    "rollback_skip",
    "rollback_lr_mult",
    "rollback_lr_steps",
    "rollback_max",
)


def wsd_decay_steps(decay_fraction: float, steps: int) -> int:
    """P1.13: the length of the warmup-stable-decay schedule's final decay in optimiser steps,
    ``round(decay_fraction * steps)`` (``train.decay_fraction``, ``train.steps``)."""
    return round(decay_fraction * steps)


#: Hardware profile names (Appendix A.5 / E.1). ``gpu8gb`` gets its file in P4.3.
PROFILES: tuple[str, ...] = tuple(get_args(Profile))

#: Keys that every ``measured`` dict handed to :func:`write_run_manifest` must contain (§0.5
#: "measured, not assumed").
MEASURED_KEYS: tuple[str, ...] = (
    "param_count",
    "peak_bytes",
    "reserved_bytes",
    "tokens_per_s",
    "launches_per_step",
)

# python/hsn/config.py -> parents[2] is the repository root. This holds for the editable install
# that ``uv sync`` performs (uv.lock: hsn = { editable = "." }); a wheel install has no configs/.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
HARDWARE_PROFILE_DIR: Path = REPO_ROOT / "configs" / "hardware"

_PREFETCH_TOP_RE = re.compile(r"^\d+K$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_NVCC_RELEASE_RE = re.compile(r"release\s+([0-9][0-9.]*)")


class _StrictModel(BaseModel):
    """Base for every config model: unknown keys raise, instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


# --------------------------------------------------------------------------------------------------
# Appendix A.1  model.*
# --------------------------------------------------------------------------------------------------


class ScorerFeaturesConfig(_StrictModel):
    """``model.scorer_features``: router-scorer feature ablations."""

    exclude: list[str] = []  # feature names to zero (ablation; e.g. ["eps"])


class ModelConfig(_StrictModel):
    """Appendix A.1 ``model.*``; defaults are the Appendix C reference configuration."""

    vocab_size: int = Field(default=256, ge=1)  # byte vocabulary V
    d: int = Field(default=64, ge=1)  # width
    n_cells: int = Field(default=32, ge=1)  # N
    n_units: int = Field(default=8, ge=1)  # M
    k_select: int = Field(default=4, ge=1)  # K (cells per round); must be <= n_cells
    k_min: int = Field(default=1, ge=1)  # minimum selected cells
    r_max: int = Field(default=1, ge=1, le=3)  # internal rounds cap (1-3)
    in_degree: int = Field(default=4, ge=0)  # D_g; 0 disables propagation (ablation)
    random_edges: int = Field(default=0, ge=0)  # extra random candidate edges
    edge_norm: EdgeNorm = "softmax"  # normalisation of incoming edge weights
    hidden: int = Field(default=512, ge=1)  # H for every two-layer MLP
    n_context: int = Field(default=16, ge=1)  # context symbols
    context_dim: int = Field(default=64, ge=1)  # context embedding width (= d)
    activation: str = "gelu"  # MLP activation (paper unspecified)
    init: str = "trunc_normal_0.02"  # weight init of embeddings, scorer, halting, decoder
    # --- P1.5a (amendment A1, docs/amendments/A1_init_norm.md): the token-to-state path ---
    # init of E, P, S, the unit MLPs, V, W_out and the gate weight: "fan_in" = truncated normal
    # with std 1/sqrt(fan_in) per layer (default), or "trunc_normal_<std>" (the pre-A1 behaviour
    # with trunc_normal_0.02)
    state_init: str = "fan_in"
    # RMSNorm over the 4d cell input v before the unit MLPs and the gate ("none" = the P1.5 cell)
    cell_norm: Literal["rms", "none"] = "rms"
    # the gate's bias at init: sigmoid(-3.0) = 0.047, so cells retain 95 % per position at the start
    gate_bias_init: float = -3.0
    # --- end P1.5a ---
    # --- P1.13: RMSNorm (learned gain of width d) on W_out(.) before the candidate's tanh, c =
    # tanh(cand_norm(W_out . mixed)); "none" = the P1.5 candidate. HSN only (baselines refuse rms).
    cand_norm: Literal["none", "rms"] = "none"
    scorer: Scorer = "linear"  # router scorer
    scorer_hidden: int = Field(default=128, ge=1)  # hidden width when scorer = mlp
    scorer_features: ScorerFeaturesConfig = ScorerFeaturesConfig()
    routing: Routing = "dense"  # selection mode
    # Amendment A5: independently ablatable, routed HSN only; fixed codes have width d.
    key_address: bool = False
    selected_readout: bool = False
    # A5 extension (docs/amendments/A5_key_address.md, "The address columns' start"; opt-in): the
    # scorer's two address columns (a_cur, a_prev) start at this value for every unit instead of
    # the small random init of the other columns, so that from the first step a route follows the
    # codes of the current and the previous byte. They stay ordinary trainable weights. None
    # (default): the random init. Needs key_address and the linear scorer.
    address_init: float | None = Field(default=None, allow_inf_nan=False)
    # Training-only joint dropout of q/u at the decoder; selected cells remain readable.
    # A5 extension: docs/amendments/A5_stability_readout.md. Zero uses the original decoder.
    decoder_shortcut_dropout: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    fixed_route: list[int] = []  # cells for routing = fixed
    budget: float = Field(default=1.0, ge=0.0)  # B_t as a fraction of the dense step cost
    lambda_cost: float = Field(default=0.0, ge=0.0)  # lambda_cost in score = U - lambda * c
    deadline_ms: float | None = None  # wall-clock deadline (serving)
    # --- P2.1: routing cost profile (python/hsn/kernels/costs.py, python/hsn/model/router.py) ---
    # The cost profile (a P0.6 report with a `cost_profile` block, written by
    # hsn.kernels.costs.profile_dense_costs) the router's cost table is read from; a relative
    # path resolves against the repository root. null = the uniform placeholder table (not a
    # measurement; fine for dense runs and tests). Never a parameter count.
    cost_profile: Path | None = None
    # --- end P2.1 ---
    static_k: bool = True  # pad selection to fixed K (needed for graphs / compile)
    age_max: int = Field(default=64, ge=1)  # refresh-probe threshold
    halt_threshold: float = Field(default=0.5, ge=0.0, le=1.0)  # inference halting threshold
    predictor_target: PredictorTarget = "fixed_embedding"  # P1.6
    disabled_cells: list[int] = []  # test hook
    # P2.13's "remove shared path" ablation: remove u from v. The cell input is [eps; h_i; m_i]
    # (width 3d, :attr:`cell_input_width`) for the cell-input norm, the unit MLPs and the gate;
    # the scorer's features and the decoder still read u.
    ablate_shared_u: bool = False  # ablation: remove u from v
    # --- Amendment A8 (docs/amendments/A8_fast_cells.md; opt-in, default off) ---
    # fast_cells = F > 0: cells 0..F-1 are selected at every position (the "fast" group, written
    # on every token), and the router chooses the remaining k_select - F slots among the other
    # cells (the "slow" group) exactly as before. The cell equation, the units, the graph and the
    # gate are unchanged; only the selection rule differs. Needs model.routing=topk and
    # F < k_select. 0 (default): every slot is the router's.
    fast_cells: int = Field(default=0, ge=0)
    # fast_readout (needs fast_cells > 0 and selected_readout): the fast group gets its own read,
    # f = mean of the fast cells. S reads [z; q; ctx; f_{t-1}], the decoder reads [q; u; r; f],
    # and the selected-cell readout r covers the routed (slow) slots only.
    fast_readout: bool = False
    # fast_units (needs fast_cells > 0): which unit a fast cell runs. "routed": the unit the
    # scorer ranks highest for it, as for every cell. "fixed": fast cell i always runs unit
    # i mod n_units, so the fast cells differ by construction (with "routed" they receive the
    # same input, settle on one unit and hold one vector: rank 1.1 to 1.25 of 4, 12 Nov 2026).
    fast_units: Literal["routed", "fixed"] = "routed"
    # --- end A8 ---
    # cell_units (13 Nov 2026; opt-in control for A8, not an amendment proposal): which unit a
    # cell runs. "routed" (default): the unit the scorer ranks highest for the cell. "fixed":
    # every cell i runs unit i mod n_units, in every gate mode; the router still chooses the
    # cells, by each cell's score at its own unit. The control separates the two things the
    # fixed-unit fast cells change at once: cells written at every position, and units that are
    # all in use. Needs model.routing=topk; the split and fused windows refuse it.
    cell_units: Literal["routed", "fixed"] = "routed"
    # --- Amendment A9 (docs/amendments/A9_ngram_address.md; opt-in, needs key_address) ---
    # address_ngram = n > 1 adds, for every m in 2..n, two scorer features per cell: the
    # similarity of the cell's address to a fixed code of the last m bytes (a_cur<m>) and of
    # the m bytes before the current one (a_prev<m>), so that a key of m bytes has one address at
    # its fact's value and at its query. The codes are fixed products of per-position byte
    # codes; nothing about a key is learned. 1 (default): A5's two features only.
    address_ngram: int = Field(default=1, ge=1, le=3)
    # address_history (opt-in, 14 Nov 2026; needs address_ngram > 1): what is carried from one
    # window to the next of the same document for the n-gram addresses. "byte" (default, every
    # run so far): the window's last byte only, so at the first column of a window that
    # continues a document the bytes further back read as BOS, and a value written there under
    # a key of two bytes that ended the window before gets another address than its key has
    # anywhere else. "ngram": the last address_ngram bytes are carried and the features are the
    # same as inside a window. BOS stands only where the document has no such byte. Runs with
    # "ngram" are repaired runs and are reported apart from the runs before them. Adopted on
    # 14 Nov 2026: HSN-T requires "ngram"; for the HSN the default stays "byte" so that every
    # earlier run reproduces, and new HSN runs with address_ngram > 1 set "ngram".
    address_history: Literal["byte", "ngram"] = "byte"
    # --- end A9 ---
    # --- Amendment A12 (docs/amendments/A12_address_gate.md; opt-in, needs key_address) ---
    # address_gate: the weight a unit puts on each address feature becomes a function of the
    # position's content. The scorer adds (G u_t)[j, a] * address_a[i] to the logit of cell i and
    # unit j, with one new matrix G (d -> n_units * address features, zero at the start, so the
    # model starts as the model without the key). A unit can then follow the current byte's
    # address at a queried key and not at a value, which a linear scorer cannot express. The
    # addresses are A5's fixed codes; nothing about a key is learned.
    address_gate: bool = False
    # --- end A12 ---
    # --- Amendment A13 (docs/amendments/A13_gate_input.md; opt-in, needs address_gate) ---
    # address_gate_input: what A12's gate reads. "u" (default): the position's content u_t,
    # A12 as it is. "summary": the carried summary q_{t-1} as S reads it, which does not hold
    # the current byte. "u_no_fast" (needs fast_readout): S's output with the fast cells' read
    # left out of its input. G keeps its shape (d -> n_units * address features) and its zero
    # start; only its input changes. Under train.feedback_detach with "router" the input is a
    # constant in the backward, like the scorer's u.
    # "reader_prev" (HSN-T: needs model.reader and reader_width = d): the reader's output for the
    # position before, c_{t-1} (zero at a document's first position and at a window's first
    # column). It holds the bytes up to t - 1 and not the current byte, which without fast cells
    # the carried summary does not.
    address_gate_input: Literal["u", "summary", "u_no_fast", "reader_prev"] = "u"
    # --- end A13 ---
    # --- Amendment A11 (docs/amendments/A11_position_bound.md; opt-in) ---
    # The position the scorer's ``pos`` feature reads. "document" (default): the position in the
    # document, pos / unroll, which grows past 1 in a document longer than the training window.
    # "clamp": min(pos, unroll - 1) / unroll. "wrap": (pos mod unroll) / unroll. All three are
    # equal while pos < unroll, so a model trained on documents that fit the window is the same
    # model with any of them.
    scorer_position: Literal["document", "clamp", "wrap"] = "document"
    # --- end A11 ---
    # --- Amendment A10 (docs/amendments/A10_write_decision.md; opt-in, default off) ---
    # write_gate: the scorer gets a second linear output of the same features, one write logit
    # per (cell, unit). A selected routed cell is executed and read as before, but it is written
    # only where the write logit of its chosen unit is positive: the cell's gate b is multiplied
    # by w in {0, 1} (straight-through sigmoid(logit / tau) in training; the soft warm-up uses
    # the sigmoid itself). The fast cells of A8 are always written. Selection, units, graph, the
    # convex tanh gate and q are unchanged. Needs model.routing=topk and the linear scorer.
    write_gate: bool = False
    # The write output starts with zero weights and this bias: positive, so that every selected
    # cell is written at the start, as without the key.
    write_init: float = Field(default=2.0, allow_inf_nan=False)
    # --- end A10 ---
    # --- HSN-T (docs/hsn_t.md): the reader of the model family hsn_t; default off ---
    # reader = "transformer": a small causal Transformer reads the bytes of the current window,
    # all positions at once, and its output c_t (width reader_width) enters where the HSN's fast
    # cells are read: S reads [z; q; ctx; c_t] and the decoder reads [q; u; r; c_t]. c_t depends
    # on the bytes up to t of the same document inside the window and on nothing else (no
    # earlier window, no cell state). The cells and their carried state, the fixed addresses,
    # the router, the units, the gate, the graph and q are the HSN's, unchanged. This is
    # sequence attention, which the HSN does not have: only model_name=hsn_t may set the key
    # (RunConfig), and an HSN refuses it. Needs selected_readout. "none": no reader. The fast
    # cells may be kept beside it (fast_cells > 0).
    reader: Literal["none", "transformer"] = "none"
    reader_width: int = Field(default=64, ge=8)
    reader_layers: int = Field(default=2, ge=1)
    reader_heads: int = Field(default=4, ge=1)
    # reader_span = n: a position reads itself and the n - 1 bytes before it only (the
    # short-sighted reader, which must leave everything further back to the memory).
    # null (default): every byte of the document up to the position, inside the window.
    reader_span: int | None = Field(default=None, ge=1)
    # --- the reader's positions (docs/hsn_t.md, "The reader's positions"; opt-in, 15 Nov 2026) ---
    # reader_position: how the reader learns where a byte is. "rotary" (default): the rotation
    # of the attention's queries and keys, which reads distances only and has no parameter.
    # "learned": a table of reader_positions rows added to the byte embedding by window
    # position, as the Transformer baseline's, and no rotation; the reader then reads the
    # position in the window, so its output is no longer a function of distances alone. A
    # diagnostic: it tells the rotation's share of the text gap to the baseline.
    reader_position: Literal["rotary", "learned"] = "rotary"
    # The rows of the learned table: the longest window the reader then reads (train.unroll
    # must not exceed it). Not read with rotary positions.
    reader_positions: int = Field(default=256, ge=1)
    # reader_rotary_pairs = n: only the first n pairs of each head's query and key (the n
    # highest frequencies, unchanged) are rotated; the other pairs are compared as they are, at
    # every distance. A list gives n for each block, first to last (the baseline adds its
    # positions once, before the first block; the reader rotates in every block). 0 rotates
    # nothing: that block's attention compares queries and keys as they are. null (default):
    # all width / heads / 2 pairs in every block. Distances only, as before.
    reader_rotary_pairs: int | list[int] | None = None
    # reader_rotary_dtype: the arithmetic of the rotation. "working" (default): the dtype of
    # the queries and keys, which is bf16 under bf16 autocast. "parameters": the dtype of the
    # parameters (float32 master weights), the rotated queries and keys cast back for the
    # attention. Without autocast the two are the same computation.
    reader_rotary_dtype: Literal["working", "parameters"] = "working"
    # reader_rotary_base = b: the base of the rotation's frequency ladder; pair i of a head
    # (half = width / heads / 2 pairs) turns by t * b^(-i / half) at distance t. 10000
    # (default) is the reader as it was. A larger base gives the slower pairs longer
    # wavelengths (pair 0 keeps one radian a position). Must be finite and above 1. Read only
    # by the rotary positions: refused with reader_position=learned, as the other rotation keys.
    reader_rotary_base: float = 10_000.0
    # --- end the reader's positions ---
    # --- the reader's carried context (docs/hsn_t_no_memory.md, "Reading past the window";
    # opt-in, 15 Nov 2026; untested candidates) ---
    # reader_carry = C: every reader block keeps the keys and values of the last C positions of
    # the windows before, detached (no gradient across windows), as model state the trainer
    # carries; position t reads the keys at distances 0..C of its document, cached or of the
    # window: a sliding span, so no distance exceeds C at any window or document length. Needs
    # rotary positions and no reader_span. HSN-T without its memory and model_name = reader
    # carry the cache as their state. HSN-T with its memory takes it too (17 Nov 2026,
    # docs/amendments/reader_carry_memory.md; opt-in): the cache is not part of the cells' state
    # and rides with the address carry (hsn.model.hsn.WindowCarry), so it needs
    # model.key_address, and it refuses reader_top_words, address_gate_input=reader_prev and
    # train.lambda_u > 0. 0 (default): no cache, every window read alone.
    reader_carry: int = Field(default=0, ge=0)
    # reader_top_words = N: the top block also reads the keys and values at the last N word
    # ends of its document before the window (a byte that is not a letter or digit directly
    # after one; ASCII letters, digits and bytes >= 128 count as letters), carried and
    # detached as the cache is; an entry inside the local span (distance <= reader_carry) is
    # not read twice. Needs reader_carry > 0 and the top block unrotated (the last entry of
    # reader_rotary_pairs 0, or 0 for all blocks). 0 (default): no word entries.
    reader_top_words: int = Field(default=0, ge=0)
    # --- end the reader's carried context ---
    # reader_mask (docs/reader_causal_flash.md; opt-in, 17 Nov 2026): how the reader's attention
    # is masked. "document" (default): the block-diagonal causal mask over the documents of a
    # row, passed to SDPA as an additive bias (the memory-efficient kernel on CUDA), the reader
    # as it was. "causal": SDPA with is_causal=True and no mask (the flash kernel on CUDA). The
    # same mask, so the same reader, wherever no window has a reset after column 0: allowed only
    # with reader_span null, reader_carry 0 and data.align_docs true (RunConfig), and the reader
    # asserts on the device, without a host read, that no window has such a reset.
    reader_mask: Literal["document", "causal"] = "document"
    # reader_qk_norm (docs/amendments/reader_qk_norm.md; opt-in, 21 Nov 2026): in an enabled
    # block the attention's queries and keys are normalised per head after the projection and
    # before the rotation: RMSNorm over a head's reader_width / reader_heads channels, with a
    # learned weight of that width shared by the heads (one for the queries, one for the keys,
    # initialised to 1) and the eps of the reader's LayerNorms. A logit is then at most
    # max|g_q| * max|g_k| * sqrt(width / heads), whatever the qkv and norm_attn weights. The
    # values are not normalised and the softmax scale stays 1 / sqrt(width / heads). true: every
    # block; a list: one entry for each block, first to last (as reader_rotary_pairs). false
    # (default): the reader as it was, the same parameters and outputs.
    reader_qk_norm: bool | list[bool] = False
    # reader_short_conv = k (docs/amendments/reader_short_conv.md; opt-in, 12 Dec 2026): in every
    # reader block the qkv map's output (the queries, keys and values, before reader_qk_norm and
    # the rotation) is mixed along the bytes by a depthwise causal convolution of width k, Gated
    # DeltaNet's short convolution without the SiLU of its feature map: u_t = y_t +
    # sum_{j<k} W_j * y_{t-j}, a filter of k taps per channel that starts at zero (the block
    # starts as without it), each tap reading only a byte of t's document. With reader_carry the
    # last k - 1 inputs of every block ride in the reader's cache (k - 1 <= reader_carry), so
    # windows read as one pass; without it a window's first positions read zeros before it.
    # 0 (default): no convolution, the reader as it was. 1 is refused (it mixes no bytes).
    reader_short_conv: int = Field(default=0, ge=0)
    # memory (docs/hsn_t_no_memory.md; opt-in, HSN-T only): false builds HSN-T without its
    # memory, a stateless model that is parallel over the window: the byte and context
    # embeddings, E, the reader, S and D, with no cells, router, units, graph, predictor or
    # summary. S and D keep HSN-T's input widths and read zeros where q and r would stand, so a
    # trained HSN-T's weights of those parts load unchanged. The keys above that describe the
    # memory are then not read; the generic trainer trains it on the next-byte loss alone.
    # true (default): the model with its memory, unchanged.
    memory: bool = True
    # cell_attention_heads (docs/amendments/cell_attention_read.md; opt-in candidate, HSN-T
    # only): H > 0 adds an attention read of the cells beside the router's read. At every
    # position the reader's output c_t queries all n_cells cells with H heads of width d / H
    # (keys from each cell's state and its fixed address code, values from its state, softmax
    # over every cell, no top-k), and the result m_t (width d) is one more input of the
    # decoder: D([q; u; r; c; m]). The cells, the router and its selection, the units, the
    # gates, the graph, q, the write path and the losses are unchanged. Needs model.reader
    # (the queries), model.memory, model.key_address (the address codes) and d a multiple of
    # H; built into the autograd window only. 0 (default): no read, the model as it was.
    cell_attention_heads: int = Field(default=0, ge=0)
    # write_events (docs/amendments/write_events.md; opt-in candidate, HSN-T only): when the
    # memory runs. byte (default): once per byte, the model as it was. word: only at events,
    # and the position loop runs over those instead of over every byte. An event is a word
    # end (a byte that is not an ASCII letter or digit directly after one that is; bytes >=
    # 128 count as letters, every control and marker symbol as a separator) or a position
    # where a document starts (reset). The cells, the router, the units, the gates, eps, the
    # graph, q's update and the write equations are unchanged and run at events only; age
    # counts events, pos keeps counting bytes. The decoder still reads every byte: q_t and
    # r_t of the latest event at or before t, m_t (cell_attention_heads) with t's own query
    # over the cells as that event left them, and u_t = S([z_t; q before t; ctx_t; c_t]).
    # L_pred is taken at the events. all: every byte is an event, through the same event
    # path; a test value (it must reproduce byte), not for runs.
    write_events: Literal["byte", "word", "all"] = "byte"
    # word_address (docs/amendments/write_events.md, "The word address"; opt-in candidate, needs
    # write_events=word): what A5's two address features read at an event. none (default): the
    # byte at the event and the byte before it, the event loop as it was. exact | bag: the
    # whole word. The key of an event is the word it closes (the word of letters that ended
    # just before it; at a document start or under a context that is not text, the byte at the
    # event); a_cur reads the code of the event's key and a_prev the code of the key of the
    # event before (BOS at a document start), so a fact "k v" is written at v's event under
    # k's code in a_prev and read at k's later event under k's code in a_cur. The event rule
    # becomes the word rule: under a text context (word_contexts) a word byte is an ASCII
    # letter or digit or an apostrophe directly between two letters, and every other byte is
    # a word of one byte; under every other context each byte is its own word and an event,
    # so there the model is the loop over bytes with A5's address. The address folds A-Z to
    # a-z (text contexts only); the content path still reads the capital. exact: the product
    # of one fixed ±1 table per byte position, d^(-1/2) s_1[f_1] * ... * s_j[f_j] (positions
    # past 16 reuse the 16th table). bag: the unit sum of fixed ±1 codes of the word's 2- and
    # 3-grams with a start and an end mark. A word of one byte keeps A5's byte code under
    # both. The tables are buffers drawn from the run seed after everything A5 and A9 draw;
    # nothing in the address is trained. A9's features (address_ngram > 1) still read bytes.
    word_address: Literal["none", "exact", "bag"] = "none"
    # word_contexts: the context ids whose bytes are text for word_address (TinyStories is
    # 6). Read only with word_address; every other context keeps one word per byte.
    word_contexts: list[int] = [6]
    # --- keyed word cells (docs/amendments/word_cells.md; opt-in, 22 Nov 2026; stage 1: the
    # by-rule table, the control arm, not an HSN memory to adopt; stage 2: the HSN's write) ---
    # word_cells: off (default) | hash. hash adds word_cells_n keyed cells of width d beside the
    # routed cells, written and read by a fixed rule (nothing in the store is trained). A word
    # (word_address's rule, bytes as written) of word_cells_min_len bytes or more has the keys
    # (l, its first l bytes), l = 1 .. word_cells_levels; a key's candidate cells are
    # word_cells_ways fixed hashes of it. The write is deferred to the end of the window, once
    # per key with its last word end there: into the candidate that holds the key, else the one
    # written longest ago; the cell takes the key, the event's byte position and the value. At
    # every byte inside a word the candidate that holds the key of the prefix so far is read as
    # the window before left it: p_t = [U_min(j,16) h ; 1[age >= 256] ; log(1 + age / 256)]
    # (zeros without a match) is one more decoder input, D([q; u; r; c; p]); U_j is a learned
    # d x d map per offset, zero at the start. A document start clears a row's cells; they ride
    # with the window carry (hsn.model.hsn.WindowCarry). Needs model_name hsn_t with its memory,
    # write_events=word, word_address exact | bag, reader_carry > 0, no cell_attention_heads.
    # address (stage 2, candidate 2): the same cells without hash and tag. Every cell has a
    # fixed address; a write takes the one cell, and a byte inside a word reads the two cells,
    # that the router's scorer plus word_cells_kappa * sqrt(d) * <the exact word code of the
    # prefix, the cell's address> ranks first. Needs word_address=exact and a learned value.
    word_cells: Literal["off", "hash", "address"] = "off"
    # word_cells_value: what a write stores. bytes: the fixed code of the word's bytes after the
    # key's, a table by rule (stage 1, the control). word | cell (stage 2): the HSN's cell
    # update at the key's last event e of the window, v = [u_e + V_s s(w) ; eps_e ; h ; m] (cell:
    # without V_s s(w)) through the cell's norm, the shared units, W_out, the tanh candidate and
    # the convex gate with the bias beta_K (start 3) added; m from in_degree fixed in-edges from
    # the routed cells; the scorer chooses the candidate cell and the unit. Needs the linear
    # scorer and routing=topk.
    word_cells_value: Literal["bytes", "word", "cell"] = "bytes"
    # word_cells_gate_bias: where beta_K starts (read only with word | cell). The keyed gate is
    # sigmoid(B v + beta + beta_K) with the cell's own bias beta (model.gate_bias_init), so at
    # the design's 3 and a recipe's beta of -3 a keyed write starts half open; 6 starts it at
    # sigmoid(3), "a keyed write takes the cell".
    word_cells_gate_bias: float = 3.0
    word_cells_n: int = Field(default=1024, ge=2)  # N_s: the keyed cells of a row
    word_cells_ways: int = Field(default=2, ge=1, le=4)  # A: candidate cells per key
    word_cells_levels: int = Field(default=3, ge=1, le=3)  # L: prefix lengths 1 .. L are keys
    word_cells_min_len: int = Field(default=1, ge=1)  # words shorter than this are not written
    # word_cells_kappa: the weight of the fixed address prior of word_cells=address (read only
    # with it): the selection starts addressed, and the scorer's learned terms can move it.
    word_cells_kappa: float = Field(default=4.0, ge=0.0)
    # --- end keyed word cells ---
    # --- end HSN-T ---
    # --- Never-trained bytes (docs/key_content.md; opt-in, 15 Nov 2026; HSN and HSN-T) ---
    # zero_unseen_bytes: a byte that no training window has held as an input has never received
    # a gradient in its rows of the two byte-content tables (the byte embedding that feeds E
    # and, in HSN-T, the reader's embedding): the rows are still their random start values,
    # shrunk by the weight decay. With true, E and the reader read a zero row at such a byte,
    # in training, at evaluation and at inference. The model keeps the bytes it has seen (a
    # bool buffer of length vocab_size, in the state dict only with the key on) and the window
    # trainer marks every training window's input bytes before the window runs. The fixed
    # byte codes and the address features (A5, A9) are not read from these tables and are
    # unchanged, as are the cells, the router and every equation. It changes what the model
    # reads at a byte it was never trained on, which the user may decide as an amendment.
    # false (default): both tables are read as they are, bit for bit.
    zero_unseen_bytes: bool = False
    # unseen_bytes_as (opt-in, 15 Nov 2026, docs/key_content.md): what E and the reader read at
    # a never-trained byte, the same bytes as zero_unseen_bytes (the bytes no training window
    # has held as an input, marked the same way), in every mode. "own" (default): the byte's own
    # rows, bit for bit. "zero": a zero row; zero_unseen_bytes=true is its older spelling, and
    # the two are refused together. "unknown": the learned "unknown" row of each table, the row
    # that train.content_dropout_target=unknown trains at the dropped positions (needs it: the
    # row is trained nowhere else).
    unseen_bytes_as: Literal["own", "zero", "unknown"] = "own"
    # --- end never-trained bytes ---
    state_schema_version: int = Field(default=1, ge=1)  # bumped on any state layout change

    @field_validator("word_cells", mode="before")
    @classmethod
    def _word_cells_off(cls, value: Any) -> Any:
        """A YAML file reads a bare ``off`` as the boolean false: take it as ``"off"``."""
        return "off" if value is False else value

    @property
    def unseen_bytes_mode(self) -> Literal["own", "zero", "unknown"]:
        """What a never-trained byte reads (``docs/key_content.md``): ``model.unseen_bytes_as``,
        or ``"zero"`` with its older spelling ``model.zero_unseen_bytes = true``. Derived, not a
        configuration key (it is not dumped or hashed)."""
        return "zero" if self.zero_unseen_bytes else self.unseen_bytes_as

    @property
    def cell_input_width(self) -> int:
        """Width of the cell input ``v`` that the cell-input norm, the unit MLPs and the gate
        read: ``4d`` for ``[u; eps; h_i; m_i]``, ``3d`` for ``[eps; h_i; m_i]`` with
        ``ablate_shared_u``. Derived, not a configuration key (it is not dumped or hashed)."""
        return (3 if self.ablate_shared_u else 4) * self.d

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.decoder_shortcut_dropout and not self.selected_readout:
            raise ValueError("model.decoder_shortcut_dropout requires model.selected_readout")
        if self.address_init is not None and not (self.key_address and self.scorer == "linear"):
            raise ValueError(
                "model.address_init requires model.key_address=true and model.scorer=linear"
            )
        if self.routing == "dense" and (self.key_address or self.selected_readout):
            raise ValueError(
                "model.key_address and model.selected_readout require routed HSN; "
                "model.routing=dense makes both A5 features void"
            )
        if self.state_init != "fan_in" and not self.state_init.startswith("trunc_normal_"):
            raise ValueError(
                f"model.state_init={self.state_init!r} must be 'fan_in' or 'trunc_normal_<std>'"
            )
        if self.k_select > self.n_cells:
            raise ValueError(
                f"model.k_select={self.k_select} must be <= model.n_cells={self.n_cells}"
            )
        if self.k_min > self.k_select:
            raise ValueError(f"model.k_min={self.k_min} must be <= model.k_select={self.k_select}")
        if self.in_degree >= self.n_cells:
            raise ValueError(
                f"model.in_degree={self.in_degree} must be < model.n_cells={self.n_cells}"
            )
        if self.deadline_ms is not None and self.deadline_ms <= 0.0:
            raise ValueError(f"model.deadline_ms={self.deadline_ms} must be > 0 or null")
        for name, cells in (
            ("fixed_route", self.fixed_route),
            ("disabled_cells", self.disabled_cells),
        ):
            bad = [i for i in cells if i < 0 or i >= self.n_cells]
            if bad:
                raise ValueError(f"model.{name} has cell ids outside [0, {self.n_cells}): {bad}")
        if self.routing == "fixed" and not self.fixed_route:
            raise ValueError("model.routing=fixed requires a non-empty model.fixed_route")
        # --- P2.1: selection validation (Router.select enforces the same bounds at run time) ---
        if len(set(self.fixed_route)) != len(self.fixed_route):
            raise ValueError(f"model.fixed_route must list distinct cells, got {self.fixed_route}")
        if self.routing == "fixed" and not self.k_min <= len(self.fixed_route) <= self.k_select:
            raise ValueError(
                f"model.routing=fixed selects exactly the {len(self.fixed_route)} cells of "
                f"model.fixed_route, which must lie within [model.k_min, model.k_select] = "
                f"[{self.k_min}, {self.k_select}]"
            )
        if self.routing == "greedy_budget" and self.budget <= 0.0:
            raise ValueError(
                f"model.routing=greedy_budget needs model.budget > 0, got {self.budget}"
            )
        # --- end P2.1 ---
        # --- Amendment A8: the fast group ---
        if self.fast_cells:
            if self.routing != "topk":
                raise ValueError(
                    f"model.fast_cells={self.fast_cells} needs model.routing=topk, got "
                    f"{self.routing!r}"
                )
            if self.fast_cells >= self.k_select:
                raise ValueError(
                    f"model.fast_cells={self.fast_cells} must be < model.k_select="
                    f"{self.k_select}: the router keeps at least one slot"
                )
            fast_disabled = [i for i in self.disabled_cells if i < self.fast_cells]
            if fast_disabled:
                raise ValueError(
                    f"model.disabled_cells {fast_disabled} lie in the fast group "
                    f"[0, {self.fast_cells})"
                )
        if self.write_gate and (self.routing != "topk" or self.scorer != "linear"):
            raise ValueError(
                "model.write_gate (A10) needs model.routing=topk and model.scorer=linear, got "
                f"routing={self.routing!r}, scorer={self.scorer!r}"
            )
        if self.address_gate and not (self.key_address and self.scorer == "linear"):
            raise ValueError(
                "model.address_gate (A12) needs model.key_address=true and model.scorer=linear, "
                f"got key_address={self.key_address}, scorer={self.scorer!r}"
            )
        if self.address_gate_input != "u" and not self.address_gate:
            raise ValueError(
                f"model.address_gate_input={self.address_gate_input!r} (A13) says what "
                "model.address_gate reads; set model.address_gate=true or leave it at 'u'"
            )
        if self.address_gate_input == "u_no_fast" and not self.fast_readout:
            raise ValueError(
                "model.address_gate_input=u_no_fast (A13) leaves the fast cells' read out of "
                "the gate's input; without model.fast_readout there is none (use 'u')"
            )
        if self.cell_units != "routed" and self.routing != "topk":
            raise ValueError(
                f"model.cell_units={self.cell_units!r} needs model.routing=topk, got "
                f"{self.routing!r}"
            )
        if self.fast_units != "routed" and not self.fast_cells:
            raise ValueError(f"model.fast_units={self.fast_units!r} requires model.fast_cells > 0")
        if self.address_ngram > 1 and not self.key_address:
            raise ValueError(
                f"model.address_ngram={self.address_ngram} requires model.key_address=true"
            )
        if self.address_history != "byte" and self.address_ngram < 2:
            raise ValueError(
                f"model.address_history={self.address_history!r} carries the bytes of A9's "
                "n-gram addresses across windows; it needs model.address_ngram > 1"
            )
        if self.fast_readout and not (self.fast_cells and self.selected_readout):
            raise ValueError(
                "model.fast_readout requires model.fast_cells > 0 and model.selected_readout=true"
            )
        # --- end A8 ---
        # --- HSN-T: the window reader ---
        base_default = type(self).model_fields["reader_rotary_base"].default
        if not 1.0 < self.reader_rotary_base < float("inf"):  # also refuses NaN
            raise ValueError(
                f"model.reader_rotary_base={self.reader_rotary_base} must be a finite number "
                f"above 1: the base of the rotation's frequency ladder ({base_default} is the "
                "default)"
            )
        if self.reader == "none":
            if self.address_gate_input == "reader_prev":
                raise ValueError(
                    "model.address_gate_input=reader_prev reads the reader's output; set "
                    "model.reader=transformer"
                )
            if self.reader_span is not None:
                raise ValueError(
                    f"model.reader_span={self.reader_span} (HSN-T) is the span of model.reader; "
                    "set model.reader=transformer or leave it null"
                )
            if (
                self.reader_position != "rotary"
                or self.reader_rotary_pairs is not None
                or self.reader_rotary_dtype != "working"
                or self.reader_rotary_base != base_default
            ):
                raise ValueError(
                    "model.reader_position / reader_rotary_pairs / reader_rotary_dtype / "
                    "reader_rotary_base are the positions of model.reader; set "
                    "model.reader=transformer or leave them at their defaults"
                )
            if self.reader_carry or self.reader_top_words:
                raise ValueError(
                    "model.reader_carry / model.reader_top_words: each carries the keys of "
                    "model.reader across windows; set model.reader=transformer or leave them at 0"
                )
            if self.reader_mask != "document":
                raise ValueError(
                    f"model.reader_mask={self.reader_mask} is the mask of model.reader's "
                    "attention; set model.reader=transformer or leave it at document"
                )
            if self.reader_qk_norm is not False:
                raise ValueError(
                    f"model.reader_qk_norm={self.reader_qk_norm} normalises the queries and "
                    "keys of model.reader's attention; set model.reader=transformer or leave "
                    "it false"
                )
            if self.reader_short_conv:
                raise ValueError(
                    f"model.reader_short_conv={self.reader_short_conv} convolves the queries, "
                    "keys and values of model.reader's attention; set model.reader=transformer "
                    "or leave it at 0"
                )
        else:
            if self.address_gate_input == "reader_prev" and self.reader_width != self.d:
                raise ValueError(
                    f"model.address_gate_input=reader_prev: the gate's map reads width d = "
                    f"{self.d}; model.reader_width={self.reader_width} must equal it"
                )
            per_head, rest = divmod(self.reader_width, self.reader_heads)
            if rest or per_head % 2:
                raise ValueError(
                    f"model.reader_width={self.reader_width} must be a multiple of "
                    f"model.reader_heads={self.reader_heads} with an even width per head (the "
                    "positions rotate pairs of the attention's query and key)"
                )
            if self.reader_position == "learned" and (
                self.reader_rotary_pairs is not None
                or self.reader_rotary_dtype != "working"
                or self.reader_rotary_base != base_default
            ):
                raise ValueError(
                    "model.reader_position=learned has no rotation: leave "
                    "model.reader_rotary_pairs, model.reader_rotary_dtype and "
                    "model.reader_rotary_base at their defaults"
                )
            pairs = self.reader_rotary_pairs
            if isinstance(pairs, list) and len(pairs) != self.reader_layers:
                raise ValueError(
                    f"model.reader_rotary_pairs={pairs} names {len(pairs)} blocks and the "
                    f"reader has model.reader_layers={self.reader_layers}: one count for each "
                    "block, or one number for all of them"
                )
            qk_norm = self.reader_qk_norm
            if isinstance(qk_norm, list) and len(qk_norm) != self.reader_layers:
                raise ValueError(
                    f"model.reader_qk_norm={qk_norm} names {len(qk_norm)} blocks and the reader "
                    f"has model.reader_layers={self.reader_layers}: one entry for each block, "
                    "or one value for all of them"
                )
            counts = pairs if isinstance(pairs, list) else [] if pairs is None else [pairs]
            if any(n < 0 or n > per_head // 2 for n in counts):
                raise ValueError(
                    f"model.reader_rotary_pairs={pairs} must lie between 0 and the "
                    f"{per_head // 2} pairs of a head (model.reader_width / model.reader_heads "
                    "/ 2); null rotates all of them"
                )
            if self.reader_carry and self.reader_position == "learned":
                raise ValueError(
                    f"model.reader_carry={self.reader_carry} with model.reader_position=learned: "
                    "a learned position is the position in the window, so a key carried from "
                    "an earlier window would hold a position the current window also has; "
                    "the cache needs the rotary positions (distances only)"
                )
            if self.reader_carry and self.reader_span is not None:
                raise ValueError(
                    f"model.reader_carry={self.reader_carry} with model.reader_span="
                    f"{self.reader_span}: the carry is itself a sliding span (distances "
                    "0..reader_carry); leave model.reader_span null"
                )
            if self.reader_top_words and not self.reader_carry:
                raise ValueError(
                    f"model.reader_top_words={self.reader_top_words} extends the carried span "
                    "of model.reader_carry, which is 0: set model.reader_carry > 0"
                )
            if self.reader_short_conv == 1:
                raise ValueError(
                    "model.reader_short_conv=1: a convolution of width 1 mixes no bytes; set 0 "
                    "(off) or a width of 2 or more"
                )
            if self.reader_carry and self.reader_short_conv - 1 > self.reader_carry:
                raise ValueError(
                    f"model.reader_short_conv={self.reader_short_conv} reads "
                    f"{self.reader_short_conv - 1} positions back, and the carried inputs ride "
                    f"in the cache of model.reader_carry={self.reader_carry} positions: set "
                    "model.reader_short_conv - 1 <= model.reader_carry"
                )
            if self.reader_mask == "causal" and self.reader_span is not None:
                raise ValueError(
                    f"model.reader_mask=causal with model.reader_span={self.reader_span}: the "
                    "span limits the distances a position reads, which the causal mask alone "
                    "does not; leave model.reader_span null or the mask at document"
                )
            if self.reader_mask == "causal" and self.reader_carry:
                raise ValueError(
                    f"model.reader_mask=causal with model.reader_carry={self.reader_carry}: the "
                    "carried positions are read through a mask of their own (reader.read); "
                    "leave model.reader_carry at 0 or the mask at document"
                )
            top = counts[-1] if counts else None  # None: every pair rotated (the default)
            if self.reader_top_words and top != 0:
                raise ValueError(
                    f"model.reader_top_words={self.reader_top_words} needs the top block "
                    "unrotated (the last entry of model.reader_rotary_pairs 0, got "
                    f"{pairs}): a word entry keeps no position, and its distance to a query "
                    "changes from window to window"
                )
        table_rows = type(self).model_fields["reader_positions"].default
        if self.reader_position != "learned" and self.reader_positions != table_rows:
            raise ValueError(
                f"model.reader_positions={self.reader_positions} is the size of the learned "
                "position table: set model.reader_position=learned or leave it at "
                f"{table_rows}"
            )
        if not self.memory:
            if self.reader == "none":
                raise ValueError(
                    "model.memory=false is HSN-T without its memory (model_name: hsn_t): what "
                    "is left is the reader's path, so set model.reader=transformer"
                )
            if self.fast_cells or self.fast_readout:
                raise ValueError(
                    "model.memory=false: model.fast_cells / model.fast_readout (A8) are cells "
                    "of the memory and a read of them; leave both at their defaults"
                )
            if self.decoder_shortcut_dropout:
                raise ValueError(
                    "model.memory=false: model.decoder_shortcut_dropout drops q and u so that "
                    "the decoder reads the selected cells, and there are none; leave it at 0"
                )
            if self.zero_unseen_bytes:
                raise ValueError(
                    "model.memory=false: model.zero_unseen_bytes is built into the window "
                    "trainer of the model with its memory, which marks the bytes it trains on; "
                    "the generic trainer of this model marks none, so every byte would read "
                    "as zero. Leave it at false"
                )
            if self.unseen_bytes_as != "own":
                raise ValueError(
                    f"model.memory=false: model.unseen_bytes_as={self.unseen_bytes_as!r} is "
                    "built into the window trainer of the model with its memory, which marks "
                    "the bytes it trains on; the generic trainer of this model marks none, so "
                    "every byte would be unseen. Leave it at 'own'"
                )
        if self.cell_attention_heads:
            key = f"model.cell_attention_heads={self.cell_attention_heads}"
            if self.reader == "none":
                raise ValueError(
                    f"{key} is HSN-T's attention read of the cells (model_name: hsn_t): its "
                    "queries are the reader's output, so set model.reader=transformer. The "
                    "HSN has no attention"
                )
            if not self.memory:
                raise ValueError(
                    f"{key} reads the cells of the memory, and model.memory=false has none; "
                    "leave it at 0"
                )
            if not (self.key_address and self.selected_readout):
                raise ValueError(
                    f"{key} needs model.key_address=true (a key reads the cell's fixed address "
                    "code) and model.selected_readout=true (the read stands beside r_t)"
                )
            if self.d % self.cell_attention_heads:
                raise ValueError(
                    f"{key}: the heads share the cell width, so model.d={self.d} must be a "
                    "multiple of the number of heads"
                )
        if self.write_events != "byte":
            key = f"model.write_events={self.write_events}"
            if self.reader == "none":
                raise ValueError(
                    f"{key} is HSN-T's event loop (model_name: hsn_t): the decoder reads "
                    "every byte through the reader between two writes, so set "
                    "model.reader=transformer. The HSN writes at every byte"
                )
            if not self.memory:
                raise ValueError(
                    f"{key} says when the memory writes, and model.memory=false has none; "
                    "leave it at byte"
                )
            if not (self.key_address and self.selected_readout):
                raise ValueError(
                    f"{key} needs model.key_address=true (the last byte of the window before "
                    "is carried with A5's previous bytes, so that a window's first byte can "
                    "end a word) and model.selected_readout=true (r_t is kept per event)"
                )
            if self.fast_cells or self.fast_readout:
                raise ValueError(
                    f"{key}: model.fast_cells / model.fast_readout (A8) are not built into "
                    "the event loop (S reads the fast group of the position before at every "
                    "byte); leave them off"
                )
            if self.write_gate:
                raise ValueError(
                    f"{key}: model.write_gate (A10) is not built into the event loop (its "
                    "write cost is a mean over positions, and an event slot is not one)"
                )
        if self.word_address != "none":
            key = f"model.word_address={self.word_address}"
            if self.write_events != "word":
                raise ValueError(
                    f"{key} is the address of the loop over word ends: set "
                    f"model.write_events=word (it is {self.write_events})"
                )
            bad = [c for c in self.word_contexts if not 0 <= c < self.n_context]
            if bad or len(set(self.word_contexts)) != len(self.word_contexts):
                raise ValueError(
                    f"{key}: model.word_contexts={self.word_contexts} must be distinct context "
                    f"ids below model.n_context={self.n_context}"
                )
        cells_defaults = {
            name: type(self).model_fields[name].default
            for name in (
                "word_cells_value",
                "word_cells_gate_bias",
                "word_cells_n",
                "word_cells_ways",
                "word_cells_levels",
                "word_cells_min_len",
                "word_cells_kappa",
            )
        }
        if self.word_cells == "off":
            moved = [name for name, value in cells_defaults.items() if getattr(self, name) != value]
            if moved:
                raise ValueError(
                    f"model.{moved[0]}={getattr(self, moved[0])} describes the keyed word cells "
                    "(docs/amendments/word_cells.md), and model.word_cells is off: set "
                    "model.word_cells=hash | address or leave the model.word_cells_* keys at "
                    "their defaults"
                )
        else:
            key = f"model.word_cells={self.word_cells}"
            if self.reader == "none":
                raise ValueError(
                    f"{key}: the keyed word cells are HSN-T's (model_name: hsn_t), read by its "
                    "decoder beside the reader's output; set model.reader=transformer. The HSN "
                    "and the baselines have no such cells"
                )
            if not self.memory:
                raise ValueError(
                    f"{key}: the keyed cells are cells of the memory, written at its word "
                    "events, and model.memory=false has none; leave it off"
                )
            if self.write_events != "word" or self.word_address == "none":
                raise ValueError(
                    f"{key} needs model.write_events=word and model.word_address=exact | bag "
                    f"(got {self.write_events} and {self.word_address}): a key is the prefix of "
                    "a word of the word address's rule, and the write is taken at its word end"
                )
            if not self.word_contexts:
                raise ValueError(
                    f"{key}: model.word_contexts is empty, so no byte is text and nothing would "
                    "be written or read; name the text contexts of the run's data"
                )
            if not self.reader_carry:
                raise ValueError(
                    f"{key} needs model.reader_carry > 0: the cells ride with the window carry "
                    "of the carried reader (hsn.model.hsn.WindowCarry), and a write becomes "
                    "readable in the next window, so until then the word must lie in the "
                    "reader's sight (not built without the carry)"
                )
            if self.cell_attention_heads:
                raise ValueError(
                    f"{key}: model.cell_attention_heads={self.cell_attention_heads} (the "
                    "attention read m_t) is not built beside the keyed cells' read in stage 1; "
                    "leave it at 0"
                )
            if self.word_cells_ways > self.word_cells_n:
                raise ValueError(
                    f"{key}: model.word_cells_ways={self.word_cells_ways} candidate cells per "
                    f"key and only model.word_cells_n={self.word_cells_n} cells"
                )
            learned = self.word_cells_value != "bytes"
            if learned and (self.scorer != "linear" or self.routing != "topk"):
                raise ValueError(
                    f"{key} with model.word_cells_value={self.word_cells_value}: the keyed "
                    "write takes its cell and its unit from the router's scorer, whose weights "
                    "it splits by feature; it needs model.scorer=linear and model.routing=topk "
                    f"(got {self.scorer} and {self.routing})"
                )
            if learned and self.ablate_shared_u:
                raise ValueError(
                    f"{key} with model.word_cells_value={self.word_cells_value}: the keyed "
                    "write reads u_e in its cell input, which model.ablate_shared_u removes"
                )
            if not learned and self.word_cells_gate_bias != cells_defaults["word_cells_gate_bias"]:
                raise ValueError(
                    f"{key}: model.word_cells_gate_bias={self.word_cells_gate_bias} is where the "
                    "gate bias of the HSN's keyed write starts (model.word_cells_value=word | "
                    "cell); the by-rule value has no gate"
                )
            hashed = self.word_cells == "hash"
            if hashed and self.word_cells_kappa != cells_defaults["word_cells_kappa"]:
                raise ValueError(
                    f"{key}: model.word_cells_kappa={self.word_cells_kappa} weighs the address "
                    "prior of model.word_cells=address; hash has none"
                )
            if not hashed and not learned:
                raise ValueError(
                    f"{key}: the addressed cells are written by the HSN's cell update; set "
                    "model.word_cells_value=word | cell (bytes is the table of the hash arm)"
                )
            if not hashed and self.word_address != "exact":
                raise ValueError(
                    f"{key}: the address prior reads the exact word code of the prefix; it "
                    f"needs model.word_address=exact (got {self.word_address})"
                )
            if not hashed and self.word_cells_ways != cells_defaults["word_cells_ways"]:
                raise ValueError(
                    f"{key}: model.word_cells_ways={self.word_cells_ways} counts the hashed "
                    "candidates of model.word_cells=hash; the addressed cells have none"
                )
        # --- end HSN-T ---
        if self.zero_unseen_bytes and self.unseen_bytes_as != "own":
            raise ValueError(
                f"model.zero_unseen_bytes=true with model.unseen_bytes_as="
                f"{self.unseen_bytes_as!r}: zero_unseen_bytes=true is the older spelling of "
                "unseen_bytes_as=zero (docs/key_content.md); set one of the two"
            )
        return self


# --------------------------------------------------------------------------------------------------
# Appendix A.2  data.*
# --------------------------------------------------------------------------------------------------


class DataConfig(_StrictModel):
    """Appendix A.2 ``data.*``."""

    dataset: str = "synthetic_v1"  # dataset name
    manifest: Path | None = None  # split manifest with hashes (P0.4 / P4.1)
    tokenizer: Tokenizer = "bytes"  # only byte-level in this program
    tasks: list[str] = []  # task names or stage ids
    # P0.8: which P0.4 variants of the named tasks a run loads (train and dev alike); empty = every
    # variant the manifest has. The baselines and G1 train on ``[in_range]`` (plan P0.8, P1.9).
    variants: list[Variant] = []
    context_symbols: Path = Path("configs/data/context_symbols.yaml")  # id table
    split: Split = "train"  # guarded: test only in gate scripts
    # P0.5: start every document at a window boundary when streams are built (the tail of its
    # last window is padding). ``in_range`` (P0.4) means "the dependency fits one window", which
    # only holds when documents are aligned; off, a document may straddle a window boundary.
    align_docs: bool = True


# --------------------------------------------------------------------------------------------------
# Appendix A.3  train.*
# --------------------------------------------------------------------------------------------------


class AdaptiveLRConfig(_StrictModel):
    """Training-only feedback controller; disabled preserves existing training and hashes."""

    enabled: bool = False
    interval: int = Field(default=100, ge=1)
    monitor_docs: int = Field(default=32, ge=1)
    patience: int = Field(default=2, ge=1)
    cooldown: int = Field(default=2, ge=0)
    threshold: float = Field(default=0.01, gt=0.0, lt=1.0, allow_inf_nan=False)
    reduce_factor: float = Field(default=0.5, gt=0.0, lt=1.0, allow_inf_nan=False)
    increase_factor: float = Field(default=1.1, gt=1.0, allow_inf_nan=False)
    min_scale: float = Field(default=0.03125, gt=0.0, le=1.0, allow_inf_nan=False)
    max_scale: float = Field(default=1.0, ge=1.0, allow_inf_nan=False)
    grad_growth: float = Field(default=3.0, gt=1.0, allow_inf_nan=False)
    max_update_ratio: float = Field(default=0.01, gt=0.0, allow_inf_nan=False)
    router_max_update_ratio: float = Field(default=0.005, gt=0.0, allow_inf_nan=False)
    readout_max_update_ratio: float = Field(default=0.005, gt=0.0, allow_inf_nan=False)
    trial_windows: int = Field(default=2, ge=1)
    # Independent controller ablations; emergency guard/rollback cuts remain active.
    loss_cuts: bool = True
    gradient_cuts: bool = True
    update_cuts: bool = True
    trial_increases: bool = True


class RouteGuardConfig(_StrictModel):
    """``train.route_guard`` (A6, opt-in; :mod:`hsn.train.route_guard`): when an established
    route (a router unit's share of an input byte's positions) is being taken over by another
    unit, halve the gaining unit's applied router step, at whatever step it happens. Disabled
    preserves existing training and hashes."""

    enabled: bool = False
    # applied optimiser steps between two readings of the per-(input byte, unit) slot counts
    interval: int = Field(default=100, ge=1)
    # the event: the quarter of the input bytes whose established routes lost most have lost
    # this share of them on average
    lost_fraction: float = Field(default=0.1, gt=0.0, lt=1.0, allow_inf_nan=False)
    # a byte with fewer slots than this in an interval is left out of the reading
    min_slots: int = Field(default=100, ge=1)
    # a route (byte, unit) is established once the unit has held this share of the byte's slots
    # at `persistence` consecutive readings
    specialised: float = Field(default=0.25, gt=0.0, le=1.0, allow_inf_nan=False)
    persistence: int = Field(default=3, ge=1)
    # ... and only while training is no longer improving: the interval's mean training loss is
    # above the lowest interval mean so far by this fraction (units sorting the positions out
    # while the loss falls is learning, not a takeover)
    loss_rise: float = Field(default=0.02, ge=0.0, allow_inf_nan=False)
    # no event while the established routes hold less than this share of all slots
    min_usage: float = Field(default=0.001, ge=0.0, lt=1.0, allow_inf_nan=False)
    # the response: the step scale of the gaining unit's scorer rows is multiplied by this,
    # down to min_scale
    reduce_factor: float = Field(default=0.5, gt=0.0, lt=1.0, allow_inf_nan=False)
    min_scale: float = Field(default=0.015625, gt=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _drop_removed_restore(cls, data: Any) -> Any:
        """``restore`` (also rewind the gaining unit's rows one reading) existed on 10 and 11 Nov
        2026 and was removed after exp 400 (77.9 % at step 5,000 against 90.3 % without it). A
        stored configuration that has it switched off still loads and hashes as it did
        (:func:`_hash_view`); one that has it on cannot be run by this code."""
        if isinstance(data, Mapping) and "restore" in data:
            if data["restore"] not in (False, None):
                raise ValueError(
                    "train.route_guard.restore was removed (exp 400: worse than the guard "
                    "alone); the runs that used it are at commit adeb660"
                )
            data = {k: v for k, v in data.items() if k != "restore"}
        return data


class UpdateLimitGroup(_StrictModel):
    """One joint L2 trust region, selected by model parameter-name globs."""

    selectors: list[str] = Field(min_length=1)
    max_ratio: float = Field(gt=0.0, allow_inf_nan=False)


class UpdateLimitConfig(_StrictModel):
    """Cap proposed optimizer displacement; empty groups disable all work and state."""

    groups: dict[str, UpdateLimitGroup] = {}
    norm_floor: float = Field(default=1e-12, gt=0.0, allow_inf_nan=False)
    # For these groups, cap the radius's reference norm at this multiple of its initial norm.
    # Empty preserves the original current-weight-relative projection and checkpoint format.
    norm_growth_limits: dict[str, Annotated[float, Field(ge=1.0, allow_inf_nan=False)]] = {}

    @model_validator(mode="after")
    def _check_norm_growth_limits(self) -> Self:
        if set(self.norm_growth_limits) - set(self.groups):
            raise ValueError("update_limit.norm_growth_limits must name configured groups")
        return self


class GradientGrowthConfig(_StrictModel):
    """Selective, reversible update damping from sustained pre-clip gradient growth."""

    enabled: bool = False
    groups: dict[str, list[str]] = {}  # disjoint parameter-name globs, chosen by the experiment
    window: int = Field(default=100, ge=1)
    reference_lag: int = Field(default=500, ge=1)
    interval: int = Field(default=100, ge=1)  # observations per accepted finite samples
    growth_threshold: float = Field(default=1.5, gt=1.0, allow_inf_nan=False)
    global_growth_threshold: float = Field(default=1.25, gt=1.0, allow_inf_nan=False)
    min_share: float = Field(default=0.25, ge=0.0, le=1.0, allow_inf_nan=False)
    share_power: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    response_power: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    recovery_threshold: float = Field(default=1.1, ge=1.0, allow_inf_nan=False)
    recovery_rate: float = Field(default=0.1, gt=0.0, le=1.0, allow_inf_nan=False)
    min_scale: float = Field(default=0.25, gt=0.0, le=1.0, allow_inf_nan=False)
    norm_floor: float = Field(default=1e-12, gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_growth(self) -> Self:
        if self.reference_lag < self.window:
            raise ValueError("gradient_growth.reference_lag must be >= window")
        if self.recovery_threshold >= self.growth_threshold:
            raise ValueError("gradient_growth.recovery_threshold must be below growth_threshold")
        if self.enabled and (not self.groups or any(not v for v in self.groups.values())):
            raise ValueError("gradient_growth.enabled requires nonempty parameter selectors")
        return self


class TrainConfig(_StrictModel):
    """Appendix A.3 ``train.*`` including loss weights and the one-at-a-time auxiliary rule."""

    # P2.6: unset resolves per model.routing (dense -> adamw, a selection mode -> lazy_adamw) in
    # RunConfig._default_optimizer_by_routing; an explicit value is kept.
    optimizer: Optimizer = "adamw"
    lr: float = Field(default=1e-3, gt=0.0)
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_steps: int = Field(default=0, ge=0)
    schedule: str = "constant"  # constant | cosine | linear | wsd (P1.13)
    # --- P1.13: recurrent stability levers (python/hsn/train/loop.py) ---
    # schedule = wsd: the decay over the last round(decay_fraction * steps) steps (1 - sqrt to 0);
    # required with wsd, refused with any other schedule
    decay_fraction: float | None = None
    # the HSN cell's parameter group (every trainable parameter of HSN.cell): lr = lr * cell_lr_mult
    # and, on its tensors of ndim >= 2, weight decay cell_weight_decay (None = weight_decay)
    cell_lr_mult: float = Field(default=1.0, gt=0.0)
    cell_weight_decay: float | None = Field(default=None, ge=0.0)
    # A5 stability: HSN.router and the whole HSN.decoder get independent learning rates.
    # Defaults preserve the existing optimiser groups and checkpoint layout.
    router_lr_mult: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    readout_lr_mult: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    adaptive_lr: AdaptiveLRConfig = AdaptiveLRConfig()
    update_limit: UpdateLimitConfig = UpdateLimitConfig()
    gradient_growth: GradientGrowthConfig = GradientGrowthConfig()
    route_guard: RouteGuardConfig = RouteGuardConfig()  # A6, opt-in; hash-omitted at its default
    # --- end P1.13 ---
    # --- P1.15: the gradient-spike guard (python/hsn/train/loop.py). None: off (today's training).
    # Skip a step whose global gradient norm (before clipping) exceeds spike_factor x the median of
    # the last spike_window applied finite norms (once min(20, spike_window) are known); counted
    # in P1.12's stop rule. 100 sits at the edge of ordinary variation: on the stored runs it
    # would skip 55 steps in 17 of 108 non-failed runs, learners among them (180x to 572x steps
    # in exps 65, 154, 155, 161); exp 171's jump (7e10x) and the peak of exp 170's burst (5e14x)
    # are caught at any factor up to about 1e10. For experiments 1e3 to 1e4 is the safer choice
    # (only 3 runs skip anything at 1e4). spike_window is read only with spike_factor set (the
    # user's request, 8 Nov).
    spike_factor: float | None = Field(default=None, gt=1.0)
    spike_window: int = Field(default=100, ge=1)
    # Compare the recent spike_window median with the median slow_burst_window applied steps
    # earlier, as well as checking the current norm. Requires spike_factor; None disables it.
    slow_burst_factor: float | None = Field(default=None, gt=1.0, allow_inf_nan=False)
    slow_burst_window: int = Field(default=250, ge=1)
    # write a dump of the pre-step state at the first step a guard skips (non-finite, or a spike
    # with spike_factor set), for a deterministic replay (python/hsn/train/divergence.py)
    divergence_dump: bool = True
    divergence_max_dumps: int = Field(default=1, ge=1, le=32)
    divergence_healthy_every: int = Field(default=0, ge=0)
    divergence_healthy_keep: int = Field(default=2, ge=1, le=8)
    # --- end P1.15 ---
    # --- P1.16: rollback on a guard trigger (python/hsn/train/rollback.py). None: off (today's
    # training). Every rollback_every steps the trainer keeps an in-memory snapshot of the
    # parameters, buffers and optimiser state (a ring of two); a step the guards would skip
    # (non-finite, or a spike with spike_factor set) restores the older snapshot in place, discards
    # rollback_skip steps' worth of windows and starts fresh documents, and trains at lr *
    # rollback_lr_mult for rollback_lr_steps steps. The run stops (failure kind rollback) at its
    # rollback_max + 1-th trigger. A trigger before the first snapshot is P1.15's skip. The other
    # four keys are read only with rollback_every set. Recommended 50 / 10 / 0.5 / 200 / 5. All five
    # are left out of the configuration hash at their defaults (HASH_OMIT_AT_DEFAULT).
    rollback_every: int | None = Field(default=None, ge=1)
    rollback_skip: int = Field(default=0, ge=0)
    rollback_lr_mult: float = Field(default=1.0, gt=0.0, le=1.0)
    rollback_lr_steps: int = Field(default=0, ge=0)
    rollback_max: int = Field(default=5, ge=1)
    # oldest preserves the original recovery; guard_horizon uses the newest snapshot at or
    # before the trigger's reference horizon (cadence for sharp/nonfinite, full slow history).
    rollback_selection: Literal["oldest", "guard_horizon"] = "oldest"
    # --- end P1.16 ---
    unroll: int = Field(default=256, ge=1)  # TBPTT window
    batch: int = Field(default=4, ge=1)  # batching (P4.3)
    micro_batch: int = Field(default=4, ge=1)
    grad_accum: int = Field(default=1, ge=1)
    # Opt-in (16 Nov 2026; docs/tbptt_windows.md): the windows one gradient segment joins. The
    # train.grad_accum windows of an optimiser step are cut into segments of tbptt_windows
    # consecutive windows (grad_accum must be a multiple); the carried state is detached at a
    # segment's start only and stays attached between its windows, and the segment's loss takes
    # one backward pass, so a later window's loss reaches what an earlier window of the segment
    # wrote. The HSN trainer's eager or compiled window without CUDA graphs only. A trainer
    # option: no model equation changes. 1 (default): every window starts detached (P1.7).
    tbptt_windows: int = Field(default=1, ge=1)
    # --- the generic trainer's host reads (docs/trainer_host_sync.md; opt-in, 17 Nov 2026) ---
    # host_sync: when the generic trainer (HSN-T without its memory and the baselines; refused
    # for the HSN trainer) reads a step's loss, accuracy and gradient norm on the host.
    # "per_step" (default): within the step, as before (five synchronisations a step), bit for
    # bit. "stats": they stay on the device; the loss is the masked mean (no boolean indexing),
    # a non-finite step is skipped on the device by the fused optimiser (fused_adamw), and the
    # host reads a step's values one step later without draining the card, at once at a stats,
    # evaluation or checkpoint step, and when a step record is read; the skip count, its log and
    # the stop rule follow then. Refuses what needs a step's value on the host before the next
    # step (host_sync_refusals): spike_factor, rollback_every, adaptive_lr, gradient_growth,
    # update_limit, weight_ema, divergence_dump, answer_weight != 1, grad_norm_precision
    # float64, fp16. Both keys left out of the configuration hash at their defaults.
    host_sync: Literal["per_step", "stats"] = "per_step"
    # fused_adamw: torch.optim.AdamW(fused=True), one kernel for every tensor, in place of the
    # foreach implementation; the same update to rounding. The generic trainer only.
    fused_adamw: bool = False
    # --- end the generic trainer's host reads ---
    # Opt-in (17 Nov 2026; docs/reach_dropout.md): reach dropout of HSN-T's reader, training only.
    # In every training window each batch row reads, with probability reach_dropout, through the
    # reader with the per-block span reach_dropout_span (the mask model.reader_span=S gives); the
    # other rows read the whole window. Drawn per row from a generator seeded by the run seed
    # and the window counter (the global random stream is untouched; a resume replays it).
    # Evaluation and every other forward pass read as configured. A trainer option: no model
    # equation or parameter changes. Needs hsn_t with its memory and model.reader_span null.
    # With model.reader_carry = C > 0 (allowed since 18 Nov 2026) the short rows also read the
    # reader's cache with the span, as model.reader_carry = S - 1 would (S <= C), and a row's
    # draw is held until its next document start (docs/reach_dropout.md).
    # 0.0 (default): off, bit for bit. Both keys hashed when set; the span is read only when
    # reach_dropout > 0.
    reach_dropout: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    reach_dropout_span: int = Field(default=16, ge=1)
    precision: Precision = "bf16"  # autocast dtype (fp64 only for gradcheck)
    grad_clip: float = Field(default=1.0, ge=0.0)  # global norm clip
    # Opt-in wide norm reduction AND scaling; native preserves historical clipping bitwise.
    # MPS uses CPU float64. True NaN/Inf gradients still reach the existing nonfinite guard.
    grad_norm_precision: GradNormPrecision = "native"
    # A6 (docs/amendments/A6_feedback_gradient.md; opt-in, forward values unchanged): the feedback
    # reads of the recurrent state that are constants in the backward pass. "summary": S reads
    # q[t-1]; "eps": the cell and the scorer read eps = z - P(q[t-1]) (L_pred keeps its gradient
    # into P and q); "state": a cell reads its own h and its neighbours' messages; "router": the
    # scorer's features (u, eps, h). With all four the backward recurrence is the gated carry
    # (1 - b) alone, which cannot amplify a gradient. Empty (default): full BPTT, as before.
    feedback_detach: list[FeedbackPath] = []
    # A6 (same amendment; opt-in): the per-row limit on the gradient a position passes back into
    # the recurrent state. At every position each row's dL/dq is scaled to at most this norm and
    # its dL/dh to at most state_grad_clip / sqrt(n_cells) (the share a summary gradient gives the
    # cells). A row under the limit keeps its gradient unscaled, so a healthy window is plain
    # backpropagation through time; a row whose gradient blows up at a write no longer replaces
    # the batch's. None (default): off. Calibrated at B32 on the delayed task: healthy rows stay
    # below 0.16 in h (2.95 in q) from step 3,000 to 8,500 of exp 346. Tested (exps 354, 355): it
    # did not prevent collapses; not part of the recommended recipe (docs/p1_18_a6_results.md).
    state_grad_clip: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    # A6 (opt-in): the same limit without a scale. At every position a row's dL/dq (and its dL/dh)
    # is at most this multiple of the batch's typical live row there (the 90th percentile of the
    # rows that carry a gradient at that position). On exp 346's checkpoints from step 500 to
    # 8,500 a limit of 3.0 acts on 0 % to 0.9 % of the live row-positions, at most one document
    # per window (the isolated ones at 9x to 21x), at every stage of a run, which one absolute
    # number cannot do (healthy rows grow twentyfold). May be combined with state_grad_clip: the
    # smaller limit applies. None (default): off. Tested (exp 364): it did not remove the drops.
    state_grad_ratio: float | None = Field(default=None, gt=1.0, allow_inf_nan=False)
    # A6 (opt-in; hsn.train.weight_ema): the decay of an exponential moving average of the weights,
    # updated after every applied optimiser step (with a warm-up, so the average follows the
    # weights closely early in a run). Training itself is unchanged, step for step; evaluations
    # during the run, the final evaluation, the trained-state diagnostics and the probes score the
    # averaged weights. A checkpoint's "model" stays the training weights and its
    # extra["weight_ema"] carries the average (load_checkpoint(..., averaged=True) reads it). Any
    # model. None (default): off, every score is of the training weights as before.
    weight_ema: float | None = Field(default=None, gt=0.0, lt=1.0, allow_inf_nan=False)
    steps: int = Field(default=1000, ge=1)  # schedule
    eval_every: int = Field(default=100, ge=1)
    ckpt_every: int = Field(default=500, ge=1)
    stats_every: int = Field(default=50, ge=1)
    q_resync_every: int = Field(default=64, ge=1)  # windows between exact q recomputation
    lambda_p: float = 1.0  # loss weights (§2.6); only L_pred is on by default
    lambda_r: float = 0.0
    lambda_d: float = 0.0
    lambda_e: float = 0.0
    lambda_c: float = 0.0
    lambda_b: float = 0.0
    lambda_g: float = 0.0
    lambda_u: float = 0.0
    lambda_ponder: float = 0.0
    # A10 (needs model.write_gate): weight of the write cost, the share of the routed slots that
    # may write, averaged over the window. 0 (default): no cost term.
    lambda_w: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    aux_enabled: list[str] = []  # which of cost / balance / graph are on (<= 1 unless justified)
    allow_multiple_aux: str = ""  # written justification enabling > 1
    gate_mode: GateMode = "soft"  # P2.2
    soft_until_step: int = Field(default=0, ge=0)  # P2.2 schedule values (neutral by default)
    temperature_start: float = Field(default=1.0, gt=0.0)
    temperature_end: float = Field(default=1.0, gt=0.0)
    temperature_steps: int = Field(default=0, ge=0)
    # Opt-in, forward values unchanged (docs/a6_takeover_followup.md): which scores the
    # straight-through unit weight of an executed slot differentiates. "softmax" (the default,
    # P2.2): the softmax over the cell's units, so raising the executed unit's weight lowers every
    # other unit's score at that position, and a unit with most of the slots at a kind of position
    # pushes the others down there. "executed": the executed unit's score alone (the other units'
    # scores are constants of that softmax): a unit that did not run gets no gradient from the
    # slot. Amendment A7 (docs/amendments/A7_unit_credit.md): "executed" is on in the HSN-T
    # memory recipe (configs/experiments/hsn_t_memory.yaml, the user's decision of 16 Nov 2026);
    # off by default and in the HSN recipes (hsn_recipe_a6 and before).
    unit_credit: Literal["softmax", "executed"] = "softmax"
    # Opt-in warm start (13 Nov 2026): the weights of a checkpoint written by another run whose
    # model has the same parameters (strict key match); the run's weight average is taken when
    # the checkpoint holds one (the model its evaluations scored). Training starts at step 0
    # with a fresh optimiser, schedule, weight average and loader: nothing else of the
    # checkpoint is used. null = the usual initialisation. Hashed when set.
    init_from: Path | None = None
    # Opt-in diagnostic (13 Nov 2026), training only: the weight of an answer position in the
    # task loss relative to the other loss positions. An answer is a loss position whose recorded
    # dependency is longer than one symbol (the answer to a stored fact); the supervised text
    # positions of the story-text tasks have dependency 1. The task loss is the weighted mean
    # sum(w * ce) / sum(w). 1.0 (default) is the plain mean, bit for bit. Not a fix for real
    # text, where no position is marked as an answer; it shows whether a failure to bind is a
    # matter of loss balance. Hashed when set; the split and fused windows refuse it.
    answer_weight: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    # Opt-in diagnostic (14 Nov 2026), training only, needs model.address_gate (A12): the gate's
    # weights ``G`` are trained for this many optimiser steps and keep their value from then on
    # (every later step is undone for ``G`` alone, its weight decay included; everything else
    # trains as before). It tests where a long run's fitting to the training keys sits: in the
    # hold-out runs of 14 Nov the 18,000-step model with its 9,000-step ``G`` scored 94.7 % on
    # unseen keys against 85.8 % with its own. null (default): off, bit for bit. Hashed when
    # set.
    address_gate_hold_step: int | None = Field(default=None, ge=0)
    # Opt-in (15 Nov 2026, docs/key_content.md), training only, HSN and HSN-T: byte-content
    # dropout. In every training window each position is drawn with this probability, and at a
    # drawn position the encoder E and, in HSN-T, the reader read a zero row in place of the
    # byte's row of their content tables: the same positions for both, so the byte's content
    # is gone there. The fixed byte codes and the address features (A5, A9) still see the
    # byte, the prediction loss keeps its target, and no cell, router or gate equation
    # changes. The positions come from a generator of their own, seeded with the run seed and
    # the optimiser step, so a resumed or replayed step draws them again and the global random
    # stream is never read. Evaluation and inference are unchanged. 0.0 (default): off, bit
    # for bit. Hashed when set.
    content_dropout: float = Field(default=0.0, ge=0.0, lt=1.0, allow_inf_nan=False)
    # Opt-in (15 Nov 2026, docs/key_content.md): what a position drawn by train.content_dropout
    # reads in place of its byte's content. "zero" (default): a zero row, as above, bit for
    # bit. "unknown": a learned "unknown" row, one per content table (the byte embedding and,
    # in HSN-T, the reader's embedding): a parameter of its own that exists only with this
    # value, drawn as that table's rows are from a generator of its own, and trained by the
    # dropped positions alone. So a missing content reads as "a byte whose content is not
    # known" and not as a blank; model.unseen_bytes_as=unknown gives never-trained bytes the
    # same row. Needs train.content_dropout > 0 (without a drawn position the row is never
    # trained). Hashed when set.
    content_dropout_target: Literal["zero", "unknown"] = "zero"
    # Opt-in, forward values unchanged (docs/a6_takeover_followup.md): which cells and units the
    # straight-through gradient of a routed training window can reach. "selected" (the default):
    # the sparse round computes the selected cells with their chosen unit only, so a cell or a
    # unit that was not selected gets no gradient: the router is told how useful its choice was,
    # never how useful another one would have been. "all": the training window runs the masked
    # round, the model's own reference for the sparse one (every cell computes its candidate
    # with the selection's unit weights over every unit; only the selected cells are written), so
    # the cell mask's and the unit weights' straight-through gradient covers every cell and
    # unit. Costs the dense step's time. Not adopted by any recipe.
    ste_scope: Literal["selected", "all"] = "selected"
    epsilon_start: float = Field(default=0.0, ge=0.0, le=1.0)
    epsilon_end: float = Field(default=0.0, ge=0.0, le=1.0)
    epsilon_steps: int = Field(default=0, ge=0)
    p_dense: float = Field(default=0.0, ge=0.0, le=1.0)
    probe_fraction: float = Field(default=0.05, ge=0.0, le=1.0)  # P2.3
    n_probe: int = Field(default=4, ge=0)
    # None probes to the current window's end, allowing delayed writes to receive utility
    # supervision. Integers preserve the original fixed-horizon experiment protocol.
    probe_horizon: int | None = Field(default=16, ge=1)
    ema_decay: float = Field(default=0.99, ge=0.0, le=1.0)
    replay_fraction: float = Field(default=0.25, ge=0.0, le=1.0)  # rows per window from replay
    distill_temperature: float = Field(default=2.0, gt=0.0)  # P3.2
    obsolete_label_versions: list[int] = []
    ewc_cap: float = Field(default=1.0, gt=0.0)  # P3.3
    ewc_batches: int = Field(default=64, ge=1)
    ewc_groups: dict[str, list[str]] = {}  # group name -> parameter-name prefixes
    pcgrad: bool = False  # P3.6
    pcgrad_eps: float = Field(default=1e-8, gt=0.0)
    interference_window: int = Field(default=32, ge=1)
    shared_lr_scale_on_conflict: float = Field(default=0.5, ge=0.0, le=1.0)
    activation_checkpoint: ActivationCheckpoint = "none"  # P4.3
    deterministic: bool = False  # deterministic kernels and backward
    # P0.5: hyperparameter-search trials every method gets (paper §12: equal search budgets).
    search_trials: int = Field(default=1, ge=1)
    # ---- P1.6: prediction loss with collapse protection (model.predictor_target = ema_encoder) --
    # EMA rate of the target encoder, p_t <- tau * p_t + (1 - tau) * p_online after each optimiser
    # step (1.0 freezes the target, 0.0 copies the online encoder every step).
    ema_tau: float = Field(default=0.99, ge=0.0, le=1.0)
    # Variance floor on the batch of online encodings: mean(relu(gamma - sqrt(var + eps))) per
    # dimension; 0.0 disables the term. Ignored with the fixed-embedding target.
    variance_floor_gamma: float = Field(default=1.0, ge=0.0)
    # ---- end P1.6 -------------------------------------------------------------------------------
    # ---- P2.2: selection gradients (python/hsn/train/schedules.py, hsn.train.tbptt) -------------
    # EMA rate of the REINFORCE reward baseline (gate_mode = reinforce): after every window
    # b <- decay * b + (1 - decay) * R, R = -(task loss of the window). Other gate modes ignore it.
    reinforce_baseline_decay: float = Field(default=0.9, ge=0.0, lt=1.0)
    # ---- end P2.2 -------------------------------------------------------------------------------

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.gradient_growth.enabled and (
            self.adaptive_lr.enabled
            or self.rollback_every is not None
            or self.spike_factor is not None
        ):
            raise ValueError(
                "gradient_growth requires adaptive_lr, rollback and finite spike skipping off"
            )
        if (
            self.adaptive_lr.enabled
            and self.rollback_every is not None
            and (self.rollback_lr_steps != 0 or self.rollback_lr_mult != 1.0)
        ):
            raise ValueError(
                "adaptive_lr owns persistent recovery cuts: use rollback_lr_steps=0 and "
                "rollback_lr_mult=1 with adaptive_lr.enabled"
            )
        # --- P2.2: a schedule whose end value can never be reached is refused, not ignored ---
        for what in ("temperature", "epsilon"):
            start, end = getattr(self, f"{what}_start"), getattr(self, f"{what}_end")
            if getattr(self, f"{what}_steps") == 0 and start != end:
                raise ValueError(
                    f"train.{what}_steps=0 holds train.{what}_start={start} for the whole run, but "
                    f"train.{what}_end={end} differs and would never be reached; give a step count "
                    "or set the end equal to the start"
                )
        # --- end P2.2 ---
        unknown = [term for term in self.aux_enabled if term not in AUX_TERMS]
        if unknown:
            raise ValueError(f"train.aux_enabled names unknown terms {unknown}; known: {AUX_TERMS}")
        if len(set(self.aux_enabled)) != len(self.aux_enabled):
            raise ValueError(f"train.aux_enabled lists a term twice: {self.aux_enabled}")
        if len(self.aux_enabled) > 1 and not self.allow_multiple_aux.strip():
            raise ValueError(
                f"train.aux_enabled={self.aux_enabled} turns on more than one auxiliary loss; "
                "penalties are added one at a time (global rule 4). Set train.allow_multiple_aux "
                "to a written justification to override."
            )
        if not all(0.0 <= b < 1.0 for b in self.betas):
            raise ValueError(f"train.betas={self.betas} must lie in [0, 1)")
        # --- P1.13: the WSD decay length is read by schedule = wsd only ---
        if self.schedule == "wsd":
            fraction = self.decay_fraction
            if fraction is None:
                raise ValueError(
                    "train.schedule=wsd needs train.decay_fraction, the length of the final decay "
                    "as a fraction of train.steps (e.g. 0.2)"
                )
            if not 0.0 < fraction <= 1.0:
                raise ValueError(f"train.decay_fraction={fraction} must lie in (0, 1]")
            decay = wsd_decay_steps(fraction, self.steps)
            if decay < 1:
                raise ValueError(
                    f"train.decay_fraction={fraction} of train.steps={self.steps} rounds to "
                    f"{decay} decay steps; the decay needs at least one"
                )
            if self.steps - decay < self.warmup_steps:
                raise ValueError(
                    f"train.schedule=wsd: the decay over the last {decay} of {self.steps} steps "
                    f"would start at step {self.steps - decay}, inside the warm-up of "
                    f"train.warmup_steps={self.warmup_steps}; shorten one of them"
                )
        elif self.decay_fraction is not None:
            raise ValueError(
                f"train.decay_fraction={self.decay_fraction} is read by train.schedule=wsd only, "
                f"but train.schedule={self.schedule!r}; drop it or use wsd"
            )
        # --- end P1.13 ---
        # --- P1.15: the spike window is read by the spike guard only ---
        if self.spike_factor is None and self.spike_window != 100:
            raise ValueError(
                f"train.spike_window={self.spike_window} is read by the gradient-spike guard only, "
                "but train.spike_factor is not set; drop it or set the factor"
            )
        # --- end P1.15 ---
        if self.slow_burst_factor is not None and self.spike_factor is None:
            raise ValueError("train.slow_burst_factor requires train.spike_factor")
        if self.slow_burst_factor is None and self.slow_burst_window != 250:
            raise ValueError("train.slow_burst_window requires train.slow_burst_factor")
        # --- P1.16: the rollback's other keys are read only with rollback_every set ---
        if self.rollback_every is None:
            ignored = [
                f"train.{key}={getattr(self, key)}"
                for key in ROLLBACK_KEYS[1:]
                if getattr(self, key) != type(self).model_fields[key].default
            ]
            if self.rollback_selection != "oldest":
                ignored.append(f"train.rollback_selection={self.rollback_selection}")
            if ignored:
                raise ValueError(
                    f"{', '.join(ignored)} are read by the rollback only (P1.16), but "
                    "train.rollback_every is not set; drop them or set the cadence"
                )
        # --- end P1.16 ---
        if len(set(self.feedback_detach)) != len(self.feedback_detach):
            raise ValueError(
                f"train.feedback_detach={self.feedback_detach} names a path twice; known: "
                f"{list(FEEDBACK_PATHS)}"
            )
        if self.weight_ema is not None and self.rollback_every is not None:
            raise ValueError(
                f"train.weight_ema={self.weight_ema} with train.rollback_every="
                f"{self.rollback_every}: the rollback's snapshots do not hold the averaged "
                "weights; use one of them"
            )
        # --- train.tbptt_windows: segments of whole optimiser steps ---
        if self.grad_accum % self.tbptt_windows:
            raise ValueError(
                f"train.tbptt_windows={self.tbptt_windows} joins that many windows of one "
                f"optimiser step, but train.grad_accum={self.grad_accum} is not a multiple of it: "
                "a segment never spans two optimiser steps; set train.grad_accum to a multiple"
            )
        return self


# --------------------------------------------------------------------------------------------------
# Appendix A.4  replay.*, fast.*, growth.*, san.*, stream.*, serve.*
# --------------------------------------------------------------------------------------------------


class ReplayConfig(_StrictModel):
    """Appendix A.4 ``replay.*`` (P3.1)."""

    path: Path | None = None
    capacity: int = Field(default=100_000, ge=0)
    quotas: dict[str, int] = {}  # stratum -> minimum records
    near_dup_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    expiry_days: int | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.expiry_days is not None and self.expiry_days < 1:
            raise ValueError(f"replay.expiry_days={self.expiry_days} must be >= 1 or null")
        return self


class FastConfig(_StrictModel):
    """Appendix A.4 ``fast.*`` (P3.4)."""

    rank: int = Field(default=8, ge=1)
    rho: float = Field(default=1.0, gt=0.0)  # norm bound of the residual
    eta: float = Field(default=0.01, gt=0.0)  # local learning rate
    steps_max: int = Field(default=10, ge=1)
    retention_max_loss_pp: float = Field(default=1.0, ge=0.0)


class GrowthConfig(_StrictModel):
    """Appendix A.4 ``growth.*`` (P3.5 / P4.2)."""

    threshold_per_task: dict[str, float] = {}  # task -> accuracy threshold
    windows: int = Field(default=3, ge=1)
    cap: float = Field(default=0.25, ge=0.0)
    budget_per_stage: dict[str, int] = {}  # stage -> step budget
    quality_tolerance_pp: float = Field(default=1.0, ge=0.0)
    # Set by the growth controller from the *measured* count at stage start; never a stored number.
    starting_params: int | None = None


class SanConfig(_StrictModel):
    """Appendix A.4 ``san.*`` (P4.6)."""

    update_every_windows: int = Field(default=16, ge=1)
    validation_windows: int = Field(default=4, ge=1)
    max_edges: int = Field(default=128, ge=0)  # n_cells * in_degree for the reference configuration
    k_random: int = Field(default=4, ge=0)
    quality_tolerance_pp: float = Field(default=1.0, ge=0.0)


class StreamConfig(_StrictModel):
    """Appendix A.4 ``stream.*`` (P4.4). A hardware profile may override any of these keys."""

    enabled: bool = False
    device_budget_bytes: int = Field(default=0, ge=0)
    host_budget_bytes: int = Field(default=0, ge=0)
    policy: StreamPolicy = "utility_lru"
    hot_windows: int = Field(default=4, ge=1)
    prefetch_top: int | str = "2K"  # an integer or "<n>K" (a multiple of model.k_select)

    @field_validator("prefetch_top", mode="before")
    @classmethod
    def _digits_to_int(cls, value: object) -> object:
        if isinstance(value, str) and value.isdigit():
            return int(value)
        return value

    @field_validator("prefetch_top")
    @classmethod
    def _check_prefetch_top(cls, value: int | str) -> int | str:
        if isinstance(value, int):
            if value < 0:
                raise ValueError(f"stream.prefetch_top={value} must be >= 0")
            return value
        if not _PREFETCH_TOP_RE.match(value):
            raise ValueError(
                f"stream.prefetch_top={value!r} must be a non-negative integer or '<n>K' "
                "(a multiple of model.k_select)"
            )
        return value


class ServeLimitsConfig(_StrictModel):
    """``serve.limits.*`` (P5.4 ``Limits``)."""

    max_input_bytes: int = Field(default=65_536, ge=1)
    max_tokens: int = Field(default=4096, ge=1)
    max_budget: float = Field(default=1.0, gt=0.0)
    max_deadline_ms: float = Field(default=1000.0, gt=0.0)
    rps_per_tenant: float = Field(default=10.0, gt=0.0)


class ServeConfig(_StrictModel):
    """Appendix A.4 ``serve.*`` (P5.3 / P5.4)."""

    persistence_enabled: bool = False
    state_ttl_s: int = Field(default=3600, ge=1)
    encryption: Encryption = "none"
    limits: ServeLimitsConfig = ServeLimitsConfig()
    capture_policy: CapturePolicy = "disabled"


# --------------------------------------------------------------------------------------------------
# baseline.*  (P0.5; not in Appendix A, which only describes HSN)
# --------------------------------------------------------------------------------------------------


class GRUBaselineConfig(_StrictModel):
    """``baseline.gru.*``: the GRU byte-level language model of P0.5.

    Defaults are the documented ≈2M-parameter setting for the reference data (``model.vocab_size``
    256, ``model.n_context`` 16): 1,977,856 parameters as measured by ``GRUBaseline.param_report``.
    """

    d_model: int = Field(default=384, ge=1)  # embedding and hidden width
    n_layers: int = Field(default=2, ge=1)  # stacked GRU layers
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)  # on embeddings, between layers, on output


class TransformerBaselineConfig(_StrictModel):
    """``baseline.transformer.*``: the causal Transformer of P0.5 (context window ``train.unroll``).

    Defaults are the documented ≈2M-parameter setting for the reference data and ``train.unroll``
    256: 1,930,624 parameters as measured by ``TransformerBaseline.param_report``.

    Two opt-in keys (17 Nov 2026, ``docs/transformer_xl_baseline.md``) make it the
    Transformer-XL-style control: ``position: rotary`` replaces the learned position table by a
    rotation of the queries and keys (no parameter; scores depend on distances only), and
    ``carry: M`` keeps the keys and values of the last ``M`` positions of the windows before,
    detached, for every block to attend (segment-level recurrence). At their defaults (``learned``,
    0) the model is the one above, bit for bit, and the keys stay out of the configuration hash.
    """

    d_model: int = Field(default=192, ge=1)  # width; must be a multiple of n_heads
    n_layers: int = Field(default=4, ge=1)  # pre-norm blocks
    n_heads: int = Field(default=4, ge=1)  # attention heads
    ffn_hidden: int = Field(default=768, ge=1)  # MLP hidden width (4 × d_model)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)  # embeddings, attention, residual branches
    # learned: a position table over the window (the model as it was); rotary: queries and keys
    # rotated by their position (RoPE), no parameter, needed by `carry`
    position: TransformerPosition = "learned"
    # Transformer-XL's memory length M: the cached positions of the windows before (0: none)
    carry: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"baseline.transformer.d_model={self.d_model} must be a multiple of "
                f"n_heads={self.n_heads}"
            )
        if self.position == "rotary" and (self.d_model // self.n_heads) % 2:
            raise ValueError(
                f"baseline.transformer.position=rotary rotates pairs of channels: the head width "
                f"d_model / n_heads = {self.d_model // self.n_heads} must be even"
            )
        if self.carry and self.position != "rotary":
            raise ValueError(
                f"baseline.transformer.carry={self.carry} needs baseline.transformer.position="
                "rotary: a learned position is the position in the window, which a cached key "
                "would share with a key of the current window"
            )
        return self


class SelectiveSSMBaselineConfig(_StrictModel):
    """``baseline.selective_ssm.*``: the Mamba-style selective state-space model (the paper's
    "selective recurrent memory" control, plan P2.13; :mod:`hsn.baselines.mamba`).

    Defaults are a ≈2M-parameter setting for the reference data: 1,887,744 parameters as measured
    by ``MambaBaseline.param_report``.
    """

    d_model: int = Field(default=256, ge=1)  # residual width
    n_layers: int = Field(default=4, ge=1)  # Mamba blocks
    d_state: int = Field(default=16, ge=1)  # state per channel of the selective scan
    d_conv: int = Field(default=4, ge=1)  # taps of the causal depthwise convolution
    expand: int = Field(default=2, ge=1)  # inner width = expand × d_model
    dt_rank: int | None = Field(default=None, ge=1)  # rank of the step-size path; None = d_model/16


class GatedDeltaNetBaselineConfig(_StrictModel):
    """``baseline.gated_deltanet.*``: Gated DeltaNet (Yang, Kautz and Hatamizadeh, 2024), the
    fast-weight associative-memory control (:mod:`hsn.baselines.gated_deltanet`,
    ``docs/gated_deltanet_baseline.md``). Its module needs the kernels of flash-linear-attention
    (``fla-core``), which are not a dependency of this package.

    Defaults are a ≈2M-parameter setting for the reference data: 1,932,584 parameters as measured
    by ``GatedDeltaNetBaseline.param_report``. The reference keeps ``num_heads × head_dim`` at
    three quarters of ``d_model`` and ``expand_v`` at 2.
    """

    d_model: int = Field(default=176, ge=1)  # residual width
    n_layers: int = Field(default=4, ge=1)  # blocks of [Gated DeltaNet mixer, gated MLP]
    num_heads: int = Field(default=3, ge=1)  # heads, each with a memory of its own
    head_dim: int = Field(default=44, ge=1)  # key and query width of a head
    expand_v: int = Field(default=2, ge=1)  # value width of a head = expand_v × head_dim
    d_conv: int = Field(default=4, ge=1)  # taps of the causal depthwise convolution on q, k, v
    mlp_hidden: int | None = Field(default=None, ge=1)  # None = the reference's rule (below)
    norm_eps: float = Field(default=1e-6, gt=0.0)  # every RMS norm of the model

    def mlp_width(self) -> int:
        """The gated MLP's hidden width: ``mlp_hidden``, or the reference's rule for a hidden
        ratio of 4 (two thirds of ``4 × d_model``, rounded up to a multiple of 256)."""
        if self.mlp_hidden is not None:
            return self.mlp_hidden
        return 256 * ((int(self.d_model * 4 * 2 / 3) + 255) // 256)


class BaselineConfig(_StrictModel):
    """``baseline.*``: sizes of the P0.5 baselines (``model_name`` selects which one runs)."""

    gru: GRUBaselineConfig = GRUBaselineConfig()
    transformer: TransformerBaselineConfig = TransformerBaselineConfig()
    selective_ssm: SelectiveSSMBaselineConfig = SelectiveSSMBaselineConfig()
    gated_deltanet: GatedDeltaNetBaselineConfig = GatedDeltaNetBaselineConfig()
    # The HSN's fixed byte codes (amendment A5, ``model.key_address``) as a baseline input: the
    # codes of the current and of the previous byte, frozen, through one learned projection
    # (:mod:`hsn.baselines.address`). Opt-in; a control for how much of the HSN's score on keys it
    # never trained on comes from that fixed code. ``address_dim`` 64 is the recipe's ``model.d``,
    # which with the same seed gives the HSN's own code table.
    address_input: bool = False
    address_dim: int = Field(default=64, ge=1)


# --------------------------------------------------------------------------------------------------
# eval.*  (not in Appendix A; opt-in evaluation reports)
# --------------------------------------------------------------------------------------------------

_SET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")


class DistanceSetConfig(_StrictModel):
    """One more dev set that ``eval.by_distance`` scores at the end of a run (for example
    recall distances the run did not train on: ``data/synthetic_far/manifest.json``). Always the
    manifest's ``dev`` split."""

    name: str  # the set's key in the report; "dev" is the run's own dev set
    manifest: Path  # split manifest (CWD-relative, as data.manifest)
    tasks: list[str] = []  # empty = every task of the manifest
    variants: list[Variant] = []  # empty = every variant of the manifest

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _SET_NAME_RE.match(value) or value == "dev":
            raise ValueError(
                f"eval.by_distance.sets: name {value!r} must be letters, digits and '_' and not "
                "'dev' (the run's own dev set)"
            )
        return value


class ByDistanceConfig(_StrictModel):
    """``eval.by_distance`` (opt-in, 18 Nov 2026; ``docs/distance_eval.md``): score by distance.

    Evaluation-only, so never part of the configuration hash or an arm id, on or off
    (:data:`HASH_EXCLUDED`). Off (default): nothing runs. On: when
    training ends, the run's dev set and every set of ``sets`` take one more evaluation pass
    each (the cost of one of the run's evaluations per set, plus host-side tables), and the
    bucket tables go to the run record as ``by_distance`` (:mod:`hsn.eval.distance`): accuracy
    by recall distance, query slot, answer kind and fact position on the synthetic tasks; bits
    per letter of repeated names and content words by the distance of the previous mention on
    text. Evaluation only: training, the model and every existing metric are unchanged.
    """

    enabled: bool = False
    # also at every evaluation of the run (the dev set only; each evaluation entry gains
    # ``by_distance``): the pass is the evaluation itself, the cost its per-position copies
    every_eval: bool = False
    # the first max_docs documents of every task/variant group of a set (None: all of them)
    max_docs: int | None = Field(default=None, ge=1)
    sets: list[DistanceSetConfig] = []

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.enabled and (self.every_eval or self.max_docs is not None or self.sets):
            raise ValueError(
                "eval.by_distance: every_eval, max_docs and sets are read only with "
                "eval.by_distance.enabled=true"
            )
        names = [entry.name for entry in self.sets]
        if len(set(names)) != len(names):
            raise ValueError(f"eval.by_distance.sets: names must differ, got {names}")
        return self


class EvalConfig(_StrictModel):
    """``eval.*``: opt-in evaluation reports. Nothing here changes training or a metric."""

    by_distance: ByDistanceConfig = ByDistanceConfig()


# --------------------------------------------------------------------------------------------------
# Appendix A.5  hardware profile file
# --------------------------------------------------------------------------------------------------


class RecipeConfig(_StrictModel):
    """``hardware.recipe``: the training recipe recommended by ``hsn plan`` (P4.3)."""

    batch: int = Field(default=4, ge=1)
    micro_batch: int = Field(default=4, ge=1)
    unroll: int = Field(default=256, ge=1)
    activation_checkpoint: ActivationCheckpoint = "none"


class HardwareConfig(_StrictModel):
    """Appendix A.5: one ``configs/hardware/<profile>.yaml`` per profile (values: Appendix E)."""

    name: Profile
    device: Device
    autocast_dtype: AutocastDtype  # per §3.7
    master_dtype: MasterDtype = "fp32"
    vram_bytes: int = Field(ge=0)  # nominal device memory; 0 = host RAM only (measured separately)
    vram_cap_fraction: float = Field(default=1.0, gt=0.0, le=1.0)  # simulated cap for tests
    unified_memory: bool
    pinned_memory: bool
    compile_mode: CompileMode = "none"
    window: WindowMode = "autograd"  # P2.10: autograd | split | fused (hsn.train.split)
    # P2.10: the split window's forward sweep runs a twin of the model with its autocast weights
    # cast once per window (hsn.train.compile.SweepTwin; the values of eager autocast). False runs
    # the model's own compiled blocks, which cast at every position and whose fused arithmetic
    # rounds as the autograd window's does: about 11 ms per step slower, kept to compare the two.
    sweep_twin: bool = True
    # Opt-in (14 Nov 2026): record compiled CUDA graphs with an index for PyTorch's alias check
    # (hsn.train.compile.install_graph_alias_index). torch 2.15 checks every output of a newly
    # recorded graph against every live output of the earlier graphs of the window by walking
    # them all, which is quadratic in the number of tensors a training block returns: minutes
    # at the start of every compiled autograd window and no end in useful time for larger
    # graphs. The index gives the same answers by dictionary lookup. Bookkeeping only: no
    # tensor value changes. false (default): PyTorch as it is.
    graph_alias_index: bool = False
    # Opt-in (14 Nov 2026): compile the windows of a baseline (BASELINE_COMPILE_MODEL_NAMES)
    # with torch.compile, for a like-for-like step time against the HSN's compiled window
    # (hsn.train.baseline_compile, docs/baseline_compile.md). The value is the torch.compile
    # mode. compile_mode above keeps its meaning (the HSN's window; the generic trainer ignores
    # it). none (default): the baselines train eager, as before the key.
    baseline_compile: BaselineCompileMode = "none"
    # Opt-in (17 Nov 2026, docs/word_event_speed.md): how the compiled autograd window's sparse
    # round takes its matrix products. separate (default): as before. merged: fewer and smaller
    # products for the same dot products: a (cell, unit) pair is multiplied with its own unit's
    # weights only (UnitBank.forward_static_segments; separate runs every unit on every pair
    # and gathers one), the gate's linear rides in the unit bank's first product and W_out is
    # folded into its second, and P and S share one product per layer. Equal to rounding (other
    # matmul shapes), not bit for bit. Needs hardware.compile_mode and model.routing=topk.
    round_products: RoundProducts = "separate"
    # Opt-in (18 Nov 2026, docs/perbyte_speed.md): the dtype in which the sparse round's
    # messages accumulate the gradients of their two gathers: the edge weights (one row per
    # selected cell) and V h (one row per source of a selected cell). autocast (default): as
    # before, in the autocast dtype (bf16 on the cards), where a compiled window runs both
    # accumulations outside its fused kernels (an index_put with a sort and a scatter-add: 39 µs
    # at every position on the RTX 3060). state: in the state's dtype (fp32 under bf16
    # autocast), where they fuse. The forward values are the same bit for bit and without
    # autocast the two are one computation; under autocast the two gradients are summed in
    # fp32 instead of bf16 (equal to rounding, not bit for bit). Needs the memory's cells
    # and a routed round on the autograd window.
    message_gradients: MessageGradients = "autocast"
    # Opt-in (21 Nov 2026, docs/wev_fused_event.md): how a training window of the event loop
    # (model.write_events) runs its event slots. compiled (default): the compiled autograd
    # window's blocks, as before. fused: the slots that hold an event run as one fused block
    # (hsn.train.event_fused): a forward sweep of CUDA kernels without autograd, one autograd
    # node, the state's reverse sweep and the parameters' backward by hand. Evaluation, a soft
    # warm-up's steps and a statistics step's term passes stay on the compiled window. The
    # same equations, rounded differently (as any other compile of the window). CUDA only,
    # and only the word-event recipe's round (event_kernel_scope_error names what is refused).
    event_kernel: EventKernel = "compiled"
    # Opt-in (25 Nov 2026, docs/wcells_speed.md): how a training window of an HSN-T with its
    # memory runs the carried reader. none (default): eager, as before. default: the reader's
    # read (hsn.model.reader.Reader.read: four blocks over the window and the carried keys) as
    # one torch.compile graph in inductor's default mode, its backward compiled with it; no
    # CUDA graphs, so train.grad_accum and train.tbptt_windows stay what they are. Evaluation
    # keeps the eager reader. The same equations, rounded differently (fused kernels). Needs
    # a compiled window (reader_compile_scope_error names what is refused).
    reader_compile: ReaderCompile = "none"
    nvcc_arch: list[str] = []  # e.g. [sm_86], [sm_121]
    power_meter: PowerMeter
    recipe: RecipeConfig = RecipeConfig()
    stream: dict[
        str, Any
    ] = {}  # profile-level overrides of stream.* (validated as a partial StreamConfig)

    @field_validator("stream")
    @classmethod
    def _check_stream_overrides(cls, value: dict[str, Any]) -> dict[str, Any]:
        validated = StreamConfig.model_validate(value)  # rejects unknown keys, coerces values
        return {key: getattr(validated, key) for key in value}

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.device == "cuda" and not self.nvcc_arch:
            raise ValueError("hardware.nvcc_arch must list at least one target when device=cuda")
        if self.device != "cuda" and self.nvcc_arch:
            raise ValueError(f"hardware.nvcc_arch={self.nvcc_arch} is only valid for device=cuda")
        return self


# --------------------------------------------------------------------------------------------------
# Appendix A.6  run level
# --------------------------------------------------------------------------------------------------


class RunConfig(_StrictModel):
    """The whole experiment configuration: one YAML file plus the referenced hardware profile."""

    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()
    replay: ReplayConfig = ReplayConfig()
    fast: FastConfig = FastConfig()
    growth: GrowthConfig = GrowthConfig()
    san: SanConfig = SanConfig()
    stream: StreamConfig = StreamConfig()
    serve: ServeConfig = ServeConfig()
    baseline: BaselineConfig = BaselineConfig()  # P0.5 baseline sizes (not in Appendix A)
    eval: EvalConfig = EvalConfig()  # opt-in evaluation reports; never hashed (HASH_EXCLUDED)
    hardware: HardwareConfig  # resolved from `profile` by load_config, or given inline
    run_id: str = "default"
    seed: int = Field(default=0, ge=0)
    notes: str = ""
    profile: Profile = "cpu"  # name of the hardware profile
    model_name: ModelName = "hsn"

    # --- P2.6: the optimiser default follows the routing ---
    @model_validator(mode="before")
    @classmethod
    def _default_optimizer_by_routing(cls, data: Any) -> Any:
        """``train.optimizer`` left unset resolves to ``lazy_adamw`` when ``model.routing`` is a
        selection mode; dense data is returned untouched (the field default ``adamw`` applies),
        and so is HSN-T without its memory (``model.memory = false``: no unit bank); an explicit
        value is always kept."""
        if not isinstance(data, dict):
            return data
        train = data.get("train")
        if train is not None and not isinstance(train, dict):
            return data  # a TrainConfig instance, or a type error for the field to report
        if train is not None and "optimizer" in train:
            return data
        model = data.get("model")
        if isinstance(model, dict):
            routing, memory = model.get("routing", "dense"), model.get("memory", True)
        else:
            routing, memory = getattr(model, "routing", "dense"), getattr(model, "memory", True)
        if routing == "dense" or memory is False:  # HSN-T without memory has no unit bank
            return data
        return {**data, "train": {**(train or {}), "optimizer": "lazy_adamw"}}

    # --- end P2.6 ---

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.profile != self.hardware.name:
            raise ValueError(
                f"profile={self.profile!r} does not match hardware.name={self.hardware.name!r}"
            )
        if not _RUN_ID_RE.match(self.run_id):
            raise ValueError(
                f"run_id={self.run_id!r} must match {_RUN_ID_RE.pattern} (it names a directory)"
            )
        # --- train.tbptt_windows (docs/tbptt_windows.md): where a gradient segment is defined ---
        if self.train.tbptt_windows > 1:
            reason = tbptt_windows_scope_error(self)
            if reason is not None:
                raise ValueError(
                    f"train.tbptt_windows={self.train.tbptt_windows} is not available for this "
                    f"configuration: {reason}"
                )
        # --- P2.10: the split window is only defined inside its scope ---
        if self.hardware.window != "autograd":
            reason = split_window_scope_error(self)
            if reason is not None:
                raise ValueError(
                    f"hardware.window={self.hardware.window!r} is not available for this "
                    f"configuration: {reason}"
                )
        if self.hardware.round_products != "separate":
            reason = round_products_scope_error(self)
            if reason is not None:
                raise ValueError(
                    f"hardware.round_products={self.hardware.round_products} is not available "
                    f"for this configuration: {reason}"
                )
        if self.hardware.message_gradients != "autocast":
            reason = message_gradients_scope_error(self)
            if reason is not None:
                raise ValueError(
                    f"hardware.message_gradients={self.hardware.message_gradients} is not "
                    f"available for this configuration: {reason}"
                )
        if self.hardware.event_kernel != "compiled":
            reason = event_kernel_scope_error(self)
            if reason is not None:
                raise ValueError(
                    f"hardware.event_kernel={self.hardware.event_kernel} is not available for "
                    f"this configuration: {reason}"
                )
        if self.hardware.reader_compile != "none":
            reason = reader_compile_scope_error(self)
            if reason is not None:
                raise ValueError(
                    f"hardware.reader_compile={self.hardware.reader_compile} is not available "
                    f"for this configuration: {reason}"
                )
        if self.baseline.address_input and self.model_name in HSN_MODEL_NAMES:
            raise ValueError(
                "baseline.address_input is an input of the baselines; the HSN's own address "
                "features are model.key_address"
            )
        transformer = self.baseline.transformer
        if (transformer.position != "learned" or transformer.carry) and (
            self.model_name != "transformer"
        ):
            raise ValueError(
                "baseline.transformer.position and baseline.transformer.carry belong to the "
                f"Transformer baseline (model_name: transformer); model_name={self.model_name!r} "
                "does not read them: leave them at learned and 0"
            )
        memory_off = self.model_name == "hsn_t" and not self.model.memory
        if (
            self.hardware.baseline_compile != "none"
            and self.model_name not in BASELINE_COMPILE_MODEL_NAMES
            and not memory_off
        ):
            raise ValueError(
                f"hardware.baseline_compile={self.hardware.baseline_compile!r} compiles the "
                f"windows of a baseline ({', '.join(BASELINE_COMPILE_MODEL_NAMES)}, or hsn_t "
                f"with model.memory=false), not of model_name={self.model_name!r}: "
                + (
                    "the HSN's own compiled window is hardware.compile_mode"
                    if self.model_name in HSN_MODEL_NAMES
                    else "its delta-rule kernels are flash-linear-attention's own (Triton), "
                    "which torch.compile does not trace: it runs eager with them "
                    "(docs/gated_deltanet_baseline.md)"
                    if self.model_name == "gated_deltanet"
                    else "it is outside the compiled scope (hsn.train.baseline_compile)"
                )
            )
        # --- HSN-T: the reader is what separates the two families built on the HSN's cells ---
        if self.model.reader != "none" and self.model_name not in ("hsn_t", "reader"):
            raise ValueError(
                f"model.reader={self.model.reader!r} belongs to the HSN-T family (model_name: "
                f"hsn_t; the reader alone is model_name: reader), got model_name="
                f"{self.model_name!r}: the HSN has no sequence attention"
            )
        if self.model_name == "hsn_t" and self.model.reader == "none":
            raise ValueError(
                "model_name=hsn_t is the HSN's memory core behind a reader: set "
                "model.reader=transformer (without one the model is the HSN, model_name: hsn)"
            )
        if (
            self.model_name == "hsn_t"
            and self.model.address_ngram > 1
            and self.model.address_history != "ngram"
        ):
            # adopted 14 Nov 2026 (docs/amendments/A9_ngram_address.md): one carried byte loses
            # recall of a fact whose value opens a window; the n bytes carried do not
            raise ValueError(
                f"model_name=hsn_t with model.address_ngram={self.model.address_ngram} needs "
                "model.address_history=ngram: HSN-T carries the address bytes across windows"
            )
        if self.model_name == "hsn_t" and not self.model.selected_readout:
            raise ValueError(
                "model.reader (HSN-T) requires model.selected_readout=true: the decoder reads "
                "[q; u; r; c]"
            )
        if self.model_name == "reader" and self.model.reader == "none":
            raise ValueError(
                "model_name=reader is the HSN-T reader alone with a next-byte head: set "
                "model.reader=transformer and the reader_* keys of the reader it stands for"
            )
        if self.model.cell_attention_heads and self.model_name != "hsn_t":
            raise ValueError(
                f"model.cell_attention_heads={self.model.cell_attention_heads} is HSN-T's "
                f"attention read of the cells; model_name={self.model_name!r} has no cells to "
                "read: leave it at 0"
            )
        if self.model_name == "hsn_t" and self.model.memory and self.model.reader_carry:
            # docs/amendments/reader_carry_memory.md (17 Nov 2026, opt-in): the reader's cache
            # is carried beside the cells' state, with the address carry
            carry = f"model.reader_carry={self.model.reader_carry} with the memory on"
            if not self.model.key_address:
                raise ValueError(
                    f"{carry}: the reader's cache is handed from window to window with the "
                    "address carry (prev_tokens, address_history), which only a model with "
                    "model.key_address=true has; set it (the HSN-T memory recipes do)"
                )
            if self.model.reader_top_words:
                raise ValueError(
                    f"{carry}: model.reader_top_words={self.model.reader_top_words} (the top "
                    "block's word slots) is built for HSN-T without its memory only; leave it "
                    "at 0"
                )
            if self.model.address_gate_input == "reader_prev":
                raise ValueError(
                    f"{carry}: model.address_gate_input=reader_prev reads c_(t-1), which at a "
                    "window's first column is zero, not the carried reader's output of the "
                    "window before; that case is not built. Use address_gate_input=summary"
                )
            if self.train.lambda_u > 0.0:
                raise ValueError(
                    f"{carry}: train.lambda_u > 0 (the counterfactual probes) replays windows "
                    "with A5's bytes alone and would read them without the reader's cache; set "
                    "train.lambda_u=0"
                )
        if self.model.reader_mask == "causal" and not self.data.align_docs:
            # docs/reader_causal_flash.md: the causal mask is the document mask only where no
            # window has a reset after column 0, which data.align_docs guarantees (StreamLoader
            # starts a document at a window boundary only). train.reach_dropout gives some rows
            # a span mask, so reach_dropout_scope_error refuses it with reader_mask=causal.
            raise ValueError(
                "model.reader_mask=causal needs data.align_docs=true: without it a document can "
                "start inside a window, where the reader's document mask is not the causal mask"
            )
        if (
            self.model.reader_position == "learned"
            and self.train.unroll > self.model.reader_positions
        ):
            raise ValueError(
                f"model.reader_position=learned: the table has model.reader_positions="
                f"{self.model.reader_positions} rows and a window has train.unroll="
                f"{self.train.unroll} positions; raise model.reader_positions"
            )
        if self.model.write_events != "byte":
            key = f"model.write_events={self.model.write_events}"
            if self.model_name != "hsn_t":
                raise ValueError(
                    f"{key} is HSN-T's event loop; model_name={self.model_name!r} has no "
                    "memory behind a reader: leave it at byte"
                )
            refused = write_events_refusals(self)
            if refused:
                raise ValueError(
                    f"{key}: the memory's records are per event slot, not per byte, and "
                    "these settings read them per byte: " + "; ".join(refused)
                )
        if self.model.word_cells != "off" and self.model_name != "hsn_t":
            raise ValueError(
                f"model.word_cells={self.model.word_cells} (docs/amendments/word_cells.md) is "
                f"built for HSN-T with its memory (model_name: hsn_t); model_name="
                f"{self.model_name!r} has no keyed cells: leave it off"
            )
        if not self.model.memory:
            if self.model_name != "hsn_t":
                raise ValueError(
                    "model.memory=false is HSN-T without its memory (docs/hsn_t_no_memory.md); "
                    f"model_name={self.model_name!r} has no such switch: leave it at true"
                )
            refused = memory_off_refusals(self)
            if refused:
                raise ValueError(
                    "model.memory=false: the model has no cells, router, predictor or summary "
                    "and the generic trainer trains it on the next-byte loss alone, so these "
                    "settings could not act: " + "; ".join(refused)
                )
        if self.train.reach_dropout > 0.0:  # docs/reach_dropout.md
            reason = reach_dropout_scope_error(self)
            if reason is not None:
                raise ValueError(f"train.reach_dropout={self.train.reach_dropout}: {reason}")
        # --- end HSN-T ---
        if self.train.host_sync != "per_step" or self.train.fused_adamw:
            refused = host_sync_refusals(self)
            if refused:
                raise ValueError(
                    "train.host_sync / train.fused_adamw (docs/trainer_host_sync.md): "
                    + "; ".join(refused)
                )
        # --- the byte-content options (docs/key_content.md) are built into the HSN's window ---
        content = [
            f"{key}={value}"
            for key, value, on in (
                ("train.content_dropout", self.train.content_dropout, self.train.content_dropout),
                (
                    "train.content_dropout_target",
                    self.train.content_dropout_target,
                    self.train.content_dropout_target != "zero",
                ),
                ("model.zero_unseen_bytes", "true", self.model.zero_unseen_bytes),
                (
                    "model.unseen_bytes_as",
                    self.model.unseen_bytes_as,
                    self.model.unseen_bytes_as != "own",
                ),
            )
            if on
        ]
        if content:
            if self.model_name not in HSN_MODEL_NAMES or not self.model.memory:
                raise ValueError(
                    f"{', '.join(content)}: the byte-content options act where the HSN's window "
                    "reads a byte's content (the inputs of its encoder E and of HSN-T's reader) "
                    "and are built into its window trainer, which draws the positions and marks "
                    f"the bytes; model_name={self.model_name!r}"
                    + ("" if self.model.memory else " with model.memory=false")
                    + " is trained by the generic trainer: leave them at their defaults"
                )
            if self.hardware.window == "fused":
                raise ValueError(
                    f"{', '.join(content)} with hardware.window=fused is untested (the fused "
                    "sweep runs on the card only); use hardware.window=split or autograd"
                )
        if self.train.content_dropout_target == "unknown" and self.train.content_dropout == 0.0:
            raise ValueError(
                "train.content_dropout_target=unknown names what a dropped position reads, and "
                "with train.content_dropout=0.0 no position is dropped: the learned unknown "
                "rows would never be trained. Set train.content_dropout > 0"
            )
        if (
            self.model.unseen_bytes_as == "unknown"
            and self.train.content_dropout_target != "unknown"
        ):
            raise ValueError(
                "model.unseen_bytes_as=unknown reads the learned unknown rows, which only "
                "train.content_dropout_target=unknown builds and trains (at the dropped "
                "positions); got train.content_dropout_target="
                f"{self.train.content_dropout_target!r}"
            )
        if self.train.content_dropout > 0.0 and self.train.lambda_u > 0.0:
            raise ValueError(
                f"train.content_dropout={self.train.content_dropout} with train.lambda_u > 0 is "
                "untested: the counterfactual probes replay parts of a window, whose positions "
                "would be drawn anew"
            )
        if self.train.content_dropout > 0.0 and self.train.tbptt_windows > 1:
            raise ValueError(
                f"train.content_dropout={self.train.content_dropout} with train.tbptt_windows="
                f"{self.train.tbptt_windows}: the positions are drawn once per optimiser step "
                "(from the run seed and the step), so every window of a gradient segment would "
                "drop the same columns, and the segment's one backward pass would read a mask "
                "that repeats every train.unroll positions instead of independent positions "
                "(docs/key_content.md); leave train.tbptt_windows at 1"
            )
        # --- end byte-content options ---
        # --- P1.13: the cell group and the candidate norm act on the HSN cell only ---
        if self.model_name not in HSN_MODEL_NAMES:
            ignored = []
            if self.train.router_lr_mult != 1.0 or self.train.readout_lr_mult != 1.0:
                raise ValueError("train.router_lr_mult and train.readout_lr_mult are HSN-only")
            if self.model.key_address or self.model.selected_readout:
                raise ValueError(
                    "model.key_address and model.selected_readout are HSN-only A5 features"
                )
            if self.model.fast_cells or self.model.fast_readout:
                raise ValueError("model.fast_cells and model.fast_readout (A8) are HSN-only")
            if self.model.cell_units != "routed":
                raise ValueError("model.cell_units is HSN-only")
            if self.model.write_gate or self.train.lambda_w > 0.0:
                raise ValueError("model.write_gate and train.lambda_w (A10) are HSN-only")
            if self.train.feedback_detach:
                raise ValueError("train.feedback_detach (A6) is HSN-only")
            if self.train.unit_credit != "softmax":
                raise ValueError("train.unit_credit is HSN-only")
            if self.train.ste_scope != "selected":
                raise ValueError("train.ste_scope is HSN-only")
            if self.train.route_guard.enabled:
                raise ValueError("train.route_guard (A6) is HSN-only")
            if self.train.state_grad_clip is not None or self.train.state_grad_ratio is not None:
                raise ValueError(
                    "train.state_grad_clip and train.state_grad_ratio (A6) are HSN-only"
                )
            if self.model.ablate_shared_u:
                raise ValueError(
                    "model.ablate_shared_u removes u from the HSN cell's input, but "
                    f"model_name={self.model_name!r} has no such cell; leave it at false"
                )
            if self.train.cell_lr_mult != 1.0:
                ignored.append(f"train.cell_lr_mult={self.train.cell_lr_mult}")
            if self.train.cell_weight_decay is not None:
                ignored.append(f"train.cell_weight_decay={self.train.cell_weight_decay}")
            if self.model.cand_norm != "none":
                ignored.append(f"model.cand_norm={self.model.cand_norm}")
            if ignored:
                raise ValueError(
                    f"{', '.join(ignored)} act on the HSN cell (P1.13), but "
                    f"model_name={self.model_name!r} has none; leave them at their defaults"
                )
        # --- end P1.13 ---
        # --- P2.2: routing controls that would be silently ignored are refused ---
        routing, train = self.model.routing, self.train
        if routing in ("dense", "random", "fixed") and train.router_lr_mult != 1.0:
            raise ValueError(
                "train.router_lr_mult requires learned routing (topk or greedy_budget)"
            )
        if routing in ("dense", "random", "fixed") and train.route_guard.enabled:
            raise ValueError("train.route_guard requires learned routing (topk or greedy_budget)")
        if train.address_gate_hold_step is not None and not self.model.address_gate:
            raise ValueError(
                "train.address_gate_hold_step holds the weights of model.address_gate (A12); "
                "set model.address_gate=true or leave it at null"
            )
        explores = train.epsilon_start > 0.0 or train.epsilon_end > 0.0
        # --- Amendment A8: the fast group is a rule of the scored hard/soft selection only ---
        if train.lambda_w > 0.0 and not self.model.write_gate:
            raise ValueError(
                f"train.lambda_w={train.lambda_w} (A10) requires model.write_gate=true"
            )
        if self.model.write_gate and train.gate_mode == "reinforce":
            raise ValueError(
                "model.write_gate (A10) is not defined for train.gate_mode=reinforce (the write "
                "decision trains through the straight-through mask)"
            )
        if self.model.write_gate and train.lambda_u > 0.0:
            raise ValueError(
                "model.write_gate (A10) with train.lambda_u > 0 is untested: the counterfactual "
                "probes edit a selection without its write mask"
            )
        if self.model.fast_cells and train.gate_mode == "reinforce":
            raise ValueError(
                "model.fast_cells (A8) is not defined for train.gate_mode=reinforce (the sampled "
                "order has no reserved slots)"
            )
        if self.model.fast_cells and train.lambda_u > 0.0:
            raise ValueError(
                "model.fast_cells (A8) with train.lambda_u > 0 is untested: the counterfactual "
                "probes swap slots without regard to the reserved ones"
            )
        if train.gate_mode == "reinforce" and routing != "topk":
            raise ValueError(
                f"train.gate_mode=reinforce samples cells by Gumbel-top-k and needs "
                f"model.routing=topk, got model.routing={routing!r}"
            )
        if routing == "dense" and (explores or train.p_dense > 0.0):
            raise ValueError(
                "model.routing=dense has no selection to explore or fall back from; set "
                "train.epsilon_start / train.epsilon_end / train.p_dense to 0 or choose a sparse "
                "routing"
            )
        if routing in ("random", "fixed") and explores:
            raise ValueError(
                f"model.routing={routing!r} is a control and takes no exploration; set "
                "train.epsilon_start and train.epsilon_end to 0"
            )
        # --- end P2.2 ---
        # --- P2.4: an auxiliary term that could not act is refused ---
        aux = train.aux_enabled
        needs_selection = [name for name in ("cost", "balance") if name in aux]
        if routing == "dense" and needs_selection:
            raise ValueError(
                f"train.aux_enabled={aux}: {needs_selection} penalise a selection (cost: the "
                "executed cost, balance: the routed assignments) but model.routing=dense makes "
                "none; choose a sparse routing or drop the term"
            )
        if "graph" in aux:
            model = self.model
            if model.edge_norm != "sigmoid":
                raise ValueError(
                    f"train.aux_enabled names 'graph' but model.edge_norm={model.edge_norm!r}: "
                    "under softmax Σ|a_ij| is the constant number of non-empty rows and carries "
                    "no gradient; set model.edge_norm=sigmoid"
                )
            if model.in_degree + model.random_edges == 0:
                raise ValueError(
                    "train.aux_enabled names 'graph' but model.in_degree + model.random_edges = 0 "
                    "gives an edgeless graph with nothing to shrink; drop the term"
                )
        # --- end P2.4 ---
        # --- P2.3: counterfactual utility (on when train.lambda_u > 0) that could not act ---
        if train.lambda_u < 0.0:
            raise ValueError(f"train.lambda_u must be >= 0, got {train.lambda_u}")
        if train.lambda_u > 0.0:
            if routing == "dense":
                raise ValueError(
                    "train.lambda_u > 0 regresses the scorer onto counterfactual probes of a "
                    "selection, but model.routing=dense makes none; choose a sparse routing or set "
                    "train.lambda_u to 0"
                )
            if train.probe_fraction == 0.0:
                raise ValueError(
                    "train.lambda_u > 0 but train.probe_fraction = 0: no window would be "
                    "probed and the utility term would silently stay zero"
                )
            if train.probe_horizon is not None and train.probe_horizon > train.unroll:
                raise ValueError(
                    f"train.probe_horizon={train.probe_horizon} exceeds the window "
                    f"train.unroll={train.unroll}; a probe's horizon lies inside its window"
                )
            if routing in ("topk", "greedy_budget") and train.gate_mode == "soft":
                raise ValueError(
                    f"train.lambda_u > 0 with train.gate_mode=soft: model.routing={routing!r} "
                    "would execute soft gates for the whole run, which have no hard "
                    "counterfactual, so no probe would ever run; use ste or reinforce (a soft "
                    "warm-up through train.soft_until_step is fine)"
                )
        # --- end P2.3 ---
        return self


# --------------------------------------------------------------------------------------------------
# Loading, profiles and dotted overrides
# --------------------------------------------------------------------------------------------------


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level is a mapping (an empty file is an empty mapping)."""
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: top level must be a mapping, got {type(loaded).__name__}")
    return loaded


def profile_path(name: str) -> Path:
    """Path of the hardware profile file for ``name``; raises for unknown or missing profiles."""
    if name not in PROFILES:
        raise ValueError(f"unknown hardware profile {name!r}; known profiles: {list(PROFILES)}")
    path = HARDWARE_PROFILE_DIR / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"hardware profile {name!r} has no file at {path}")
    return path


def load_hardware_profile(name: str) -> HardwareConfig:
    """Load and validate ``configs/hardware/<name>.yaml``."""
    path = profile_path(name)
    try:
        return HardwareConfig.model_validate(_read_yaml_mapping(path))
    except ValidationError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _parse_override(item: str) -> tuple[list[str], str]:
    """Split ``"a.b.c=value"`` into ``(["a", "b", "c"], "value")``."""
    key, sep, value = item.partition("=")
    key = key.strip()
    if not sep or not key:
        raise ValueError(f"override {item!r} is not of the form key=value")
    parts = key.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"override key {key!r} is not a dotted path of identifiers")
    return parts, value


def _unwrap_optional(annotation: Any) -> Any:
    """``X | None`` -> ``X``; anything else unchanged."""
    if get_origin(annotation) in (types.UnionType, Union):
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(members) == 1:
            return members[0]
    return annotation


def _takes_raw_string(annotation: Any) -> bool:
    """Fields whose override text is taken verbatim instead of being parsed as YAML."""
    if annotation is str or annotation is Path:
        return True
    if get_origin(annotation) is Literal:
        return all(isinstance(arg, str) for arg in get_args(annotation))
    return False


def _yaml_scalar(text: str) -> Any:
    """Parse override text as a YAML value; unparseable text stays a string."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def _child_mapping(node: dict[str, Any], key: str, dotted: str) -> dict[str, Any]:
    child = node.get(key)
    if child is None:
        child = node[key] = {}
    elif not isinstance(child, dict):
        raise ValueError(f"config key {dotted!r} is not a mapping; cannot set a sub-key of it")
    return child


def _apply_override(raw: dict[str, Any], parts: Sequence[str], value: str) -> None:
    """Set ``raw[parts[0]]...[parts[-1]]`` from command-line text, typed by the schema."""
    schema: type[BaseModel] | None = RunConfig  # schema node for `node`; None inside a dict field
    node = raw
    for depth, part in enumerate(parts):
        dotted = ".".join(parts[: depth + 1])
        last = depth == len(parts) - 1
        if schema is None:  # inside a dict-typed field: remaining parts are dict keys
            if last:
                node[part] = _yaml_scalar(value)
                return
            node = _child_mapping(node, part, dotted)
            continue
        field = schema.model_fields.get(part)
        if field is None:
            raise ValueError(f"unknown config key {dotted!r}")
        annotation = _unwrap_optional(field.annotation)
        if last:
            node[part] = value if _takes_raw_string(annotation) else _yaml_scalar(value)
            return
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            node = _child_mapping(node, part, dotted)
            schema = annotation
        elif get_origin(annotation) is dict:
            node = _child_mapping(node, part, dotted)
            schema = None
        else:
            raise ValueError(f"config key {dotted!r} has no sub-keys")


def _resolve_hardware(raw: dict[str, Any], config_path: Path) -> dict[str, Any]:
    """The raw hardware mapping: inline, a path relative to the config file, or the profile."""
    spec = raw.get("hardware")
    if spec is None:
        profile = raw.get("profile", RunConfig.model_fields["profile"].default)
        if not isinstance(profile, str):
            raise ValueError(f"{config_path}: profile must be a string, got {profile!r}")
        return _read_yaml_mapping(profile_path(profile))
    if isinstance(spec, str):
        path = Path(spec)
        if not path.is_absolute():
            path = config_path.parent / path
        return _read_yaml_mapping(path)
    if isinstance(spec, dict):
        return spec
    raise ValueError(
        f"{config_path}: hardware must be a mapping or a path, got {type(spec).__name__}"
    )


#: Keys of an experiment that was dropped and whose code is not in this tree, each with the value
#: that meant "off". A resolved configuration written by a tree that carried them holds them at
#: that value; it is the same run without them (they were left out of the configuration hash at
#: their defaults), so :func:`load_config` removes them from the file's content. Any other value
#: needs the tree that had the code and is refused. Empty at present: amendment A10's three keys
#: (``model.write_gate``, ``model.write_init``, ``train.lambda_w``), retired on 13 Nov 2026, are
#: schema keys again since 14 Nov 2026, so run folders that hold them load as they are.
RETIRED_KEYS: dict[str, tuple[Any, str]] = {}


def _drop_retired_keys(raw: dict[str, Any], path: Path) -> None:
    """Remove the :data:`RETIRED_KEYS` that ``raw`` (a configuration file's content) holds at
    their off value; raise for one that is switched on."""
    for dotted, (off, what) in RETIRED_KEYS.items():
        section, key = dotted.split(".")
        block = raw.get(section)
        if not isinstance(block, dict) or key not in block:
            continue
        if block[key] != off:
            raise ValueError(
                f"{path}: {dotted}={block[key]!r} belongs to {what}; its code is not in this "
                "tree (the amendment's document names the commit that has it)"
            )
        del block[key]


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> RunConfig:
    """Load and validate a run configuration.

    ``overrides`` are dotted ``key=value`` strings such as ``"model.k_select=4"``. Precedence,
    lowest first: schema defaults < hardware profile (``hardware.stream`` for ``stream.*``) < the
    YAML file < overrides. ``profile=<name>`` and ``hardware=<path>`` overrides select the profile
    before it is loaded; ``hardware.*`` overrides apply to the profile before its ``stream`` keys
    are merged.
    """
    config_path = Path(path)
    raw = _read_yaml_mapping(config_path)
    _drop_retired_keys(raw, config_path)
    parsed = [_parse_override(item) for item in overrides]

    for parts, value in parsed:
        if parts in (["profile"], ["hardware"]):
            raw[parts[0]] = value
    raw["hardware"] = _resolve_hardware(raw, config_path)
    for parts, value in parsed:
        if parts[0] == "hardware" and len(parts) > 1:
            _apply_override(raw, parts, value)

    profile_stream = raw["hardware"].get("stream") or {}
    run_stream = raw.get("stream") or {}
    if not isinstance(profile_stream, dict) or not isinstance(run_stream, dict):
        raise ValueError(f"{config_path}: stream and hardware.stream must be mappings")
    raw["stream"] = {**profile_stream, **run_stream}

    for parts, value in parsed:
        if parts in (["profile"], ["hardware"]) or parts[0] == "hardware":
            continue
        _apply_override(raw, parts, value)

    try:
        return RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"{config_path}: {exc}") from exc


# --------------------------------------------------------------------------------------------------
# Hashing and the resolved dump
# --------------------------------------------------------------------------------------------------


#: P1.16: keys left out of :func:`canonical_json` (so of :func:`config_hash`) while they hold their
#: schema default, so that adding them changed no existing configuration's hash: checkpoints and
#: divergence dumps written before them still resume and replay (``Trainer.resume`` compares
#: hashes). A configuration that sets one of them to another value hashes it as usual. Dotted paths
#: into the dump; append only (removing a key changes the hash of every configuration that sets it).
HASH_OMIT_AT_DEFAULT: tuple[str, ...] = (
    *tuple(f"train.{key}" for key in ROLLBACK_KEYS),
    "model.key_address",
    "model.selected_readout",
    "train.router_lr_mult",
    "train.readout_lr_mult",
    "train.slow_burst_factor",
    "train.slow_burst_window",
    "train.adaptive_lr",
    "train.adaptive_lr.loss_cuts",
    "train.adaptive_lr.gradient_cuts",
    "train.adaptive_lr.update_cuts",
    "train.adaptive_lr.trial_increases",
    "train.divergence_max_dumps",
    "train.divergence_healthy_every",
    "train.divergence_healthy_keep",
    "train.rollback_selection",
    "train.update_limit",
    "train.update_limit.norm_growth_limits",
    "model.decoder_shortcut_dropout",
    "train.gradient_growth",
    "train.grad_norm_precision",
    "train.feedback_detach",
    "train.state_grad_clip",
    "model.address_init",
    "train.state_grad_ratio",
    "train.weight_ema",
    "train.route_guard",
    "hardware.window",
    "hardware.sweep_twin",
    "train.unit_credit",
    "train.ste_scope",
    "baseline.selective_ssm",
    "baseline.address_input",
    "baseline.address_dim",
    "model.fast_cells",
    "model.fast_readout",
    "model.address_ngram",
    "model.fast_units",
    "train.init_from",
    "train.answer_weight",
    "model.cell_units",
    "model.scorer_position",
    "model.address_gate",
    "train.address_gate_hold_step",
    "model.address_gate_input",
    "model.write_gate",
    "model.write_init",
    "train.lambda_w",
    "hardware.graph_alias_index",
    "model.reader",
    "model.reader_width",
    "model.reader_layers",
    "model.reader_heads",
    "model.reader_span",
    "model.address_history",
    "hardware.baseline_compile",
    "model.memory",
    "model.reader_position",
    "model.reader_positions",
    "model.reader_rotary_pairs",
    "model.reader_rotary_dtype",
    "model.reader_rotary_base",
    "model.reader_carry",
    "model.reader_top_words",
    "model.cell_attention_heads",
    "model.write_events",
    "model.word_address",
    "model.word_contexts",
    "train.tbptt_windows",
    "model.reader_mask",
    "train.host_sync",
    "train.fused_adamw",
    "hardware.round_products",
    "baseline.transformer.position",
    "baseline.transformer.carry",
    "train.reach_dropout",
    "train.reach_dropout_span",
    "baseline.gated_deltanet",
    "hardware.message_gradients",
    "train.content_dropout",
    "model.zero_unseen_bytes",
    "train.content_dropout_target",
    "model.unseen_bytes_as",
    "model.reader_qk_norm",
    "hardware.event_kernel",
    "model.word_cells",
    "model.word_cells_value",
    "model.word_cells_n",
    "model.word_cells_ways",
    "model.word_cells_levels",
    "model.word_cells_min_len",
    "model.word_cells_gate_bias",
    "model.word_cells_kappa",
    "hardware.reader_compile",
    "model.reader_short_conv",
)

#: Top-level sections that never enter :func:`canonical_json`, :func:`config_hash` or an arm id
#: (:func:`hsn.experiments.spec.config_view`), whatever they hold: evaluation-only reports
#: (``eval.*``). They read a model and change nothing a run trains, so a run with a report on is
#: the same run (the same hash, the same arm, checkpoints that resume either way) as without
#: it. A key that could change a trained weight does not belong in such a section.
HASH_EXCLUDED: tuple[str, ...] = ("eval",)


#: ``model.memory = false`` (HSN-T without its memory, ``docs/hsn_t_no_memory.md``): the
#: ``train.*`` keys that act on the memory alone, each with what it acts on. A memory-off
#: configuration holds every one at its schema default (:func:`memory_off_refusals`).
MEMORY_TRAIN_KEYS: dict[str, str] = {
    "cell_lr_mult": "the cell's parameter group",
    "cell_weight_decay": "the cell's parameter group",
    "router_lr_mult": "the router's parameter group",
    "feedback_detach": "A6: the state's feedback reads",
    "state_grad_clip": "A6: the gradient into the state",
    "state_grad_ratio": "A6: the gradient into the state",
    "gate_mode": "the routed selection's gradient path",
    "soft_until_step": "the routed selection's soft warm-up",
    "unit_credit": "the routed units' credit",
    "ste_scope": "the routed cells' straight-through scope",
    "temperature_start": "the selection's temperature",
    "temperature_end": "the selection's temperature",
    "temperature_steps": "the selection's temperature",
    "epsilon_start": "the selection's exploration",
    "epsilon_end": "the selection's exploration",
    "epsilon_steps": "the selection's exploration",
    "p_dense": "the routed round's dense fallback",
    "aux_enabled": "the routing penalties",
    "address_gate_hold_step": "the address gate's weights",
    "tbptt_windows": "the carried state's gradient across windows",
    "reach_dropout": "the names the short-span rows leave to the memory",
}
#: The loss weights of ``train.*``: the generic trainer's objective has none of their terms.
LOSS_WEIGHT_KEYS: tuple[str, ...] = tuple(
    f"lambda_{term}" for term in ("p", "r", "d", "e", "c", "b", "g", "u", "ponder", "w")
)
#: The top-level modules of an HSN-T that are its memory (the others stay with the memory off).
MEMORY_MODULES: tuple[str, ...] = ("predictor", "cell", "router", "halting", "cell_read")


def memory_off_refusals(cfg: RunConfig) -> list[str]:
    """``model.memory = false``: every training setting of ``cfg`` that needs the memory, as
    ``key=value (what it acts on)``; empty when the configuration can be trained. The model is
    stateless and the generic trainer's objective is the next-byte cross-entropy alone, so a
    setting listed here would be dropped without a word."""
    train = cfg.train
    refused: list[str] = []
    for name in LOSS_WEIGHT_KEYS:
        if getattr(train, name) > 0.0:
            what = "L_pred: the predictor reads the summary" if name == "lambda_p" else "no term"
            refused.append(f"train.{name}={getattr(train, name)} ({what}; set it to 0)")
    for name, what in MEMORY_TRAIN_KEYS.items():
        if getattr(train, name) != TrainConfig.model_fields[name].default:
            refused.append(f"train.{name}={getattr(train, name)} ({what})")
    if train.route_guard.enabled:
        refused.append("train.route_guard.enabled=true (the router's units)")
    if train.optimizer == "lazy_adamw":
        refused.append("train.optimizer=lazy_adamw (the unit bank's groups; use adamw)")
    selectors = {
        f"train.update_limit.groups.{name}": group.selectors
        for name, group in train.update_limit.groups.items()
    } | {f"train.gradient_growth.groups.{k}": v for k, v in train.gradient_growth.groups.items()}
    for key, globs in selectors.items():
        lost = [glob for glob in globs if glob.split(".")[0] in MEMORY_MODULES]
        if lost:
            refused.append(f"{key} selects {lost} (parameters of the memory)")
    return refused


def write_events_refusals(cfg: RunConfig) -> list[str]:
    """``model.write_events`` other than ``byte`` (``docs/amendments/write_events.md``): the
    training settings of ``cfg`` that cannot work with event slots, each with its reason;
    empty when the configuration can be trained. In the event loop the memory's records
    (selections, logits, costs) are per event slot, and a row's unused slots are padding."""
    train = cfg.train
    refused: list[str] = []
    if train.gate_mode == "reinforce":
        refused.append(
            "train.gate_mode=reinforce (its log-probability is summed over the positions of "
            "a window; padding slots would be counted)"
        )
    if "cost" in train.aux_enabled or train.lambda_c > 0.0:
        refused.append(
            "the cost term (train.aux_enabled / train.lambda_c: a batch mean per position; "
            "padding slots would be counted)"
        )
    if train.lambda_u > 0.0:
        refused.append(
            f"train.lambda_u={train.lambda_u} (the counterfactual probes replay byte positions)"
        )
    if train.lambda_w > 0.0:
        refused.append(f"train.lambda_w={train.lambda_w} (A10's write cost, per position)")
    return refused


def round_products_scope_error(cfg: RunConfig) -> str | None:
    """Why ``cfg`` cannot run ``hardware.round_products=merged``
    (``docs/word_event_speed.md``), or ``None`` when it can. The key changes how the compiled
    autograd window's sparse round takes its matrix products; a configuration in which no
    such round runs is refused instead of ignoring the key."""
    if cfg.model_name not in HSN_MODEL_NAMES or not cfg.model.memory:
        return f"model_name={cfg.model_name!r} without the memory's cells has no sparse round"
    if cfg.hardware.compile_mode == "none":
        return (
            "hardware.compile_mode=none: the eager round groups the pairs by unit already "
            "(UnitBank.forward_selected); the key is the compiled window's"
        )
    if cfg.model.routing != "topk":
        return f"model.routing={cfg.model.routing!r}: only the routed sparse round selects pairs"
    return None


def message_gradients_scope_error(cfg: RunConfig) -> str | None:
    """Why ``cfg`` cannot run ``hardware.message_gradients=state``
    (``docs/perbyte_speed.md``), or ``None`` when it can. The key changes the dtype in which
    the sparse round's messages accumulate two gradients
    (:meth:`hsn.model.graph.CellGraph.messages_selected`); a configuration in which that
    round does not run, or runs on a window that takes the messages its own way, is refused
    instead of ignoring the key."""
    if cfg.model_name not in HSN_MODEL_NAMES or not cfg.model.memory:
        return f"model_name={cfg.model_name!r} without the memory's cells has no sparse round"
    if cfg.model.routing == "dense":
        return "model.routing=dense: the dense round gathers no messages by selection"
    if cfg.hardware.window != "autograd":
        return (
            f"hardware.window={cfg.hardware.window}: the split and fused windows take the "
            "messages in their own sweep and replay (not measured with the key)"
        )
    return None


def reader_compile_scope_error(cfg: RunConfig) -> str | None:
    """Why ``cfg`` cannot train with ``hardware.reader_compile`` set (``docs/wcells_speed.md``,
    :mod:`hsn.train.reader_compile`), or ``None`` when it can. The key compiles the carried
    reader's read of a training window of an HSN-T with its memory; what it does not cover is
    refused here with the reason, instead of training on the eager reader without a word."""
    model, train, hardware = cfg.model, cfg.train, cfg.hardware
    if cfg.model_name != "hsn_t" or not model.memory:
        return (
            f"model_name={cfg.model_name!r}"
            + ("" if model.memory else " with model.memory=false")
            + ": the key is the HSN-T's with its memory (the reader alone and HSN-T without "
            "its memory compile their whole window with hardware.baseline_compile)"
        )
    if model.reader_carry < 1:
        return (
            "model.reader_carry=0: the compiled read is the carried reader's "
            "(Reader.read); the reader of one window alone is not built"
        )
    if hardware.compile_mode == "none":
        return (
            "hardware.compile_mode=none: the compiled window hands the model its reader, and "
            "this configuration builds none"
        )
    if hardware.window != "autograd":
        return (
            f"hardware.window={hardware.window}: not built (the split window runs its own prologue)"
        )
    if hardware.device == "mps":
        return "hardware.device=mps: not built (no measured compile of the reader there)"
    if train.reach_dropout > 0.0:
        return (
            f"train.reach_dropout={train.reach_dropout}: the short rows change the read's "
            "mask per window; not built"
        )
    if train.content_dropout > 0.0 or model.zero_unseen_bytes or model.unseen_bytes_as != "own":
        return (
            "the byte-content options (train.content_dropout, model.zero_unseen_bytes, "
            "model.unseen_bytes_as) hand the read per-window masks; not built"
        )
    return None


#: ``hardware.event_kernel=fused``: the limits of the kernels' shapes that a configuration
#: shows (``kernels/cuda/hsn_event.cu``; :func:`hsn.kernels.event.unsupported` and
#: :func:`hsn.kernels.event.local_unsupported` check the built model again, with the widths
#: only it knows).
EVENT_KERNEL_MAX_UNITS = 32
EVENT_KERNEL_THREADS = 512
EVENT_KERNEL_MAX_K = 16
EVENT_KERNEL_MAX_IN_DEGREE = 8
EVENT_KERNEL_MAX_WIDTH = 1024


def event_kernel_scope_error(cfg: RunConfig) -> str | None:
    """Why ``cfg`` cannot train with ``hardware.event_kernel=fused``
    (``docs/wev_fused_event.md``, :mod:`hsn.train.event_fused`), or ``None`` when it can. The
    fused block is the word-event recipe's round on CUDA and nothing else: a configuration it
    does not cover is refused here, with what it does not cover, instead of training on the
    compiled window without a word. (:func:`hsn.train.event_fused.scope_error` checks the
    built model against the same list.)

    A soft warm-up (``train.soft_until_step``) is inside the scope: its steps run every cell
    with autograd, on the compiled window, and the fused block takes over at the first
    hard-gate step. So are ``train.tbptt_windows > 1`` (the block returns the gradient of the
    state it started from; a set of buffers per window of a segment) and ``train.grad_accum``
    where the compiled window takes them."""
    model, train, hardware = cfg.model, cfg.train, cfg.hardware
    if cfg.model_name not in HSN_MODEL_NAMES or not model.memory:
        return f"model_name={cfg.model_name!r} without the memory's cells has no event loop"
    if model.write_events == "byte":
        return "model.write_events=byte: the memory runs at every byte, there is no event loop"
    if hardware.device != "cuda":
        return (
            f"hardware.device={hardware.device}: the fused block's kernels are CUDA only "
            "(kernels/cuda/hsn_event.cu)"
        )
    if hardware.compile_mode == "none":
        return (
            "hardware.compile_mode=none: evaluation, a soft warm-up and a statistics step's "
            "term passes run on the compiled window, which this configuration does not build"
        )
    if hardware.window != "autograd":
        return f"hardware.window={hardware.window}: the fused block is the autograd window's"
    if hardware.master_dtype != "fp32" or train.precision not in ("bf16", "fp32"):
        return (
            f"hardware.master_dtype={hardware.master_dtype} with train.precision="
            f"{train.precision}: the kernels keep the state in fp32 and multiply in fp32 or bf16"
        )
    if model.routing != "topk":
        return f"model.routing={model.routing!r}: the fused block needs topk"
    if train.gate_mode != "ste":
        return f"train.gate_mode={train.gate_mode!r}: the fused block needs ste"
    if train.ste_scope != "selected":
        return f"train.ste_scope={train.ste_scope!r}: the masked round runs every cell"
    if train.epsilon_start > 0.0 or train.epsilon_end > 0.0:
        return "train.epsilon_*: exploration is not built into the fused block"
    if train.p_dense > 0.0:
        return f"train.p_dense={train.p_dense}: dense-fallback rows are not built"
    if "cost" in train.aux_enabled or train.lambda_c > 0.0:
        return (
            "the cost term (train.aux_enabled / train.lambda_c): the expected cost leaves the "
            "fused block without a gradient"
        )
    if train.state_grad_clip is not None or train.state_grad_ratio is not None:
        return (
            "train.state_grad_clip / state_grad_ratio: the per-row gradient limit is not built "
            "into the block's reverse sweep"
        )
    if train.temperature_start != train.temperature_end:
        return "a temperature ramp (train.temperature_start != temperature_end) is not built"
    if train.unit_credit != "executed":
        return f"train.unit_credit={train.unit_credit!r}: the fused block needs executed"
    missing = [name for name in FEEDBACK_PATHS if name not in train.feedback_detach]
    if missing != ["state"]:
        return (
            f"train.feedback_detach={list(train.feedback_detach)}: the fused block needs "
            "[summary, eps, router] (the state gradient: the cell's read of the state carries "
            "gradient, the other three reads are cut)"
        )
    if train.lambda_u > 0.0 or train.lambda_w > 0.0:
        return "train.lambda_u / lambda_w: the probes and the write cost are per byte position"
    if model.cell_norm != "rms" or model.cand_norm != "rms":
        return (
            f"model.cell_norm={model.cell_norm} / model.cand_norm={model.cand_norm}: both must "
            "be rms"
        )
    if model.ablate_shared_u or model.disabled_cells:
        return "model.ablate_shared_u and model.disabled_cells are not built"
    if model.r_max != 1:
        return f"model.r_max={model.r_max}: one round per event only"
    if model.fast_cells or model.fast_readout:
        return "fast cells (A8: model.fast_cells / fast_readout) are not built"
    if model.write_gate:
        return "model.write_gate (A10): the write decision is not built"
    if model.cell_units != "routed":
        return f"model.cell_units={model.cell_units!r}: the fused block needs routed units"
    if not model.selected_readout:
        return "model.selected_readout=false is not built (A5's read-out is in the block)"
    if model.cell_attention_heads:
        return (
            f"model.cell_attention_heads={model.cell_attention_heads}: the attention read of "
            "the cells is not built"
        )
    if model.scorer != "linear" or model.scorer_features.exclude:
        return "the fused block needs the linear scorer without excluded features"
    if model.address_gate and model.address_gate_input not in ("u", "summary"):
        return (
            f"model.address_gate_input={model.address_gate_input!r}: the gate on u or on the "
            "summary only"
        )
    M, N, K, d = model.n_units, model.n_cells, model.k_select, model.d
    if M & (M - 1) or M > EVENT_KERNEL_MAX_UNITS:
        return f"model.n_units={M}: the kernels need a power of two <= {EVENT_KERNEL_MAX_UNITS}"
    if N * M > EVENT_KERNEL_THREADS:
        return (
            f"model.n_cells * model.n_units = {N * M}: the kernels keep a thread per logit "
            f"(<= {EVENT_KERNEL_THREADS})"
        )
    if K > EVENT_KERNEL_MAX_K:
        return f"model.k_select={K}: the kernels take at most {EVENT_KERNEL_MAX_K} cells a slot"
    if model.in_degree + model.random_edges > EVENT_KERNEL_MAX_IN_DEGREE:
        return (
            f"model.in_degree + model.random_edges = {model.in_degree + model.random_edges}: "
            f"the kernels take an in-degree of at most {EVENT_KERNEL_MAX_IN_DEGREE}"
        )
    if 4 * d > EVENT_KERNEL_MAX_WIDTH or model.hidden > EVENT_KERNEL_MAX_WIDTH or d > 256:
        return (
            f"model.d={d} / model.hidden={model.hidden}: the kernels take d <= 256 and a "
            f"hidden width <= {EVENT_KERNEL_MAX_WIDTH}"
        )
    return None


def split_window_scope_error(
    cfg: RunConfig, *, state_gradient: bool | None = None, row_limit: bool = False
) -> str | None:
    """Why ``cfg`` cannot train with the split window (``hardware.window`` = ``split`` or
    ``fused``, P2.10, :mod:`hsn.train.split`), or ``None`` when it can: the window is defined
    for the routed hard-gate round it replays, with the ``summary``, ``eps`` and ``router``
    feedback reads cut. With ``state`` cut as well (the full A6 cut) the heavy backward work is
    local to its position and the state recurrence is P2.10's elementwise carry. Without it
    (P2.10c, "the state gradient": ``docs/p2_10c_state_gradient_window.md``) the recurrence's
    reverse sweep also carries the cell's read of the state position by position
    (:mod:`hsn.train.state_gradient`, :mod:`hsn.train.state_sweep`); that sweep also takes
    amendment A8's fast cells (``model.fast_cells`` with ``fast_units`` and ``fast_readout``),
    which the full cut's recurrence does not.

    What the scorer reads of a position apart from the state comes from the window's prologue
    and passes through the sweep and the replay as it is: amendment A9's address n-grams
    (``model.address_ngram``) and amendment A11's bounded position
    (``model.scorer_position``) are inside the scope under both cuts. So is amendment A12's
    address gate (``model.address_gate``), one more term of the scorer's logits, which the
    replay adds and the compiled sweeps hold in their merged scorer product.

    A soft warm-up (``train.soft_until_step``) is inside the scope: its steps run every cell
    with autograd, which is the autograd window's work, so they take that window and the split
    window takes over at the first hard-gate step
    (:meth:`hsn.train.split.SplitWindow.splits_now`).

    ``state_gradient`` narrows the question to one of the two cuts (``True``: the state
    gradient; ``False``: the full cut); ``None`` (default, what ``hardware.window`` is checked
    against at load) accepts either.

    Amendment A6's per-row limit (``train.state_grad_clip``, ``train.state_grad_ratio``) is
    outside the scope: a run with it trains on the autograd window. ``row_limit=True`` admits
    it with the state gradient, for the reference sweep that applies it
    (:func:`hsn.train.state_gradient.state_gradient_backward` with ``limits``: plain PyTorch,
    tested against the autograd window in float64). No kernel applies it, so on the card that
    sweep would cost more than the autograd window, and the configuration is never offered
    it."""
    model, train = cfg.model, cfg.train
    if model.write_events != "byte":
        return (
            f"model.write_events={model.write_events}: the event loop is built into the "
            "autograd window only"
        )
    if model.cell_attention_heads:
        return (
            f"model.cell_attention_heads={model.cell_attention_heads}: the attention read of "
            "the cells is built into the autograd window only"
        )
    if cfg.model_name != "hsn":  # HSN-T too: its reader is not built into the split window
        return f"model_name={cfg.model_name!r} is not the HSN"
    if model.routing != "topk":
        return f"model.routing={model.routing!r}: the split window needs topk"
    if train.gate_mode != "ste":
        return f"train.gate_mode={train.gate_mode!r}: the split window needs ste"
    if train.ste_scope != "selected":
        return f"train.ste_scope={train.ste_scope!r}: the masked round runs every cell"
    missing = [name for name in FEEDBACK_PATHS if name not in train.feedback_detach]
    if missing not in ([], ["state"]):
        return (
            f"train.feedback_detach lacks {missing}: without the summary, eps and router cuts "
            "the heavy backward work is not local to its position (the state read alone may "
            "carry gradient: its sweep runs position by position)"
        )
    sweeps_state = missing == ["state"]
    if state_gradient is True and not sweeps_state:
        return (
            "train.feedback_detach holds every path: with the state read cut there is no "
            "state gradient to sweep, and the split window of P2.10 is the window to use"
        )
    if state_gradient is False and sweeps_state:
        return (
            "train.feedback_detach lacks ['state']: the cell's read of the state carries "
            "gradient, which the full cut's recurrence does not sweep"
        )
    if train.epsilon_start > 0.0 or train.epsilon_end > 0.0:
        return "train.epsilon_*: exploration draws are not replayed"
    if train.lambda_u > 0.0:
        return "train.lambda_u > 0: the counterfactual probes are untested with the split window"
    limited = train.state_grad_clip is not None or train.state_grad_ratio is not None
    if limited and not (row_limit and sweeps_state):
        return "train.state_grad_clip / state_grad_ratio change the state recurrence's backward"
    if model.disabled_cells:
        return f"model.disabled_cells={list(model.disabled_cells)} is a test hook of the full path"
    if model.fast_cells and not sweeps_state:
        return (
            f"model.fast_cells={model.fast_cells} (A8): the fast read of the decoder is part of "
            "the state-gradient sweep only (train.feedback_detach=[summary, eps, router]); "
            "with the full cut use hardware.window=autograd"
        )
    if model.address_gate_input != "u":
        return (
            f"model.address_gate_input={model.address_gate_input!r} (A13): the split window's "
            "replay and compiled sweeps compute the gate's term from u; use "
            "hardware.window=autograd"
        )
    if model.write_gate:
        return (
            "model.write_gate (A10): the write decision is not built into the split window; "
            "use hardware.window=autograd"
        )
    if model.cell_units != "routed":
        return (
            f"model.cell_units={model.cell_units!r}: the split window replays the scorer's "
            "unit choice; use hardware.window=autograd"
        )
    if train.answer_weight != 1.0:
        return (
            f"train.answer_weight={train.answer_weight}: the split window's task loss is the "
            "plain mean; use hardware.window=autograd"
        )
    if model.r_max != 1:
        return f"model.r_max={model.r_max}: one round per position only"
    if train.precision == "fp16":
        return "train.precision=fp16 scales the loss (GradScaler)"
    if train.grad_accum != 1:
        return f"train.grad_accum={train.grad_accum}: one window per step only"
    return None


def host_sync_refusals(cfg: RunConfig) -> list[str]:
    """``train.host_sync = stats`` and ``train.fused_adamw`` (``docs/trainer_host_sync.md``):
    every setting of ``cfg`` they cannot run with, each with its reason; empty when they can.
    Both are the generic trainer's (:class:`hsn.train.loop.Trainer`). With ``stats`` a step's
    loss, accuracy and gradient norm reach the host one step later (or at a stats,
    evaluation or checkpoint step), so a setting that needs one of them on the host before the
    next step begins is refused rather than run late."""
    train = cfg.train
    refused: list[str] = []
    if cfg.model_name in HSN_MODEL_NAMES and cfg.model.memory:
        refused.append(
            f"model_name={cfg.model_name} trains with the HSN trainer (TBPTTTrainer), whose step "
            "these keys do not change; they are the generic trainer's (the baselines, HSN-T "
            "with model.memory=false)"
        )
    if train.optimizer != "adamw":
        refused.append(f"train.optimizer={train.optimizer} (they build torch.optim.AdamW)")
    if train.host_sync != "stats":
        return refused
    what = "needs the step's {} on the host before the next step"
    if not train.fused_adamw:
        refused.append(
            "train.fused_adamw=false: a non-finite step is skipped on the device by the fused "
            "optimiser (its found_inf), so host_sync=stats needs train.fused_adamw=true"
        )
    keyed = {
        "spike_factor": (train.spike_factor is not None, "gradient norm"),
        "rollback_every": (train.rollback_every is not None, "gradient norm"),
        "adaptive_lr.enabled": (train.adaptive_lr.enabled, "update and gradient norm"),
        "gradient_growth.enabled": (train.gradient_growth.enabled, "gradient norms"),
        "update_limit.groups": (bool(train.update_limit.groups), "update"),
        "weight_ema": (train.weight_ema is not None, "applied update (a skip is on the device)"),
        "divergence_dump": (
            train.divergence_dump,
            "skip (the dump holds the weights as the skipped step left them); set it false",
        ),
        "answer_weight": (train.answer_weight != 1.0, "loss positions (boolean indexing)"),
        "grad_norm_precision": (train.grad_norm_precision != "native", "gradient norm"),
        "precision": (train.precision == "fp16", "loss scale (GradScaler)"),
    }
    for key, (on, needs) in keyed.items():
        if on:
            refused.append(f"train.{key}={_getattr_dotted(train, key)!r} {what.format(needs)}")
    return refused


def _getattr_dotted(obj: object, dotted: str) -> object:
    """``obj.a.b`` for ``dotted = "a.b"``."""
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def tbptt_windows_scope_error(cfg: RunConfig) -> str | None:
    """Why ``train.tbptt_windows > 1`` (gradient segments of several windows,
    ``docs/tbptt_windows.md``) cannot run with ``cfg``; ``None`` when it can. The segments are
    the HSN trainer's (:class:`~hsn.train.tbptt.TBPTTTrainer`), over its autograd window, eager
    or compiled without CUDA graphs."""
    train, hardware = cfg.train, cfg.hardware
    if cfg.model_name not in HSN_MODEL_NAMES or not cfg.model.memory:
        return (
            f"model_name={cfg.model_name!r}"
            + ("" if cfg.model.memory else " with model.memory=false")
            + " trains on the generic trainer, whose state (if any) is detached at every "
            "window; the segments are the HSN trainer's (model_name hsn, or hsn_t with its memory)"
        )
    if hardware.window != "autograd":
        return (
            f"hardware.window={hardware.window!r}: the split window's forward tape and replay "
            "end at the window (no gradient into its start state); use hardware.window=autograd"
        )
    if hardware.compile_mode in CUDA_GRAPH_COMPILE_MODES:
        return (
            f"hardware.compile_mode={hardware.compile_mode!r} replays the window as CUDA graphs, "
            "whose next replay overwrites what a live segment's backward pass still needs; use "
            "hardware.compile_mode=default (compiled without CUDA graphs) or none (eager)"
        )
    if train.lambda_u > 0.0:
        return (
            f"train.lambda_u={train.lambda_u} (P2.3): the scorer's EMA features are updated in "
            "place after every window, while a segment's graph still holds them; set "
            "train.lambda_u=0"
        )
    return None


def reach_dropout_scope_error(cfg: RunConfig) -> str | None:
    """Why ``train.reach_dropout > 0`` (``docs/reach_dropout.md``) cannot run with ``cfg``;
    ``None`` when it can. It shortens, in some rows of a training window, the whole-window
    reader of HSN-T with its memory (or the span of its carried reader, ``model.reader_carry``),
    so that the memory has to carry what lies beyond the short span. (HSN-T without its memory
    is refused by :func:`memory_off_refusals`.)"""
    model, train = cfg.model, cfg.train
    if cfg.model_name != "hsn_t":
        return (
            f"model_name={cfg.model_name!r} has no memory behind a reader; the key is HSN-T's "
            "(model_name hsn_t with its memory and model.reader=transformer)"
        )
    if model.reader_span is not None:
        return (
            f"model.reader_span={model.reader_span} already limits every row; the key "
            "shortens a whole-window reader in some rows: leave model.reader_span null (the "
            "short reader in every row and in evaluation is model.reader_span alone)"
        )
    if model.reader_mask == "causal":
        # docs/reader_causal_flash.md: the causal mask is SDPA's is_causal with no mask tensor,
        # which a short row's span mask cannot narrow
        return (
            "model.reader_mask=causal reads with SDPA's causal mask and no mask tensor, so the "
            "short rows' span mask could not act (docs/reader_causal_flash.md); leave "
            "model.reader_mask at document"
        )
    if model.reader_carry and train.reach_dropout_span > model.reader_carry:
        # the carried reader (docs/amendments/reader_carry_memory.md) is itself a sliding span
        # of reader_carry + 1 positions; since 18 Nov 2026 the short rows narrow it, over the
        # cached and the window positions (Reader.read), to the span of reader_carry = S - 1
        return (
            f"train.reach_dropout_span={train.reach_dropout_span} is not shorter than the "
            f"carried reader's own span (model.reader_carry={model.reader_carry}, "
            f"{model.reader_carry + 1} positions): a short row would read as every other row"
        )
    if train.reach_dropout_span >= train.unroll:
        return (
            f"train.reach_dropout_span={train.reach_dropout_span} is not shorter than the "
            f"window (train.unroll={train.unroll}): a short row would read the whole window"
        )
    if train.lambda_u > 0.0:
        return (
            f"train.lambda_u={train.lambda_u} (P2.3) is untested with it: the counterfactual "
            "probes run before the window's rows are drawn; set train.lambda_u=0"
        )
    return None


def _hash_view(cfg: RunConfig) -> dict[str, Any]:
    """The configuration dump :func:`canonical_json` hashes: :meth:`RunConfig.model_dump` without
    the :data:`HASH_EXCLUDED` sections and without the :data:`HASH_OMIT_AT_DEFAULT` keys that
    hold their default."""
    dump = cfg.model_dump(mode="json")
    for section in HASH_EXCLUDED:
        dump.pop(section, None)
    for dotted in HASH_OMIT_AT_DEFAULT:
        parts = dotted.split(".")
        node = dump
        schema: type[BaseModel] = RunConfig
        for part in parts[:-1]:
            if part not in node:  # an enclosing default object was already omitted
                break
            node = node[part]
            nested = schema.model_fields[part].annotation
            assert isinstance(nested, type) and issubclass(nested, BaseModel)
            schema = nested
        else:
            key = parts[-1]
            default = schema.model_fields[key].default
            if isinstance(default, BaseModel):
                default = default.model_dump(mode="json")
            if node[key] == default:
                del node[key]
    guard = dump.get("train", {}).get("route_guard")
    if guard is not None:
        # the block was hashed with this key while the option existed (RouteGuardConfig); it
        # stays in the view so that the guarded runs of 10 and 11 Nov 2026 keep their hashes
        # and their kept checkpoints resume
        guard["restore"] = False
    return dump


def canonical_json(cfg: RunConfig) -> str:
    """Canonical JSON of the resolved configuration: sorted keys, compact, ASCII, no NaN (P1.16:
    without the :data:`HASH_OMIT_AT_DEFAULT` keys at their defaults)."""
    return json.dumps(
        _hash_view(cfg),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def config_hash(cfg: RunConfig) -> str:
    """blake2b (32-byte digest, hex) of :func:`canonical_json`; independent of YAML key order."""
    return hashlib.blake2b(canonical_json(cfg).encode(), digest_size=32).hexdigest()


def dump_resolved(cfg: RunConfig, path: Path) -> None:
    """Write the resolved configuration (hardware inline) as YAML; it reloads to an equal config."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(
        cfg.model_dump(mode="json"),
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=100,
    )
    header = (
        f"# HSN resolved configuration (python/hsn/config.py). config_hash: {config_hash(cfg)}\n"
    )
    out.write_text(header + body, encoding="utf-8")


# --------------------------------------------------------------------------------------------------
# Run manifest
# --------------------------------------------------------------------------------------------------


@dataclass
class RunManifest:
    """``runs/<run_id>/run_manifest.json``: environment provenance plus *measured* numbers."""

    git_rev: str | None
    dirty: bool
    lock_hash: str | None  # blake2b of uv.lock
    python: str
    torch: str | None
    cuda_toolkit: str | None  # nvcc release string when nvcc is on PATH
    driver: str | None  # NVIDIA driver version when nvidia-smi is on PATH
    profile: str
    measured: dict[
        str, float
    ]  # param_count, peak_bytes, reserved_bytes, tokens_per_s, launches_per_step, ...
    config_hash: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def _run_command(command: list[str], cwd: Path | None = None) -> str | None:
    """stdout of ``command`` when the executable exists and exits 0; otherwise None."""
    if shutil.which(command[0]) is None:
        return None
    try:
        proc = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, check=False, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _git_state(root: Path) -> tuple[str | None, bool]:
    rev = _run_command(["git", "rev-parse", "HEAD"], cwd=root)
    if not rev:
        return None, False
    status = _run_command(["git", "status", "--porcelain"], cwd=root)
    return rev, bool(status)


def _lock_hash(root: Path) -> str | None:
    lock = root / "uv.lock"
    if not lock.is_file():
        return None
    return hashlib.blake2b(lock.read_bytes(), digest_size=32).hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return _dist_version(name)
    except PackageNotFoundError:
        return None


def _cuda_toolkit() -> str | None:
    out = _run_command(["nvcc", "--version"])
    if not out:
        return None
    match = _NVCC_RELEASE_RE.search(out)
    return match.group(1) if match else out.splitlines()[-1].strip()


def _nvidia_driver() -> str | None:
    out = _run_command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if not out:
        return None
    return out.splitlines()[0].strip()


def write_run_manifest(run_dir: Path, cfg: RunConfig, measured: Mapping[str, Any]) -> Path:
    """Write ``run_manifest.json`` and ``config.resolved.yaml`` into ``run_dir``.

    Returns the manifest path.

    ``measured`` must contain :data:`MEASURED_KEYS` with numeric values (bool is rejected); extra
    measured quantities are kept. Nothing is written when validation fails.
    """
    missing = [key for key in MEASURED_KEYS if key not in measured]
    if missing:
        raise ValueError(
            f"measured is missing required keys {missing}; required: {list(MEASURED_KEYS)}"
        )
    checked: dict[str, float] = {}
    for key, value in measured.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"measured[{key!r}] must be a number, got {type(value).__name__}")
        checked[key] = value

    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_resolved(cfg, out_dir / "config.resolved.yaml")
    git_rev, dirty = _git_state(REPO_ROOT)
    manifest = RunManifest(
        git_rev=git_rev,
        dirty=dirty,
        lock_hash=_lock_hash(REPO_ROOT),
        python=platform.python_version(),
        torch=_package_version("torch"),
        cuda_toolkit=_cuda_toolkit(),
        driver=_nvidia_driver(),
        profile=cfg.profile,
        measured=checked,
        config_hash=config_hash(cfg),
    )
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")
    return manifest_path
