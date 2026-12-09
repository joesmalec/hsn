# A wider memory core under the fused word-event block: `model.d` to 256

6 December 2026. Branch `claude/kernel-wide`, from main `ebaf831`. Measured on the local RTX 3060
(`profile:rtx3060`), alone on the card (the card protocol's `BUSY_kwide`), torch 2.15.0+cu132, the
window kernels built with `scripts/build_window_kernels.py --arch 86`.

The configuration is the recipe
`configs/experiments/hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml` with its CUDA arm's lines
(`hardware.event_kernel=fused`, `round_products=merged`,
`message_gradients=state`, `graph_alias_index`, `compile_mode=default`, `reader_compile=default`,
`train.tbptt_windows=3`, `train.grad_accum=3`). Its memory core is 64 cells, a bank of 2 units,
12 cells a slot, in-degree 4, hidden 512, `d = 64`. At about 10M parameters only its reader had
been widened (spec `fields_27k_scale10`: reader 320); this is what lets the core widen too.

**Result.** The fused block takes `model.d` up to **256** at the recipe's shape, where it took
119. One kernel stopped it, `hsn_ev_finish`, and one buffer of that kernel: the row's state
staged in shared memory. A second layout of the kernel (`direct`) leaves the state on the tape
and is used only where the staged one does not fit, so `d = 64` (every shape that ran before)
launches what it launched before and is bit-identical to main. `d = 128` at the 10M arm is
**0.265 s a step** against 0.241 at `d = 64` (88 against 80 ms a window).

## What stopped the width

Every check between a configuration and a kernel launch that reads `model.d`, at the recipe's
shape (`N` 64, `M` 2, `K` 12, `D` 4, `H` 512; the scorer has 11 scalars and 4 address features,
the graph's largest out-degree is 9):

| Where | Check | Largest `d` on main | `d = 128` on main |
| --- | --- | ---: | --- |
| `hsn.config.event_kernel_scope_error` (at load) | `d <= 256`, `4d <= 1024`, `hidden <= 1024` | 256 | taken |
| `hsn.train.event_fused.training_scope_error` (the built model) | no width | | taken |
| `hsn.kernels.event.unsupported`: threads | `2d <= 512` (`hsn_ev_decide`: a thread per value of `[u; ẑ]`) | 256 | taken |
| `hsn.kernels.event.unsupported`: `hsn_ev_decide`'s shared memory | `4 (41d + 1365) <= 48 KiB` | 266 | taken (25.8 KiB) |
| **`hsn.kernels.event.unsupported`: `hsn_ev_finish`'s shared memory** | `4 (101d + 192) <= 48 KiB` | **119** | **refused (51.3 KiB)** |
| `hsn.kernels.event.local_unsupported` | `4d <= 1024` (`hsn_ev_pairs`), `ceil32(d) <= 256` (`hsn_ev_edges`) | 256 | taken |
| `hsn.kernels.window.back_unsupported` (the reverse sweep) | head `4 (27.5d + 72)`, tail `4 (24d + 1252) <= 48 KiB` | 444 | taken |

So main takes the recipe to `d = 119` (run here at 96) and refuses 120 and wider when the
trainer is built (run here at 128):
`hardware.event_kernel=fused: the kernels do not take a kernel's shared memory exceeds 48 KiB
at this shape`. Nothing falls back without a word on this path: `FusedEvents`,
`EventKernels` and the block's `ReverseSweep(kernels=True)` raise. (`EventKernels.pairs`
returns `None` for a cell input above 1,024 and the block then takes the PyTorch form, but
only without the parameters' backward on the card, which a training run always has.)

**The "about 72" of the 10M spec's header is another kernel's.**
`hsn.kernels.window.cell_round_error` stops at `d = 77` (the cell front's tile,
`4 (d² + 80d + 16)` bytes), and `cell_update_unsupported`, `select_unsupported` and the
recurrence kernels have limits of their own. They belong to the
split window (`hardware.window=split | fused`, the HSN without a reader and with byte events)
and to the fused cell round that `docs/p2_10_split_window.md` lists under "What did not work"
(`hsn_win_cell_front`, `hsn_win_cell_back`: launched by `tests/kernels/test_p2_10_window.py`
alone). The recipe (`hardware.window=autograd`, word events) launches none of them, so they are
as they were. What a training step of the 10M arm launches at `d = 128` (recorded at the
launcher): `hsn_ev_finish`, `hsn_ev_decide`, `hsn_ev_pick`, `hsn_ev_starts`, `hsn_ev_sorted`,
`hsn_win_back_head`, `hsn_win_back_mid`, `hsn_win_back_tail`, `hsn_ev_colsum`, `hsn_ev_pairs`,
`hsn_ev_edges`, `hsn_ev_scores` and the trainer's seven (`hsn_tr_*`, elementwise); an
evaluation launches none.

## The change: `hsn_ev_finish` without the staged state

`hsn_ev_finish` ends slot `t − 1` (candidate norm, `tanh`, gated update, summary, ages,
read-out, `max |h|`) and starts slot `t` (reset, the front's first layer, the state's operand).
It read the row's whole state `[N, d]` into shared memory with a row stride of `d + 1`, wrote
the `K` updated cells there, and wrote the next record and the state's operand from that copy:
`N (d + 1)` of its `101d + 192` words, 32 of 51 KiB at `d = 128`.

With flag 128 (`direct`) the kernel keeps no copy:

- a thread reads its elements of record `t − 1` where it writes record `t` (eight reads go out
  before the first is used), and takes a written cell's value from the slot's buffer (`marks`
  holds the slot of a written cell);
- the state's operand of slot `t` is read back from record `t`, each thread the elements it
  wrote itself (the branch a block's first slot always took).

The values and the order of every sum are the staged kernel's, so the two layouts give the
same bits; shared memory is `37d + 128` words (19 KiB at `d = 128`, 48 KiB at `d = 328`).

`hsn.kernels.event.finish_staged(spec)` picks the layout: staged wherever it fits 48 KiB (all
that ran before), direct beyond (`d >= 120` at the recipe's shape). `unsupported()` checks the
layout that would run. `EventKernels(stage_state=False)` forces the direct layout for the
tests. No configuration key: nothing about a run's identity changes.

**Why not the larger shared memory.** A block may ask for up to 99 KiB on `sm_86` after
`cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)`. The staged kernel would
then fit to `d = 249`, but that limit is the architecture's, and a block of 51 KiB would be
alone on its multiprocessor (100 KiB of shared memory each on `sm_86`): the batch's 32 rows
would take two waves on the 3060's 28. Not built and not measured; the direct layout needs
neither.

## The largest `d` per kernel

At the recipe's shape, kernels of the fused block (forward sweep, reverse sweep, parameters'
backward). "No cap" means nothing in the kernel or its launch depends on `d` beyond the
buffers' sizes.

| Kernel | What binds | Before | Now |
| --- | --- | ---: | ---: |
| `hsn_ev_finish` | shared memory: staged `4 (101d + 192)`, direct `4 (37d + 128)` | 119 | 328 |
| `hsn_ev_decide` | threads `2d <= 512` (shared memory: 266) | 256 | 256 |
| `hsn_ev_pick`, `hsn_ev_sorted`, `hsn_ev_starts`, `hsn_ev_scores` | | no cap | no cap |
| `hsn_ev_pairs` | a thread per column of the cell input, `4d <= 1024` | 256 | 256 |
| `hsn_ev_edges` | `ceil32(d) <= 256` threads | 256 | 256 |
| `hsn_ev_colsum` | a thread per column, `ceil32(d) <= 1024` | 1,024 | 1,024 |
| `hsn_win_back_head` | shared memory `4 (27.5d + 72)` | 444 | 444 |
| `hsn_win_back_mid` | | no cap | no cap |
| `hsn_win_back_tail` | shared memory `4 (24d + 1252)` | 459 | 459 |
| **The block** (`unsupported`, `local_unsupported`, `back_unsupported`, the configuration) | | **119** | **256** |

Not on the recipe's path and unchanged: `hsn_win_cell_front` 77, `hsn_win_cell_back` 89 (at
`K` 12), `hsn_win_recurrence` 189, `hsn_win_cell_update` 500.

## What still caps `d` and `hidden`

- **`d = 256`** is where three limits meet: `hsn_ev_decide` gives a thread of its 512 to every
  value of `[u; ẑ]` (`2d`), `hsn_ev_pairs` runs a thread per column of the cell input (`4d`,
  1,024 a block at most), and `hsn_ev_edges` a lane per column of the state in 256 threads.
  `hsn.config.EVENT_KERNEL_MAX_WIDTH` says the same at load. Going past 256 means loops over
  those columns in three kernels, not a limit to raise.
- **`hidden = 1024`**: `hsn_ev_colsum` (the bias gradients) runs a thread per column of the
  hidden layer, and a block has 1,024 threads; the configuration refuses a wider hidden layer
  at load. The 512 of the recipe is not a kernel limit. `hsn_ev_pick` and `hsn_win_back_mid` read
  four bf16 values at a time when `hidden` is a multiple of 128 that divides 2,048 (512,
  1,024); another width takes their one-value loops (the same values, slower). `d = 128` with
  `hidden = 1024` passes the card tests below; it was not run through the trainer.
- A width that is not a multiple of 32 runs `hsn_win_back_head`'s per-slot sums on one thread
  per slot instead of by warps (correct, slower): 64, 96, 128 are multiples.
- Shapes with more cells or slots meet the shared memory earlier: every limit above is
  computed from the shape (`hsn.kernels.event`, `hsn.kernels.window`).

## Equality

**`d = 64`, bit for bit.**

At `d = 64` the launcher picks the staged layout with the shared memory of before (26,624
bytes; `test_the_recipe_width_launches_as_before`), so the kernels run what they ran. Checked
against main `ebaf831` (an archive of the commit with a kernel build of its own):

| Compared with main | Result |
| --- | --- |
| The trainer on the card: the 10M arm on code native, 40 steps of three windows with `train.deterministic=true` (without it two runs of main already differ in the second step's loss, `docs/wcells_speed.md`, "Bit for bit"). Every step's loss, total, gradient norm, accuracy, loss parts and statistics as hex floats; SHA-256 of the final weights, the optimiser's state, the weight average, the carried state and the carry (the keyed cells, the reader's cache, the address) | main twice: identical in everything. This branch: identical in everything |
| The same with `hsn_ev_finish` forced into the direct layout | identical in everything |
| The same over 110 steps (a statistics step with its term passes among them) | identical in everything (main and this branch, 110 steps each) |
| On the CPU: the fused block's PyTorch reference and the model's autograd event loop at the recipe's memory shape (float64, fp32, fp32 with bf16 products, trimmed and not: 16 records of the loss, the logits, the final state, every entry of `info` and every gradient), and the eager trainer on the recipe (CPU profile, code native, B 2, three steps of three windows: losses, gradient norms, final weights, carried state) | identical in everything |

And inside this branch, on the card (`test_direct_finish_equals_the_staged_one_bit_for_bit_cuda`,
12 cases): the direct layout against the staged one on shapes that fit both (the small shape of
the card tests, the recipe's at `d = 64` and at 96), fp32 and bf16 products, with and without
the parameters' backward on the card, trimmed, untrimmed and again from the replayed graphs:
the loss, the logits, the final state, every record and every gradient are the same bits.

The records and the scripts are outside the repository, in `~/hsn-experiments/kernel-wide/`:
`kw_bits.py` (a copy of `~/hsn-experiments/wcells-speed/bits.py`) and `kw_cpu_bits.py` with
their records under `bits/`, `kw_bench.py` (the step times, `out/`), `fp32_measure.py`,
`bf16_explore.py`, `sdpa_check.py`, `kw_launches.py`, `card.sh`.

**`d = 96`, `128`, `256` against the unfused references** (`tests/test_kernel_width.py`, on the
card; the model of `tests/test_wev_fused_event.py` with the recipe's memory shape: 64 cells,
2 units, 12 slots, in-degree 4, hidden 512; B 6, T 32, inputs whose every decision has a
margin of 1e-3):

| Compared | `d` (hidden) | Result |
| --- | --- | --- |
| The kernels' window against the model's autograd event loop and against the block's PyTorch reference, fp32 products, forward and backward with the parameters' backward on the card, trimmed and not, and again from the replayed graphs (`test_wide_kernels_equal_the_reference_fp32_cuda`, 8 cases) | 96 (staged); 128, 256 (direct); 128 with hidden 1,024 | inside the bounds of `test_local_kernels_equal_the_reference_fp32_cuda`: values within 1.5e-5 of the logits' scale, each gradient within 2e-4 of its largest entry, integer and boolean records (the decisions) equal |
| The same distances, measured (trimmed, against the loop / against the reference) | 64 | logits 3.4e-7 / 3.2e-7 of their scale; the worst gradient tensor 3.1e-6 / 4.2e-6 of its largest entry; all gradients 1.9e-6 / 2.0e-6 (relative L2) |
| | 96 | 5.0e-7 / 4.6e-7; 1.1e-5 / 7.2e-6; 3.2e-6 / 2.6e-6 |
| | 128 | 4.4e-7 / 4.1e-7; 6.3e-6 / 8.3e-6; 2.1e-6 / 2.1e-6 |
| | 128 (1,024) | 4.6e-7 / 3.9e-7; 3.0e-5 / 2.9e-5; 8.6e-6 / 7.9e-6 |
| | 256 | 4.3e-7 / 4.0e-7; 1.2e-5 / 1.6e-5; 3.0e-6 / 3.1e-6 |
| A staged state forced on `d = 128` | 128 | refused with its reason |
| The trainer on the 10M arm, bf16: the fused block against `hardware.event_kernel=compiled` (the compiled autograd event loop) from the same initial weights, three steps | 128 | losses 5.548132 / 5.548137, 5.540801 / 5.540771, 5.514921 / 5.514942; gradient norms 2.0985 / 2.0990, 2.5104 / 2.5105, 2.5435 / 2.5437 (the compiled loop: 0.42 to 0.48 s a step) |
| The kernels' window against the reference with the same rounding, bf16 products under autocast (`test_wide_kernels_under_bf16_cuda`, three inputs each) | 64, 96, 128 | the first slot's logits (one round from the same state) within 2 % of their scale (measured 0.4 to 0.9 %); see below for the window |

**bf16 at this shape.** Under bf16 the logits are quantised, and with the twelve best of 64
cells two implementations that round differently part in some rows
(`docs/wev_fused_event.md`, "bf16, on the card"); the window then differs behind that slot.
On twelve inputs each (random weights, where the scores lie closest):

| `d` | Slot entries with the same cell | The first slot alone | All gradients (relative L2) |
| ---: | ---: | ---: | ---: |
| 16 (the small shape of the card tests: 16 cells, 5 slots) | 0.87 to 0.99 | 0.90 to 1.00 | 0.2 to 3 % |
| 64 (the kernels of before) | 0.83 to 0.96 | 0.89 to 1.00 | 4.5 to 12 % |
| 96 | 0.76 to 0.92 | 0.76 to 0.99 | 7 to 15 % |
| 128 | 0.89 to 0.98 | 0.86 to 1.00 | 3 to 5 % |

So the small shape's bound on the decisions (0.9 of the entries) is not the recipe shape's
at any width, `d = 64` included, and the wide widths lie around `d = 64`. The test holds the
first slot to the existing 2 %, the existing bounds wherever every decision agrees, and two
floors for the rest (0.6 of the entries, gradients within 30 %) that a kernel reading a wrong
value would miss. What decides whether a wide core trains as well under bf16 is a run, as it
was for the block itself.

## Speed

The 10M arm of spec `fields_27k_scale10` (`~/hsn-experiments/first-mention/specs`): the recipe
with its reader 320 wide, code native, lr 6.25e-4, B 32 × 256, three windows a step, bf16, plus
`model.d`. Each run is 110 steps from scratch through the trainer as the harness's training
protocol builds it, alone on the card; the step time is the harness's own check
(`hsn.experiments.steptime`: the median of the first 50 eligible steps after 20 of warm-up,
steps 22 to 89; capture steps do not count). The 27k run of this arm on main recorded 0.2427.

| Tree | `d` | Reader | Parameters | s a step | ms a window | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| main `ebaf831` | 64 | 320 | 10,015,227 | 0.2415, 0.2418, 0.2415 | 80.5, 80.6, 80.5 | 4,802 |
| this branch | 64 | 320 | 10,015,227 | 0.2414, 0.2412 | 80.5, 80.4 | 4,802 |
| main `ebaf831` | 96 | 320 | 10,486,139 | 0.2543 | 84.8 | 5,258 |
| this branch | 96 | 320 | 10,486,139 | 0.2543, 0.2546 | 84.8, 84.9 | 5,258 |
| main `ebaf831` | 128 | 320 | | refused when the trainer is built | | |
| this branch | 128 | 320 | 11,004,155 | 0.2655, 0.2655, 0.2658 | 88.5, 88.5, 88.6 | 5,717 |
| this branch | 128 | 304 | 10,143,523 | 0.2768 | 92.3 | 6,935 |

- **`d = 64` is as fast as before** (0.2412 to 0.2414 against main's 0.2415 to 0.2418): it
  launches the same kernels with the same arguments. So is `d = 96`, which main already took.
  (Main's second run shared the host with a ten-second kernel build of this branch.)
- `d = 96` costs 13 ms a step (5 %) and `d = 128` 24 ms (10 %) over `d = 64`: every run is
  under the 0.5 s rule with room.
- **The direct layout is not the slower one.** Forced on the shapes that fit both, it ran
  0.2399 at `d = 64` (staged 0.2412 to 0.2414) and 0.2538 at `d = 96` (staged 0.2543 to
  0.2546), one run each. The staged layout stays where it fits so that those shapes launch
  exactly what they did.
- The loss after 110 steps is 2.52 to 2.61 in every run (2.57 to 2.61 on main at `d = 64`):
  nothing here says how a wider core scores. That is for the queued runs.
- **Reader 304 is slower and larger than reader 320**, by 11 ms a step and 1.2 GiB, and it is
  the reader's attention, not the core: under bf16 `scaled_dot_product_attention` has a fused
  kernel only for a head width that is a multiple of 8. Measured alone (B 32, 4 heads, 256
  queries on 512 keys, an additive mask, forward and backward): head widths 72 and 80 take
  3.0 ms and 50 MiB, 74, 76 and 78 take 7.3 ms and 300 MiB (the unfused path; with it switched
  off there is "no available kernel"). So among this reader's widths only the multiples of 32
  (288, 320) keep the kernel.

## Parameters at `d = 128`

The 10M arm with `model.d` set (`model.context_dim` stays 64: Appendix A.1 has it equal to
`d`, and with `model.context_dim=128` every count at `d = 128` is 33,792 larger):

| `d` | Reader (4 heads; rotary pairs) | Parameters | Against 10.0M |
| ---: | --- | ---: | ---: |
| 64 | 320 (heads of 80; 40) | 10,015,227 | +0.15 % |
| 96 | 320 | 10,486,139 | +4.86 % |
| 96 | 312 (heads of 78; 39) | 10,050,447 | +0.50 % |
| 128 | 320 | 11,004,155 | +10.04 % |
| 128 | 312 (heads of 78; 39) | 10,568,463 | +5.68 % |
| 128 | **304** (heads of 76; 38) | **10,143,523** | **+1.44 %** |
| 128 | 296 (heads of 74; 37) | 9,729,335 | −2.71 % |
| 128 | 288 (heads of 72; 36) | 9,325,899 | −6.74 % |

The core's 988,928 more at `d = 128`: the units 327,808, the keyed word cells 208,960, the
decoder 131,072, `S` 98,368, `E` and `P` 65,600 each, the gate 49,216, the byte embedding
16,384, `W_out` and `V` 12,288 each, the rest 1,344.

A reader's width is a multiple of 8 (four heads of an even width, checked at load), and a step
of 8 is about 0.41M parameters there. **No width is within 0.5 % of 10.0M at `d = 128`**: 304
is the nearest (+1.44 %), 296 the nearest below (−2.71 %).

## Tests

| What | Result |
| --- | --- |
| The whole suite on the CPU (card hidden, `-n 10`, thread caps, nice) | 3,228 passed, 597 skipped (CUDA, MPS and data that is not built here), 118 subtests passed |
| The whole suite with the card visible, alone on it (`-n 4`, 28 minutes) | 3,649 passed, 183 skipped, 118 subtests passed |
| `tests/test_kernel_width.py` on the CPU | 9 passed (the limits at `d` 64, 96, 128, 256; the launches of `d = 64`; what stops `d` and `hidden`; the configuration with the CUDA arm's lines), 24 skipped |
| `tests/test_kernel_width.py` on the card | 33 passed |
| `mypy --strict python/hsn`; `ruff check`; `ruff format --check` on the changed files | clean (125 source files) |
| `nvcc` on `hsn_window.cu` for the whole matrix of `scripts/build_window_kernels.py` (SASS `sm_80`, `86`, `89`, `90`, `120`, `121` and PTX `compute_120`) | compiles; only the `sm_86` build was run |

`tests/kernels/test_p2_10_cuda.py` (the four P2.9 ops, their own fatbin from
`scripts/build_kernels.py`) is opt-in (`HSN_REQUIRE_CUDA=1`) and was not run: nothing of it is
touched.

## Files

- `kernels/cuda/hsn_event.cu`: `hsn_ev_finish`, flag 128.
- `python/hsn/kernels/event.py`: `finish_staged`, `finish_shared_words(staged=)`,
  `unsupported`, `EventKernels(stage_state=)`, `EventKernelSet(stage_state=)`.
- `tests/test_kernel_width.py`.
