# A short causal convolution in the reader (HSN-T; opt-in key, 12 Dec 2026)

Status: **built on 12 Dec 2026 as an opt-in key; trained at 10M on two sets (13 Dec 2026); on at
`k = 4` in the 10M recipe `hsn_t_memory_words_carry_bal_qk_write_d128_10m.yaml` since 13 Dec 2026
(the user's decision).** Branch `claude/reader-short-conv` (on main a16c5c3, main 73596d8 merged).
The user approved the amendment on 12 Dec 2026. No amendment number. Results in
[Results](#results-13-dec-2026).

- `model.reader_short_conv = k` (default `0` = off). `k = 4` is the setting the amendment is
  for (Gated DeltaNet's width).
- It changes the reader only. The memory core is untouched: the cells, the graph, the units,
  `ε`, the tanh-convex gate, the router and `q`, their equations and their state. So are the
  losses, the metrics and the data.
- At the default nothing changes: no new parameter, the reader's cache keeps its three tensors,
  every path runs the code it ran and gives the same outputs bit for bit (tested against main's
  code on the CPU and on the card). With `train.deterministic=true`, 110 training steps of the
  10M arm on the card give main's losses and gradient norms bit for bit (110 of 110). The key is
  left out of the configuration hash and of the experiment database's memory key at `0`, so
  every existing arm id stays.

## Why

`~/hsn-handoff/FIRST-MENTIONS-10M-2026-12-09.md` (sections 3 and 4). At 10M parameters the
recipe predicts **first mentions** (a word's first occurrence in its document) worse than the
Gated DeltaNet baseline GDN-w: by 0.045 bits per byte on code native and 0.087 on chem prose.
Part of that gap is GDN-w's own edge over a plain Transformer of the same size (TXL-w): 0.016
bits on code native and 0.039 on chem prose, the largest single part on chem prose. The
diagnosis found that this edge:

- is architecture, not learning rate: GDN-w at TXL-w's learning rate (5e-4) keeps three quarters
  of it on chem prose and all of it on code native;
- is already there in a document's first 256 bytes, where GDN-w's state is as empty as the
  recipe's memory;
- on chem prose, at a document's start, peaks at bytes 2-4 inside a word (+0.072, +0.079 and
  +0.050 bits against +0.029 outside words);
- sits on words the training set teaches, most on words seen 10 to 999 times.

GDN-w has a short causal convolution in every layer, and the HSN-T reader has none. The
convolution is the cheap half of GDN-w's difference to test; the other half, its delta-rule
state, is what the HSN memory is meant to be. If the key closes part of the gap, that part was
the convolution; what it leaves may be GDN-w's state, or a convolution that does not carry over
to the reader.

## The change

In every reader block, the output of the attention's input map `y = qkv(LayerNorm(x))` (the
queries, keys and values, `3 w` channels) is mixed along the bytes before the QK norm and the
rotation:

```
u_t = y_t + Σ_{j=0}^{k-1} W_j ⊙ y_{t-j}          W: [3 w, k], one filter per channel
q, k, v = split(u);  then the QK norm, the rotation and the attention as before
```

- **Placement: GDN's.** A depthwise causal convolution on the q, k and v projections, after the
  linear maps (`fla.layers.GatedDeltaNet`, version 0.6.0, and the repo's own GDN baseline). No
  bias, as GDN's default.
- **No SiLU.** GDN applies a SiLU after its convolution, but the SiLU belongs to GDN's
  linear-attention feature map, not to the convolution: FLA applies it to q, k and v also when
  the convolution is off, and then normalises q and k to unit length for the delta rule. The
  reader is softmax attention with rotary positions and a QK norm. A SiLU before the rotation
  would make the components of every rotated pair mostly non-negative, which confines the phase
  the rotation compares, and in the unrotated top block it would make almost every q·k positive.
  It would also mean the block no longer starts as the reader without the key. So the
  convolution is carried over as the linear filter it is.
- **Initialisation: the identity.** `W` starts at zero, so `u = y` and the reader computes
  exactly what it computes without the key (made without a random draw, so every other
  parameter starts as without it too). GDN draws its filter from N(0, 0.02). That works for GDN
  because it normalises q and k to unit length and the output by RMS. The reader does not
  normalise v (nor q and k in five of the 10M arm's six blocks), so a 0.02 filter of four taps
  would shrink q, k and v about 25 times and flatten the attention at the start.
- **Weight decay.** `W` is a two-dimensional weight, so the trainers' rule decays it like the
  reader's matrices. In this form that pulls the filter towards no mixing, not towards zeroing
  q, k and v.
- **Documents.** Tap `j` reads `y_{t-j}` only when `t - j` is in `t`'s document. A document
  start inside a window cuts it, as it cuts the attention.
- **Across windows.**
  - With `model.reader_carry` (the recipe), every block's last `k - 1` inputs `y` ride in the
    reader's cache as a fourth tensor `[L, B, k - 1, 3 w]`, detached like the keys and values.
    Their validity is the cache's own (its last `k - 1` slots), so a document start, or
    `reset_cache`, clears them as it clears the keys. Windows read with the carry equal one
    pass over the stream. The key needs `k - 1 <= model.reader_carry`.
  - Without the carry, a window's first positions read zeros before the window.
  - With the memory on, the fourth tensor rides in the `WindowCarry` and the checkpoint
    (`info["reader_cache_conv"]`).
- **Refused at load:** without a reader; `k = 1` (it mixes no bytes); `k - 1` beyond the carry;
  negative values.
- **Other reader paths.** The convolution reads its `k - 1` positions back on every path: with
  `model.reader_span = n` a position reaches `L (n + k - 2)` bytes back; `train.reach_dropout`'s
  short rows read as the span reader with the convolution; the causal mask and the learned
  positions take it as they are.

**Parameters.** `3 w k` a block: 23,040 at the 10M arm (six blocks, `w` 320, `k` 4), 0.24 % of
its 9,771,195 (9,794,235 with the key).

## Speed

110 steps of the 10M arm (d128L6, code native; the stored configuration of main's run with only
the key changed) alone on the RTX 3060, on the recipe's CUDA path: the compiled reader,
`hardware.compile_mode=default`, the fused event block, three windows a step. Same session,
the step-time rule of the experiments (the median of 50 steps after the first 20, compile and
statistics steps out):

| | s/step | Peak memory reserved |
|---|---:|---:|
| main's run (kw-runs, all 8,566 eligible steps) | 0.245 | |
| this branch, `k = 0` | 0.242 | 5.5 GB |
| this branch, `k = 4` | **0.269** (+0.027, +11 %) | 7.2 GB (+1.7 GB) |

- The key keeps the arm well under the 0.5 s limit.
- The reader compiles once: one variant, 336 compiled reads, no recompile of it.
- The extra memory is most likely the convolution's float32 work kept for the backward pass of
  the three windows of a step (not measured apart). Two runs of the arm with the key would not
  fit on the 12 GB card at once.

## Results (13 Dec 2026)

The 10M recipe (d 128, reader 320 x 6, three-window steps) with the key at 4 and without it: 27k
windows (9,000 steps x 3 windows), batch 32 x 256, alone on the RTX 3060, seeds 0 and 1. Dev bits
per byte / next-byte accuracy % on the whole dev set, two-seed means unless marked. With the key:
specs `fields_27k_rsc` and `fields_27k_rsc_s1` (`~/hsn-experiments/fm10b`, runs in `fm10b/rsc`,
tree 36dc483). Without it: specs `fields_27k_scale10_d128` and `fields_27k_scale10_d128_s1`
(`~/hsn-experiments/kw-runs`). GDN-w 10M: `docs/amendments/word_cells.md`, "The 10M recipe".

| Model | Code native | Chem prose | s/step (run median) |
|---|---|---|---|
| 10M recipe + reader conv k 4 | 0.8588 / 82.94 (s0 0.8622 / 82.85, s1 0.8554 / 83.02) | 1.1361 / 76.86 (s0 1.1348 / 76.89, s1 1.1374 / 76.83) | 0.270 / 0.279 |
| 10M recipe without it (d128, three-window) | 0.8720 / 82.69 | 1.1512 / 76.56 | 0.245 / 0.254 |
| GDN-w 10M | 0.8656 / 82.50 | 1.1508 / 76.31 | (115 ms a window; the recipe with the conv 90-93) |

The step times are code native / chem prose; the recipe's step is three windows.

Byte classes on the first 6M dev bytes, two-seed means, bits per byte: without the key → with it,
GDN-w 10M in brackets.

| Class | Code native | Chem prose |
|---|---|---|
| First mentions | 1.142 → 1.125 (1.097) | 1.047 → 1.031 (0.960) |
| Repeats under 256 back | 0.123 → 0.117 (0.209) | 0.231 → 0.215 (0.440) |
| Rare repeats 256-1,023 | 0.866 → 0.852 (0.686) | 1.151 → 1.148 (1.543) |
| Rare repeats 1,024+ | 1.037 → 1.022 (1.265) | 1.368 → 1.368 (1.891) |

What it means:

- The key helps. It is better in all four seed pairs (each seed with each seed) on both sets, in
  bits and in accuracy, and no class gets worse (rare repeats 1,024+ on chem prose stay level).
- With it the recipe has fewer bits than GDN-w on both sets (by 0.007 and 0.015), and fewer in
  each same-seed pair (seed 0 with seed 0, seed 1 with seed 1: 4 of 4 over the two sets). Across
  seeds, GDN-w's seed 1 on code native (0.8586) is still ahead of the recipe's seed 0 (0.8622).
- On first mentions it closes 0.017 bits of the gap to GDN-w on code native and 0.016 on chem
  prose; 0.028 and 0.071 remain. The rest is likely GDN-w's delta-rule state; these runs do not
  separate it.
- It costs about 10 % a step (0.270 against 0.245 s on code native, 0.279 against 0.254 on chem
  prose) and 23,040 parameters.
- It was tested only at 10M, on code native and chem prose. It was not tried at 3.4M, and the
  3.4M recipe `hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml` is unchanged.

Diagnosis memo: `~/hsn-handoff/FIRST-MENTIONS-10M-2026-12-09.md`.

## Tests

`tests/test_reader_short_conv.py`:

- the default keeps main's hashes, memory keys, arm ids, parameters and outputs, bit for bit,
  against main's block and reader code written out, on every reader path, in float32 and bf16;
  also HSN-T with its memory and the carry;
- the convolution starts as the identity; it equals a written-out computation; it reads exactly
  its last `k` bytes of the document and no later byte;
- windows with the carry equal one pass (windows down to one byte, so the carried inputs span
  several windows), and HSN-T with its memory equals the sighted reading;
- the memory-off model and the compiled reader compile once and match eager; the trainer with
  the compiled reader and three windows a segment equals the eager reader; resume is bit for
  bit; the gradient reaches the taps;
- refusals and accepted settings; the parameter count of the 10M arm;
- on the card (`-m cuda`, 24 tests, all pass on the RTX 3060): the default against main's code,
  eager (every path, float32 and bf16) and compiled (output and cache bit for bit; the
  gradients within main's own run-to-run spread, since the memory-efficient attention's
  backward adds with atomics); the recipe's CUDA path with the key (no recompile of the
  reader); the CUDA-graph windows of the memory-off and the word-event recipes.
- CPU suite: 3,334 passed on the branch; 3,342 passed (621 skipped) after merging main 73596d8
  and adding the key to the 10M recipe.
- After the merge, on the RTX 3060: this file, the 10M recipe's test,
  `tests/test_kernel_width.py` and `tests/test_word_cells.py`, 224 passed, none skipped (50 of
  them need the card).

`tests/test_hsn_t_memory_words_carry_bal_qk_write_d128_10m_recipe.py` pins the 10M recipe with the
key: the reader-shift recipe plus seven keys, 9,794,235 parameters, the four arm ids of the runs
with the key, and the four earlier ids with `model.reader_short_conv=0`.

## Run specs

`~/hsn-experiments/fm10b/specs/fields_27k_rsc.yaml` and `fields_27k_rsc_s1.yaml` (run 12-13 Dec
2026 on a tree at 36dc483): the d128L6 arms of `kw-runs/specs/fields_27k_scale10_d128.yaml` (code
native and chem prose) with `model.reader_short_conv=4`, seeds 0 and 1. Arm ids: code native
`7f4944a07ff5b30a` and `0343fd5b2d5ab2d2`, chem prose `e3f61b41e19eee32` and `5abc86609a257d87`.
The 10M recipe now expands to exactly these
(`tests/test_hsn_t_memory_words_carry_bal_qk_write_d128_10m_recipe.py`). Controls: the same arms
without the key, code native `a4ab3f88a732961a` and `45f0afeb3b318204`, chem prose
`e42e7e143fb30e4e` and `a20166e7608b99bb`; the recipe gives them with
`model.reader_short_conv=0`.
