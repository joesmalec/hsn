# A short causal convolution in the reader (HSN-T; opt-in key, 12 Dec 2026)

Status: **built on 12 Dec 2026 as an opt-in key, not yet trained.** Branch
`claude/reader-short-conv` (on main a16c5c3). The user approved the amendment on 12 Dec 2026. No
amendment number.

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
- CPU suite: 3,334 passed.

## Run spec

`~/hsn-experiments/fm10b/specs/fields_27k_rsc.yaml` (written, not queued): the d128L6 arms of
`kw-runs/specs/fields_27k_scale10_d128.yaml` (code native and chem prose, seed 0) with
`model.reader_short_conv=4`. Arm ids `7f4944a07ff5b30a` (code native) and `e3f61b41e19eee32`
(chem prose). Controls: the same arms without the key, `a4ab3f88a732961a` and
`e42e7e143fb30e4e` (seed 0), and their seed-1 runs.
