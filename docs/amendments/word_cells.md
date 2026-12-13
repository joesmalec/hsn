# Keyed word cells (HSN-T; opt-in key, 22 Nov 2026; stage 1: the by-rule table; stage 2: the HSN's write)

Status: **both stages built on 22 Nov 2026 as opt-in keys. Stage 1 (the by-rule table) has its
9k screens (below). Stage 2 (the HSN's own write, `word` and `cell`, and candidate 2,
`address`) was built untrained on 22 Nov; its screens and a 27k-window run followed on 23 Nov
([Trained](#trained-23-nov-2026)): the HSN's own write (`word`) with `train.tbptt_windows=3`
passes the 27k bar on both sets and ties the table.** Since 26 Nov 2026 it is a recipe,
`hsn_t_memory_words_carry_bal_qk_write.yaml` ([The recipe](#the-recipe-26-nov-2026)), and since
28 Nov 2026 also with a reader of seven blocks and a bank of two units,
`hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml`
([The reader-shift recipe](#the-reader-shift-recipe-28-nov-2026)), and since 12 Dec 2026 at about
10M parameters with the memory core at `d = 128`,
`hsn_t_memory_words_carry_bal_qk_write_d128_10m.yaml`
([The 10M recipe](#the-10m-recipe-12-dec-2026)), with the reader's short convolution since
13 Dec 2026. Stage 2 is described in
["Stage 2"](#stage-2-the-hsns-write-and-candidate-2) at the end; the sections before it are
stage 1's, as written. Branch `claude/word-cells` (on main 30bb802). The design is
`~/hsn-handoff/MEMORY-REDESIGN-2026-11-22.md` (candidate 1), which answers the diagnosis of
`~/hsn-experiments/qknorm-runs/links_probe/RESULTS.md`. The user approved it on 22 Nov 2026 with
two decisions: the identity question is accepted (below), and the build is staged.

- **Stage 1 is the table control, not an HSN memory to adopt.** It builds the keyed cells'
  machinery with the value written by rule (`model.word_cells_value=bytes`). No unit, gate or
  message of the HSN writes these cells. The arm answers one question: does the decoder learn
  to use a store that is right by rule beyond the reader's sight? The HSN's write (`word`,
  `cell`) and candidate 2 (`address`) are stage 2 and are built only if this arm is used. It
  was (9k steps, seed 0: swap Delta past 256 bytes +0.748 code native, +0.912 bio prose, all of
  it in the transplanted keyed cells), so stage 2 is built.
- `model.word_cells: off | hash` (default `off`), `model.word_cells_value: bytes`,
  `model.word_cells_n` (1024), `model.word_cells_ways` (2), `model.word_cells_levels` (3),
  `model.word_cells_min_len` (1). A spec arm: `model.word_cells=hash` on
  `hsn_t_memory_words_carry_bal_qk.yaml` (spell `model.word_cells_value=bytes` too if the arm
  should say so; it is the default and hashes the same).
- At the default nothing changes: no module, no state, no decoder column, no `info` entry; the
  six keys (eight with stage 2's) are left out of the configuration hash, the arm's view and
  the memory key, so every arm id stays. A model built without the key gives main's outputs
  bit for bit on the machine that wrote the test's fixture (`tests/fixtures`); on another CPU
  the test checks the integers exactly, the floats to float64 rounding and the router's
  gradients, which pass through its fp32 scores, to float32 rounding.

## The rule

**Words** are the word address's (`write_events.md`, "The word address"): under a text context
(`model.word_contexts`) a word byte is an ASCII letter or digit, or an apostrophe directly
between two letters; a word is a maximal run of word bytes in one document, and its event is
the byte after it (one byte later when it is followed by an apostrophe and then no letter).
Under other contexts nothing is written and nothing is read.

**Keys and candidates.** A word `w` of `n ≥ min_len` bytes has the keys `k_l = (l, w_1 … w_l)`
for `l = 1 … min(L, n)`, the bytes as written (no case fold). The candidate cells of a key are
`C(k) = {((a_i k + b_i) mod (2³¹ − 1)) mod N_s : i = 1 … A}`, `a_i`, `b_i` drawn from the run
seed (`k` as the integer `l · 256^L + Σ_m w_m 256^(L−m)`).

**State.** Per row, beside the routed cells: `h^K` (`N_s × d`), per cell the key it holds `κ_i`
and the byte position of its last write `τ_i`, and the word in progress (its code sum, first
`L` bytes, length). A document start clears a row. The age of an entry is not stored: it is
`pos_t − τ_i` at the byte that reads it.

**The value** (by rule; fixed tables of ±1 from the run seed, `T` per byte, `P` per position;
positions past 16 reuse the 16th):

```
s_l(w) = (n − l)^(−1/2) · Σ_{m = l+1 … n} P_{min(m,16)} ⊙ T[w_m]            0 when n = l
```

**The write** is deferred: once per window, after the event loop. Every key of every word end
of the window asks for a cell; of a key's word ends the latest counts.

```
1. κ_i = k for a cell i of C(k):        the key writes there
2. else: i* = the cell of C(k) with the oldest τ among the cells no write of this window has
   taken (an empty cell first; ties: the lower way). Several keys on one cell: the latest
   word end takes it (at one word end the longer prefix)
3. a key that lost in 2 asks once more, as in 2; what loses again is not written
then:  h^K_i* ← s_l(w),   κ_i* ← k,   τ_i* ← pos_e
```

The value replaces the cell, which is the clear on a new key. It is one batched update of
fixed shape (`T · L` slots a row; gathers and `amax` scatters).

**The read**, at every byte `t` inside a word (a letter or digit, or an apostrophe directly
after a letter, which the prefix counts before it is known to join), with `j` bytes so far:

```
k      = (min(j, L), x_1 … x_min(j,L))
i      = the cell of C(k) with κ_i = k, as the window started          (else none)
p_t    = [U_min(j,16) h^K_i ; 1[pos_t − τ_i ≥ 256] ; log(1 + (pos_t − τ_i) / 256)]     0 when none
logits = D([q_t ; u_t ; r_t ; c_t ; p_t])
```

`U_j` is a learned `d × d` map per offset, zero at the start. Learned: `U` (16 d² = 65,536 at
`d` 64) and the decoder's `d + 2` new input columns (33,792): 3,298,105 → 3,397,433 trainable
parameters on the recipe. No gradient enters the cells.

**What a read depends on.** A byte reads entries written in earlier windows of its document
only: no later byte, no earlier document (nothing is read after a document start inside the
window), and no write of its own window, which is at most 255 bytes old and so inside the
carried reader's sight. The read therefore depends on where the windows are cut: an entry
becomes readable at the next window start. Keys, values and word ends do not depend on the
cuts. With `data.align_docs` (the recipe) training and evaluation cut every document at
multiples of the window from its start, so a document's reads are a function of the document.

## Architecture check

From the design memo (its `word` arm), with the user's decision recorded and what stage 1 does.

| Identity element | The design (`word`) | Stage 1 (`bytes`, the control) |
|---|---|---|
| Persistent cells in a fixed sparse graph, V-messages | Kept, extended: keyed cells are persistent graph nodes with fixed in-edges from routed cells | Persistent and carried, but no in-edges and no messages: not built |
| Shared unit bank, per-cell α | Kept: the keyed write runs the same units | Not used: the value is by rule (broken by design) |
| Predict-before-encode, ε as cell input | Kept: ε of the event enters the write | ε is not read by the keyed write; `P` and `L_pred` unchanged |
| Bounded convex gated update, tanh candidate, h in [−1, 1] | Kept, with a clear on a new key and the deferral | No gate: the value replaces the cell and is not bounded to [−1, 1] (broken by design) |
| Router selecting K cells | Kept for the routed cells (K = 12, unchanged). For the keyed cells the candidates are a hash of the key and the read is a tag match. **The identity question: accepted by the user on 22 Nov 2026** | As decided; and the choice among the candidates is by rule (the holder, else the oldest), not the scorer's |
| Summary q decoded by D([q; u]) | Kept: `D` gains one input, `p_t` | The same |
| Not attention over positions | Holds: a fixed-size cell set, O(1) per byte | The same |

The routed memory is untouched: the event loop, `_position`, the compiled event blocks and the
fused event block (`hardware.event_kernel=fused`) are the code they were. The keys and the read
run in the window's eager prologue, the read's map and the write in its eager epilogue, on the
eager, the compiled and the fused path alike.

## Where the cells live

`CellGraphState` is not touched (`state_schema_version` stays 1). The cells ride with the window
carry: `WindowCarry(address, reader, cells)`, `cells` a `WordCellsCarry(word, table, key, when)`.
A window puts the next one into `info` (`word_cells_word`, `_table`, `_key`, `_when`) and
`address_history(cfg, tokens, previous, info)` returns the carry, so the trainer, the evaluation
and every caller that carries the address carry the cells. A checkpoint holds them on the CPU
(`extra["prev_tokens"]["word_cells"]`), and a resumed run continues bit for bit. A carry without
the cells, cells of another shape and a checkpoint written without the key are refused by name.

Statistics, every step: `word_cells_hit` (the share of bytes inside a word that read an entry)
and `word_cells_old` (the share of those entries 256 bytes old or more), means over the step's
windows.

## Scope and refusals

Needs `model_name: hsn_t` with its memory, `model.write_events=word`, `model.word_address`
(`exact | bag`) and `model.reader_carry > 0`. Refused at configuration load, each with its
reason: the HSN, the reader alone and every baseline; `model.memory=false`; per-byte writes or
no word address; `model.reader_carry=0` (the cells ride with the carried reader's carry, and the
deferral assumes its sight); `model.cell_attention_heads > 0` (not built beside `p_t`); an empty
`model.word_contexts`; more ways than cells; a `model.word_cells_*` key moved while the key is
off; any value but `bytes`. `train.tbptt_windows > 1` is accepted (the cells are detached).

## Differences from the design memo

- **The apostrophe.** The memo's simulation split words at apostrophes; the build keeps the
  word address's words, so that a keyed write is one of the model's word events (`don't` is one
  word, keys `d`, `do`, `don`).
- **Conflicts in the batched write.** The memo gives one write per key per window; it does not
  say what happens when two keys of a window ask for one cell. Steps 2 and 3 above are the
  build's. On dev documents (a by-rule simulation on bytes with the memo's words, buckets and
  hash; `key_sim.py`'s rare-word bucket at 256-1023 bytes) the rule keeps the simulated store:
  hit / wrong 0.815 / 0.106 on bio prose (300 documents) and 0.853 / 0.093 on code native
  (80), against 0.784 / 0.122 and 0.833 / 0.103 for the memo's sequential store on the same
  documents (the difference is the deferral: an entry is not overwritten by a word of the
  window that reads it). At most 0.1 % of the key writes find no cell (0.3 to 0.9 % with one
  ask).
- **No scorer choice** among the candidates (stage 2), no level 0 (the previous-word key), no
  in-edges, and `model.word_cells_kappa` is not a key yet (it belongs to candidate 2).
- **The value's capacity.** The memo's budget table calls the `bytes` arm free of the capacity
  haircut; its own section 2.2 measures this code at 0.86 / 0.90 of the letters after the third
  at `d` 64. The control carries that loss.
- A word no longer than its key (`n = l`) stores a zero value: the read then says only that an
  entry exists, through the two age inputs.

## Tests

`tests/test_word_cells.py` (its docstring lists them): the default against main; the rule
against a per-row reference in plain Python; the cuts; what a byte may read; the carry, a
checkpoint and a bit-for-bit resume; the compiled window and the fused block's reference against
the eager window; gradients; statistics; refusals; two CUDA tests on the recipe's CUDA arm.

## Measured (22 Nov 2026)

- **Step time**, the recipe's CUDA arm with the fused event block (bf16, CUDA graphs, batch 32 x
  256, code native, the local RTX 3060 alone; the median over the steps after the first 40):
  44.7 and 45.0 ms without the key, 47.7 and 47.6 ms with it (two runs each, of 220 and 160
  steps; 10th to 90th percentile 43.9-46.7 and 46.7-49.5). The key costs about 2.8 ms a step,
  6 %; the memo's estimate was 1 to 2 ms. Peak memory 1,443 → 1,501 MiB.
- **The store fills** on code native: over steps 21 to 220 `word_cells_hit` is 0.73 to 0.79
  and `word_cells_old` 0.54 to 0.60 (three of four bytes inside a word read an entry, and more
  than half of those entries are 256 bytes old or more).
- **The first 220 training steps** of those two runs (the same seed and batches; training loss
  and next-byte accuracy over steps 201-220): 2.41 nats and 36 % without the key, 1.97 nats and
  51 % with it. The decoder starts to read the store at once. It is early training on one seed
  and no result: a reader this young cannot copy yet, and the question of the arm is what is
  left once it can (the memo: the gain to expect is beyond its sight).
- **The cells on the card** equal the rule on the CPU over the same windows: keys, write
  positions and the word in progress exactly, the values to the last bit of float32 (the card
  rounds `s / sqrt(n)` otherwise in under 1 % of the entries).
- Not run: any training beyond those steps, the swap gate of the memo's stage (c), a run
  resumed on the card.

## Where the code is

- `python/hsn/model/word_cells.py`: `WordCells` (`window`, `write`, `read`, `rates`), the carry.
- `python/hsn/model/hsn.py`: `WindowCarry.cells`, `address_history`, `clone_carry`, `pack_carry`,
  `split_packed_carry`, `packed_word_cells`; `_window_prologue`, `_window_epilogue`,
  `_event_epilogue`; `param_report`. `python/hsn/model/encoder.py`: the decoder's columns.
- `python/hsn/config.py`: the keys, the refusals, `HASH_OMIT_AT_DEFAULT`;
  `python/hsn/experiments/spec.py`: the memory key; `python/hsn/train/memory_plan.py`:
  `word_cells_param_count`; `python/hsn/train/tbptt.py`: the resume and the statistics.

## Stage 2: the HSN's write and candidate 2

Built on 22 Nov 2026 after stage 1's table was used; **untrained**. The question it is built to
answer: can the HSN's own write fill these cells as usefully as the rule does? If only `bytes`
works, the part that helps is a table and not the HSN, which is a decision for the user. So
the write below is the cell update of the identity with nothing tuned toward the table.

Keys (all opt-in; at their defaults every stage 1 arm keeps its outputs, bit for bit on the
machine that wrote the test's fixture and to rounding on another CPU as above, and its hash,
arm view and memory key):

- `model.word_cells_value: bytes | word | cell` (default `bytes`);
  `model.word_cells_gate_bias` (3.0; where `beta_K` starts; read only with `word | cell`).
- `model.word_cells: off | hash | address`; `model.word_cells_kappa` (4.0; read only with
  `address`).
- Spec arms on `hsn_t_memory_words_carry_bal_qk.yaml`:
  - `model.word_cells=hash`, `model.word_cells_value=word` (or `cell`);
  - `model.word_cells=address`, `model.word_cells_n=256`, `model.word_cells_value=word` (or
    `cell`); the default of `word_cells_n` stays 1,024, so the arm spells the memo's 256;
  - the cross-window gradient: `train.tbptt_windows=3`, `train.grad_accum=3`,
    `hardware.compile_mode=default` (a segment cannot run under CUDA graphs); its detached
    twin is `train.grad_accum=3` alone.

### The write (`word`, `cell`)

Deferred as in stage 1: once per key per window, after the event loop, with the model's values
at the key's last word end `e` of the window (`u_e`, the error `eps_e` as the cell reads it,
the scorer's scalars at `e`, the routed cells as event `e` left them).

```
1. kappa_i = k for a cell i of C(k):   the key writes there                        (by rule)
2. else: i* = the scorer's best cell of C(k) among the cells no write of this window has taken:
   max_j of its logits on [u_e ; eps_e ; h^K_i ; age_i ; the event's scalars], ties to the lower
   way. Several keys on one cell: the latest word end takes it (the longer prefix)
3. a key that lost in 2 asks once more, as in 2; what loses again is not written
then, for the cell i* of key k = (l, ..) of word w:
   h      = h^K_i*, or 0 when kappa_i* != k                         (the clear on a new key)
   m      = sum_{j in N(i*)} a_{i*j} V h_{j,e}                       D_g fixed in-edges from routed cells
   v      = RMSNorm([u_e + V_s s_l(w) ; eps_e ; h ; m])              cell: without V_s s_l(w)
   cand   = tanh(alpha * RMSNorm_g(W_out F_j*(v)))                   j* = argmax_j of the cell's logits
   b      = sigmoid(B v + beta + beta_K)
   h^K_i* <- (1 - b) * h + b * cand ;   kappa_i* <- k ;   tau_i* <- pos_e
```

- `RMSNorm`, the units `F`, `W_out`, `RMSNorm_g`, `V`, the gate `B` with its bias `beta` and the
  scorer are the routed cells' own modules. New parameters: the in-edge logits (`N_s x D_g`,
  zero at the start, normalised as `model.edge_norm`), `beta_K` (`d`, starts at 3) and, for
  `word`, `V_s` (`d x d`, `model.state_init`): 4,160 (`cell`) and 8,256 (`word`) at the
  recipe's sizes, 3,401,593 and 3,405,689 trainable parameters in all.
- `alpha` is 1 forward and carries the straight-through gradient of the choice, as in a
  routed slot (`train.unit_credit` for the unit; the cell against the midpoint to the best free
  candidate it was preferred to, when there was one). In evaluation it is the constant 1.
- The scorer's features of a keyed cell: the two running averages and the address features
  are zero, and the age is `log(1 + min(age, 4096) / 256)` with the age in bytes since the
  cell's last write (a cell that holds nothing: 4,096). `train.feedback_detach`'s `router` cut
  applies as it does to a routed cell (the features are constants in the backward pass).
- The read is stage 1's (the tag match, `U`, the two age inputs). The cells stay in `[-1, 1]`.

### The gradient into the write

A write is read from the next window on, so with every window detached (the default) no loss
reaches it: `V_s`, `beta_K` and the in-edge logits then stay at their start for the whole run,
and the write runs on the shared units as the routed path trains them. With
`train.tbptt_windows = K > 1` the trainer carries the cells with their gradient inside a
segment (`address_history(..., attached=True)`; the last window of a segment hands them on
detached), and the later windows' reads train the write's own parameters, the units, the gate,
`W_out`, `V`, the scorer (through `alpha`) and, through `u_e`, `S` and the reader. The units a
keyed write ran count as active for lazy AdamW in the windows whose cells stay attached.

### Candidate 2 (`model.word_cells=address`)

No hash and no tag. Every cell has a fixed address `A_i` (drawn as A5's cell addresses), and
`W_l(k)` is the exact word code (`model.word_address=exact`: A-Z folded, one byte reads A5's
byte code) of the prefix `w_1 .. w_l`.

```
rank_i = max_j logit_ij + kappa * sqrt(d) * <W_l(k), A_i>           logit: the scorer's, as above
write:  the best-ranked cell of all N_s (K_s = 1 per level), by the turns 2 and 3 above;
        the cell is updated as above, without a clear
read:   at every byte inside a word, the K_r = 2 best-ranked cells by the values at that byte
        and the code of the prefix so far (level min(j, L)); nothing is written
p_t   = [U_min(j,16) (h_1 + h_2) / 2 ; the means of 1[age >= 256] and log(1 + age / 256)
         over the read cells that hold a write]
```

The read's selection carries the straight-through weight of its rank in training. `eps` at a
byte that is not an event is `z_t` less the prediction of the summary before `t`.

### Paths

All three arms run on the eager, the compiled and the fused event loop
(`hardware.event_kernel=fused`), and with `train.tbptt_windows > 1` on each. The write and the
reads are eager code behind the loop on every path. The event loop and the kernel are not
edited: the compiled blocks hand on the cells of every slot (the output the attention read of
the cells already had), and the fused block's Python wrapper takes them from its tape (the
state the next slot read).

### Differences from the design memo

- **The messages read the routed cells as values.** No gradient passes from a keyed cell into
  the routed cells through `m` (`V` and the in-edge weights are trained by it). The fused
  block's reverse sweep takes a cotangent at a slot's read-out and at the block's last state
  only, so giving `m` that gradient needs a kernel change; the unfused paths cut it too, so
  that the three paths are one model. The keyed cells reach the routed core's training
  through the shared units, gate, `W_out`, `V` and scorer, and through `u_e`.
- **`beta_K` starts at 3, as the memo writes it, on top of the cell's own gate bias.** With the
  recipe's `model.gate_bias_init = -3` a keyed gate therefore starts near `sigmoid(0) = 0.5`,
  not near 0.95. The memo's "a keyed write takes the cell" needs a start of 6 there, which
  `model.word_cells_gate_bias=6` gives (a key the memo does not have; the default is the
  memo's 3). Without the cross-window gradient `beta_K` never moves, and the keyed gate
  follows the routed cells' bias. `word_cells_gate` in the step statistics is the mean keyed
  gate.
- **The choice among the candidates** is by the scorer in steps 2 and 3 only; a key that a
  cell holds goes there by rule (the memo's rule). `alpha` carries the cell's straight-through
  weight beside the unit's, which the memo does not spell out.
- **The age feature** of the scorer is defined here (the memo: "age among them").
- **Candidate 2:** the age inputs of `p_t` are means over the read cells that hold a write; a
  cell is never cleared (there is no tag to compare); the prior's code folds the case, as the
  word address does, where the hashed keys are the bytes as written; one write per key per
  window and the conflict rule are stage 1's (the key as an integer is used for that and
  nowhere else). `model.word_cells=address` needs a learned value: with `bytes` it is refused.
- Not built: level 0 (the previous word's key), two cells an entry.

### Refusals (stage 2)

`word | cell` need `model.scorer=linear` and `model.routing=topk` (the write splits the scorer's
linear map by feature) and no `model.ablate_shared_u`. `address` needs
`model.word_address=exact` and `word | cell`, and refuses a moved `model.word_cells_ways`;
`hash` refuses a moved `model.word_cells_kappa`, and `bytes` a moved
`model.word_cells_gate_bias`.

### Statistics (stage 2)

Beside `word_cells_hit` and `word_cells_old`: `word_cells_gate` (the mean gate of the window's
keyed writes) and, with `address`, `word_cells_prior` (the share of the keyed writes that took
the cell the address prior alone ranks first: 1.0 means the selection is the soft hash).

### Tests (stage 2)

`tests/test_word_cells_write.py` (its docstring lists them) and stage 1's tests with the arm as
a parameter: `bytes` against d3537f4 (`tests/fixtures/word_cells_bytes_d3537f4.pt`: names,
weights, four carried windows, gradients, the recipe's ids); the write and candidate 2's read
against a reference in plain Python that scores with the scorer's own map; the gradient
through the carried cells, attached and detached; the trainer's segments; the compiled window
and the fused block's reference against the eager trainer (also across a segment); a resume;
on the card bf16 steps of the recipe's arm on both event loops with and without segments, and
the kernels against the compiled blocks in fp32.

Run on 22 Nov 2026 at the stage 2 commit: the CPU suite with the card hidden (3,163 passed,
560 skipped); on the card the ten CUDA tests of `tests/test_word_cells.py` and 45 existing CUDA
tests around what stage 2 touches (the fused block and its trainer, the compiled window, the
carried reader, the round products, the per-byte speed keys, reach dropout), all passed.

### Measured (stage 2, 22 Nov 2026)

Timing runs only: the recipe's CUDA arm with the fused event block on code native, batch 32 x
256, bf16, the local RTX 3060 alone, seed 0; the median over the steps after the first 40,
statistics steps left out (`~/hsn-experiments/wcells-stage2/`: `step_time.py`, `time_*.json`).

| Arm | Step | Peak memory |
|---|---|---|
| no key (stage 1's measurement) | 44.7 - 45.0 ms | 1,443 MiB |
| `hash`, `bytes` (220 steps; stage 1: 47.6 - 47.7) | 47.9 ms | 1,501 MiB |
| `hash`, `cell` (220 steps) | 52.1 ms | 1,578 MiB |
| `hash`, `word` (eight runs of 150 to 220 steps; one of 1,500: 52.7) | 51.9 - 52.5 ms | 1,577 MiB (2,715 after 1,500 steps) |
| `address`, `word`, 256 cells (220 steps; 1,500 steps: 59.6) | 59.3 ms | 1,688 MiB (2,917 after 1,500 steps) |
| `hash`, `word`, `train.tbptt_windows=3` (130 steps of three windows, compile default) | 160.1 ms a step, 53.4 a window | 3,281 MiB |
| `address`, `word`, 256 cells, `train.tbptt_windows=3` (130 steps) | 181.7 ms a step, 60.6 a window | 3,594 MiB |

- The HSN's write costs 4.4 ms over the table (7.5 over no key; the memo's estimate was 3 to
  6), candidate 2 another 7 (its read scores 256 cells at every byte). With the fused block
  the three-window step is 160 ms, against the 250 to 280 the memo took from the unfused
  recipe.
- **The keyed gate starts half open**, as the note on `beta_K` says: `word_cells_gate` is
  0.51 at the first step. It rises to 0.75 to 0.78 within 130 to 220 steps in every arm, with
  and without the cross-window gradient (the routed cells' gate moves it).
- `address`: 0.91 to 0.97 of the bytes inside a word read a cell that holds a write, 0.80 of
  those reads are 256 bytes old or more (the two cells are read whatever was written there:
  there is no tag), and 0.79 to 0.83 of the writes take the cell the address prior alone ranks
  first, from the first step on (a cell already taken in the window sends a key elsewhere).
- **The first steps are no result**, but they differ from the table's: the mean training loss
  over steps 201 to 220 is 1.96 nats with `bytes` (stage 1: 2.41 without the key, 1.97 with
  it) and 2.33 to 2.35 with `word`, `cell` and `address` without the cross-window gradient.
  The decoder reads the table at once; what the HSN's write stores is of little use to it
  this early. One seed, 220 steps.
- `beta_K` stays at 3.0 without the cross-window gradient and has moved to 3.02 after 130
  steps with it; the cells stay within [-1, 1]; after 220 steps 26 % of the 1,024 hashed
  cells of a row hold a write, and 60 to 64 % of the 256 addressed ones.
- **One timing run failed and the failure was not reproduced.** The first `word` run (CUDA
  graphs, fused block, started right after the `bytes` run) stopped after 146 s with
  `cudaErrorStreamCaptureInvalidated` at the end of a CUDA graph capture. My job script kept
  only the last lines, so which capture it was (the compiled blocks' or the kernels') is not
  known. Eight further `word` runs (one with an empty compile cache, as that run partly had;
  one of 1,500 steps, with 15 statistics steps and 45 captures of the kernels) and the `cell`
  and `address` runs finished. Whether stage 2 can cause it is open.
- Not run: any training beyond those steps, a swap test, a run resumed on the card.

### For a swap test of these arms

- `swap_eval.py` and `transplant_wc.py --what keyed` read the carry, whose layout is stage
  1's (`word`, `table`, `key`, `when`), so they run as they are on a tree at this commit. With
  `address` the keys are all empty (-1) and the exchange of `table` and `when` is the whole
  store.
- A transplant of the keyed cells exchanges what earlier writes left. With `word | cell` a
  later write to a held key also reads the transplanted cell (the convex update), which the
  by-rule arm's does not.
- `--what hsn` (the routed cells) now also changes what later keyed writes read, through `m`.

## Trained (23 Nov 2026)

All runs: `hsn_t_memory_words_carry_bal_qk.yaml` with the field's data and word contexts, the
local RTX 3060, seed 0, one run each. Bits are dev bits per byte, accuracy next-byte accuracy,
step times alone on the card. **Swap Δ** (`links_probe/swap_eval.py`): the extra bits on the
bytes after a target's first occurrence when the carry is exchanged with another document's,
on targets 257 to 1,023 bytes back (400 targets), with a paired bootstrap of 4,000 draws;
"share of table" is Δ over the same-schedule table's Δ. **Keyed transplant**
(`transplant_wc.py --what keyed`): Δ when only the keyed cells are exchanged. The specs are
`~/hsn-experiments/remote/specs/fields_9k_wcells_*.yaml` and `fields_27k_wcells_*.yaml`;
results, logs and scoring under `~/hsn-experiments/wcells-runs/`.

Schedules: **X3** = `hardware.compile_mode=default train.grad_accum=3
train.tbptt_windows=3` (the cross-window gradient into the write); **G3** = the same with
`train.tbptt_windows=1` (each window detached). The 27k bar is memory-off 160 x 8 at 27k steps
(code native 0.994 / 80.52, bio prose 1.282 / 73.32).

### Stage 2 screens (3,000 steps x 3 windows)

Compare within this schedule only. The code native arms with X3 ran out of memory on the fused
event block (fixed by 2b886b3 and 89835a4, `docs/wev_fused_event.md`) and ran on
`hardware.event_kernel=compiled`; their step times are not the fused ones.

| Set | Arm | Bits / acc | Swap Δ | Share of table | Keyed transplant | Step (3 windows) |
|---|---|---|---|---|---|---|
| bio prose | table (`bytes`), G3 | 1.397 / 71.20 | +0.953 | 1.00 | | 0.144 s |
| bio prose | **`word`, X3** | 1.400 / 71.09 | +0.942 | 0.99 | 0.944 | 0.171 s |
| bio prose | `word`, G3 | 1.438 / 70.34 | +0.254 | 0.27 | | 0.158 s |
| bio prose | `address`, X3 | 1.422 / 70.63 | +0.529 | 0.56 | | 0.194 s |
| bio prose | no key, X3 | 1.444 / 70.15 | +0.002 | | | 0.138 s |
| code native | table (`bytes`), G3 | 1.121 / 78.54 | +0.784 | 1.00 | | 0.145 s |
| code native | **`word`, X3** (compiled) | 1.108 / 78.75 | +0.684 | 0.87 | 0.685 | 0.316 s |
| code native | `word`, G3 | 1.152 / 77.90 | +0.131 | 0.17 | | 0.160 s |
| code native | `address`, X3 (compiled) | 1.142 / 78.11 | +0.274 | 0.35 | 0.274 | 0.322 s |
| code native | no key, X3 (compiled) | 1.163 / 77.62 | +0.004 | | | 0.276 s |

- The HSN's write reaches the table's recall only with the cross-window gradient (X3: 0.99 bio,
  0.87 code; detached: 0.27, 0.17).
- Candidate 2 (`address`) is weaker on both sets (0.56, 0.35) and in bits.
- The cross-window gradient without keyed cells (candidate 3) gives no recall.

### The 27k-window run (9,000 steps x 3 windows, fused event block)

| Set | Arm | Bits / acc | Swap Δ | Share of table | Keyed transplant | Step (3 windows) |
|---|---|---|---|---|---|---|
| code native | **`word`, X3** | **0.971 / 80.98** | +0.734 | 1.07 | 0.727 | 0.190 s |
| code native | table (`bytes`), G3 | 0.988 / 80.75 | +0.683 | 1.00 | 0.680 | 0.151 s |
| code native | memory-off 160 x 8, `grad_accum=3` | 1.029 / 79.93 | 0.000 | | | 0.090 s |
| code native | stage 1 table, 27k steps x 1 window | 0.976 / 81.00 | +0.665 | 0.97 | 0.669 | |
| bio prose | **`word`, X3** | **1.244 / 74.17** | +0.908 | 1.09 | 0.904 | 0.172 s |
| bio prose | table (`bytes`), G3 | 1.251 / 74.06 | +0.835 | 1.00 | 0.834 | 0.145 s |
| bio prose | memory-off 160 x 8, `grad_accum=3` | 1.313 / 72.72 | 0.000 | | | 0.086 s |
| bio prose | stage 1 table, 27k steps x 1 window | 1.244 / 74.20 | +0.846 | 1.01 | 0.844 | |

- **The HSN's own write passes the 27k bar** on both sets: 0.023 bits better on code native,
  0.038 on bio prose (accuracy +0.46 and +0.85 points), and beats memory-off on the same
  schedule by 0.058 and 0.069 bits.
- **It ties the table in bits** (0.017 and 0.007 better on one seed; the recipe is not
  bit-reproducible from run to run, so no claim that it beats the table is made) and recalls
  slightly more beyond 256 bytes (paired Δ minus the table's: +0.051 [+0.003, +0.096] code,
  +0.072 [+0.025, +0.121] bio). The keyed cells carry the whole of it (transplant 0.727 of
  0.734, 0.904 of 0.908).
- **It costs 19 to 26 % a step over the table** (0.190 against 0.151 s, 0.172 against 0.145).
- Memory-off 160 x 8 runs with `hardware.baseline_compile=default` under `train.grad_accum=3`
  (reduce-overhead's CUDA graphs refuse it); its step is not comparable with the HSN-T arms'
  (another speed class).

## The recipe (26 Nov 2026)

`configs/experiments/hsn_t_memory_words_carry_bal_qk_write.yaml` (the user's decision of 26 Nov
2026: "lets make this the recipe") is `hsn_t_memory_words_carry_bal_qk.yaml` with
`model.word_cells=hash`, `model.word_cells_value=word`, `train.tbptt_windows=3` and
`train.grad_accum=3` (X3 above), 3,405,689 trainable parameters. Its CUDA arm's lines are
`profile=rtx3060`, `hardware.compile_mode=default` (a segment cannot run under CUDA graphs),
`hardware.graph_alias_index=true`, `hardware.message_gradients=state`,
`hardware.round_products=merged`, `hardware.event_kernel=fused` and
`hardware.reader_compile=default` (the compiled reader of PR #116, `docs/wcells_speed.md`).
`model.word_contexts` stays a data line of each set. The header gives the kernel build and where
each run came from; `tests/test_hsn_t_memory_words_carry_bal_qk_write_recipe.py` pins the file to
its parent and to the measured arms (`5a3d0954ca98e44c` with the compiled reader,
`69e767e8700385e8` without it).

All runs: 27k windows (9,000 steps x 3 windows for the HSN write, 27,000 x 1 for the others),
batch 32 x 256, seed 0 (seed 1 where said), alone on the local RTX 3060; dev bits per byte /
next-byte accuracy %. The bar is memory-off 160 x 8 at 27k steps. TXL-w is Transformer-XL widened to 3.43M (d 256, 4
blocks, 4 heads, MLP 1088); GDN-w is Gated DeltaNet widened to 3.41M (d 224, 4 blocks, 4 heads x
42). Specs: the HSN write `fields_27k_wcells_word` (code native, bio prose) and
`fields_27k_wcells_other_word` (the other five); the bar `fields_27k_cap` and
`fields_27k_wcells_other_x8`; TXL-w `fields_27k_goal_txlw`; GDN-w `fields_27k_goal_gdnw`.

| Set | HSN write | GDN-w | TXL-w | Bar |
|---|---|---|---|---|
| code native | 0.9708 / 80.98 | 0.9491 / 80.93 | 0.9646 / 80.92 | 0.9941 / 80.52 |
| bio prose | 1.2436 / 74.17 | 1.2496 / 73.72 | 1.2414 / 74.12 | 1.2824 / 73.32 |
| code prose | 1.2389 / 75.52 | 1.1900 / 76.06 | 1.2247 / 75.70 | 1.2960 / 74.53 |
| chem prose | 1.2553 / 74.61 | 1.2273 / 74.78 | 1.2852 / 73.84 | 1.2714 / 74.28 |
| phys prose | 1.1889 / 75.22 | 1.1970 / 74.92 | 1.1929 / 75.00 | 1.2006 / 74.94 |
| phys native | 1.3534 / 73.22 | 1.3435 / 72.79 | 1.3425 / 73.11 | 1.3690 / 72.63 |
| chem native (SMILES) | 0.8745 / 78.52 | 0.8416 / 79.28 | 0.8615 / 78.88 | 0.8622 / 78.85 |
| mean | 1.1608 / 76.03 | 1.1426 / 76.07 | 1.1590 / 75.94 | 1.1822 / 75.58 |
| ms a window alone (run medians) | 54 - 61; 45.9 with the compiled reader (code native) | 60 | 19 | 29 |

- **The HSN write is better than the bar on six of the seven sets** (all but chem native), in
  bits and in accuracy.
- Bits and accuracy rank differently on code native, bio prose and phys native: the HSN write
  has the best accuracy there, GDN-w (code native) and TXL-w (bio prose, phys native) the best
  bits.
- A step of the HSN write is 0.162 to 0.183 s (three windows); 0.1378 s with the compiled reader
  on code native.
- **The compiled reader** (spec `fields_27k_wcells_rcomp`, tree 115cbaf; code native, seed 0, one
  run each): 0.9711 / 80.99 against 0.9708 / 80.98 without it; first mentions 73.87 against
  73.81, rare repeats 256-1023 bytes back 80.03 against 80.25, 1024+ bytes back 76.22 against
  76.39. No difference is claimed either way.
- **Seed 1**, the HSN write against the bar (specs `fields_27k_wcells_other_word_s1`,
  `fields_27k_wcells_other_x8_s1`): phys native 1.3605 / 73.18 against 1.3796 / 72.52, chem
  prose 1.2523 / 74.68 against 1.2684 / 74.35, phys prose 1.1933 / 75.13 against 1.1978 /
  74.99, chem native 0.8736 / 78.56 against 0.8619 / 78.85.

### Recall by distance

Accuracy %, the four models scored on the same dev text (the first 6M bytes at most;
`~/hsn-experiments/wcells-runs/swap/goal_scores.json` and `goal_scores_gdn.json`), HSN write /
GDN-w / TXL-w / bar:

| Set | Rare repeats 1024+ bytes back | First mentions |
|---|---|---|
| code native | 76.4 / 71.8 / 70.0 / 69.7 | 73.8 / 75.3 / 75.0 / 74.9 |
| bio prose | 81.4 / 75.6 / 71.6 / 71.1 | 76.6 / 78.5 / 77.5 / 77.1 |
| code prose | 73.5 / 69.3 / 65.0 / 62.8 | 74.3 / 76.2 / 75.4 / 74.1 |
| chem prose | 68.0 / 59.7 / 56.8 / 57.0 | 73.5 / 76.7 / 75.3 / 75.5 |
| phys prose | 80.0 / 73.7 / 71.9 / 71.5 | 79.6 / 81.4 / 80.3 / 80.1 |
| phys native | 64.7 / 55.5 / 54.0 / 53.8 | 72.6 / 74.5 / 73.9 / 73.8 |

- On rare repeats 1024+ bytes back the HSN write is the best of the four on all six sets, 4.2 to
  9.2 points over the next (GDN-w on each).
- Chem native has no row: its scored text holds 25 rare repeats 1024+ bytes back. Its first
  mentions are 75.3 / 76.1 / 75.6 / 75.7.

### What it loses, and what is open

- **GDN-w is better on the mean in bits**, by 0.018 (1.1426 against 1.1608; accuracy 76.07
  against 76.03), and on code prose, chem prose and chem native in both measures, at about the
  HSN write's step time (60 ms a window against 54 to 61).
- **TXL-w ties on the mean in bits** (1.1590 against 1.1608) and runs 2.4 to 3.2 times as fast
  (19 ms a window against 45.9 with the compiled reader on code native and 54 to 61 without).
- **Chem native (SMILES) is worse than the bar on both seeds**, by 0.012 bits on each.
- **First mentions: the HSN write is the worst of the four on every set but code prose**, where
  it is above the bar (74.3 against 74.1) and under GDN-w and TXL-w. The loss is under
  investigation (another agent, branch `claude/first-mention`); it is open.
- One seed for the comparisons with TXL-w and GDN-w. Their learning rates are their 2M ones
  (TXL-w 1e-3, GDN-w 2e-3), not tuned at this size.
- One accuracy run with the compiled reader (code native, seed 0); the other six sets ran
  without it.

## The reader-shift recipe (28 Nov 2026)

`configs/experiments/hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml` (the user's decision of 28
Nov 2026: "make it a new recipe") is the recipe above with the size-matched reader shift of the
first-mention investigation (`docs/first_mention.md`, "Follow-up: the size-matched reader"):
`model.reader_layers=7`, `model.reader_rotary_pairs=[20,20,20,20,20,20,0]`,
`model.reader_qk_norm=[false,false,false,false,false,false,true]` (the recipe's pattern: only the
top block unrotated, only its queries and keys normalised) and `model.n_units=2`. 3,344,267
trainable parameters, 61,422 (1.8 %) fewer than the recipe's 3,405,689: the reader 1,278,480 ->
2,206,320, the unit bank 1,315,328 -> 328,832, the scorer's unit outputs 3,688 -> 922. The bank
holds two units, not eight; it is still the shared bank with its α mix, and the cells, the
graph, the messages, ε, the gate, the router's K = 12 and q, the keyed cells and the decoder D
are the recipe's. Its CUDA arm's lines are the recipe's (with `hardware.reader_compile=default`);
`model.word_contexts` stays a data line of each set. The header gives where each run came from;
`tests/test_hsn_t_memory_words_carry_bal_qk_write_r7u2_recipe.py` pins the file to the recipe and
to the measured arms (`8ad2ae49e2f57f7a`, code native without the compiled reader;
`dcfded8be9f7f36e`, bio prose with it).

Runs as in "The recipe (26 Nov 2026)": 27k windows (9,000 steps x 3 windows for the HSN-T arms,
27,000 x 1 for the others), batch 32 x 256, seed 0, alone on the local RTX 3060; dev bits per
byte / next-byte accuracy % on the whole dev set. The reader shift: specs `fields_27k_fm_shift`
(code native, chem prose; without the compiled reader) and `fields_27k_fm_shift_all` (the other
five sets with `hardware.reader_compile=default`; seed 1 on code native and chem prose without
it), tree 115cbaf, in `~/hsn-experiments/first-mention`. The other columns are the section
above's runs, all without the compiled reader (on code native the recipe with it tied: 0.9711 /
80.99 against 0.9708 / 80.98).

| Set | Reader shift (160 x 7, 2 units) | Recipe (HSN write, 160 x 4, 8 units) | GDN-w | TXL-w | Bar |
|---|---|---|---|---|---|
| code native | 0.9328 / 81.66 | 0.9708 / 80.98 | 0.9491 / 80.93 | 0.9646 / 80.92 | 0.9941 / 80.52 |
| bio prose | 1.2102 / 74.82 | 1.2436 / 74.17 | 1.2496 / 73.72 | 1.2414 / 74.12 | 1.2824 / 73.32 |
| code prose | 1.2095 / 76.06 | 1.2389 / 75.52 | 1.1900 / 76.06 | 1.2247 / 75.70 | 1.2960 / 74.53 |
| chem prose | 1.2293 / 75.12 | 1.2553 / 74.61 | 1.2273 / 74.78 | 1.2852 / 73.84 | 1.2714 / 74.28 |
| phys prose | 1.1607 / 75.77 | 1.1889 / 75.22 | 1.1970 / 74.92 | 1.1929 / 75.00 | 1.2006 / 74.94 |
| phys native | 1.3130 / 73.83 | 1.3534 / 73.22 | 1.3435 / 72.79 | 1.3425 / 73.11 | 1.3690 / 72.63 |
| chem native (SMILES) | 0.8611 / 78.81 | 0.8745 / 78.52 | 0.8416 / 79.28 | 0.8615 / 78.88 | 0.8622 / 78.85 |
| mean | 1.1309 / 76.58 | 1.1608 / 76.03 | 1.1426 / 76.07 | 1.1590 / 75.94 | 1.1822 / 75.58 |
| ms a window alone (run medians) | 52 - 56 with the compiled reader; 61 - 63 without (code native, chem prose) | 54 - 61; 45.9 with the compiled reader (code native) | 60 | 19 | 29 |

- **The reader shift is better than the recipe on all seven sets in both measures**: by 0.013
  to 0.040 bits (mean 0.030) and 0.29 to 0.68 points.
- **Against the bar it is better on six sets; chem native is a tie** (0.8611 / 78.81 against
  0.8622 / 78.85; the recipe was 0.012 bits behind there).
- **Against GDN-w it is better on the mean** (1.1309 against 1.1426 bits, 76.58 against 76.07 %)
  and on four sets in both measures. GDN-w is better in bits on code prose and chem native (by
  0.0195 on each) and in accuracy on chem native (79.28 against 78.81); code prose ties in
  accuracy (76.06 each), and chem prose is a tie in bits (1.2273 against 1.2293) and the reader
  shift's in accuracy (75.12 against 74.78): bits and accuracy rank them differently there.
- Against TXL-w it is better in bits on all seven sets; on chem native only by 0.0004, a tie,
  and TXL-w has the better accuracy there (78.88 against 78.81).
- A step is 0.1556 to 0.1694 s with the compiled reader (bio prose 0.1558, code prose 0.1578,
  phys prose 0.1556, phys native 0.1599, chem native 0.1694) and 0.1825 (code native) and
  0.1884 s (chem prose) without it. The recipe on the same tree (`docs/wcells_speed.md`): 0.1384
  on bio prose with the compiled reader, 0.1508 on code native without it.
- **Seed 1** (code native and chem prose, without the compiled reader): code native 0.9455 /
  81.45 (seed 0 0.9328 / 81.66); chem prose 1.2251 / 75.20 (seed 0 1.2293 / 75.12) against the
  recipe's seed 1 1.2523 / 74.68 and the bar's 1.2684 / 74.35.

### Recall by distance (reader shift)

Accuracy %, the same dev text as above (the first 6M bytes at most;
`~/hsn-experiments/first-mention/fm_summary.py` and `wcells-runs/swap/goal_scores_gdn.json`),
reader shift / recipe / GDN-w / TXL-w / bar:

| Set | First mentions | Rare repeats 1024+ bytes back |
|---|---|---|
| code native | 74.78 / 73.81 / 75.33 / 75.04 / 74.91 | 77.49 / 76.39 / 71.81 / 69.95 / 69.72 |
| bio prose | 77.50 / 76.63 / 78.51 / 77.46 / 77.08 | 82.45 / 81.39 / 75.58 / 71.61 / 71.11 |
| code prose | 74.91 / 74.32 / 76.20 / 75.36 / 74.12 | 74.39 / 73.48 / 69.34 / 65.01 / 62.80 |
| chem prose | 74.28 / 73.53 / 76.68 / 75.25 / 75.46 | 69.02 / 67.95 / 59.66 / 56.81 / 57.01 |
| phys prose | 80.22 / 79.57 / 81.43 / 80.32 / 80.06 | 81.56 / 79.95 / 73.67 / 71.93 / 71.52 |
| phys native | 73.11 / 72.60 / 74.49 / 73.85 / 73.75 | 67.30 / 64.67 / 55.46 / 53.98 / 53.84 |
| chem native (SMILES) | 75.51 / 75.32 / 76.11 / 75.60 / 75.68 | (25 such bytes: no row) |
| mean | 75.76 / 75.11 / 76.96 / 76.13 / 75.87 | |

- **First mentions rise on every set against the recipe**, by 0.19 (SMILES) to 0.97 points (code
  native), mean 0.65; the recipe's mean gap to the bar, 0.75 points, is 0.11 now.
- **Rare repeats 1024+ bytes back rise too**, by 0.91 to 2.63 points: the smaller bank costs no
  recall. The reader shift is the best of the five there on all six sets, 5.1 to 11.8 points over
  the better of GDN-w and TXL-w (GDN-w on each). Rare repeats 256-1023 bytes back are better than
  the recipe's on all seven sets.
- Seed 1: first mentions 74.40 on code native (seed 0 74.78) and 74.28 on chem prose (seed 0
  74.28; the recipe's seed 1 73.58, the bar's 75.41).

### What it loses, and what is open

- **GDN-w is still better on first mentions on every set**, by 0.55 to 2.40 points (mean 1.20).
  **TXL-w is better on six of the seven** (all but bio prose, by 0.09 to 0.97), and **the bar on
  four** (code native -0.13, chem prose -1.18, phys native -0.64, chem native -0.17; mean 75.76
  against 75.87).
- **GDN-w is better in bits on code prose and chem native** (by 0.0195 on each); chem prose is a
  tie.
- **GDN-w still leads rare repeats 256-1023 bytes back on code native** (82.18 against 80.98) and
  **code prose** (79.68 against 78.06).
- **A step is about 13 % slower than the recipe's with the compiled reader** (bio prose 0.1558
  against 0.1384 s) **and about 21 % slower without it** (code native 0.1825 against 0.1508).
  TXL-w runs about 2.8 times as fast a window (19 ms against 52 to 56).
- **The bank of units is 2** (the recipe's is 8): the cells have two units to choose from. A
  reader of eight blocks would fit only with a bank of one (3,488,670 parameters).
- **One seed on five sets.** Code native's seed pair differs by 0.013 bits (0.012 on the scorer's
  text) and 0.38 points of first mentions, more than the earlier seed pairs of the recipe and the
  bar (0.0003 to 0.011 bits on the whole dev set, 0.00 to 0.15 points of first mentions).
- A reader 160 x 6 with a bank of 4 units (3,364,741 parameters) is under test.
- One seed for the comparisons with TXL-w and GDN-w, at their 2M learning rates.

## Fair baselines (29 Nov 2026)

The comparisons above ran TXL-w and GDN-w at their 2M learning rates (TXL-w 1e-3, GDN-w 2e-3)
on one seed ("What it loses, and what is open"). This section gives a learning-rate check, both
seeds of both baselines at the chosen rates, the reader shift's seed 1 on the five other sets
and the 6-block reader that was under test. Runs as above: 27k windows (9,000 steps x 3 windows
for the HSN-T arms, 27,000 x 1 for the baselines), batch 32 x 256, alone on the local RTX 3060;
dev bits per byte / next-byte accuracy % on the whole dev set.

### The learning-rate check

Code native and chem prose, seed 0. The rule: the lowest mean bits over the two sets. TXL-w's
1e-3 and GDN-w's 2e-3 rows are the runs of the tables above.

| Learning rate | TXL-w code native | TXL-w chem prose | TXL-w mean bits | GDN-w code native | GDN-w chem prose | GDN-w mean bits |
|---|---|---|---|---|---|---|
| 2.5e-4 | 0.9818 / 80.66 | 1.2817 / 73.95 | 1.1318 | 0.9520 / 80.99 | 1.2499 / 74.38 | 1.1010 |
| 5e-4 | 0.9609 / 80.99 | 1.2815 / 73.91 | 1.1212 | 0.9318 / 81.35 | 1.2280 / 74.79 | 1.0799 |
| 1e-3 | 0.9646 / 80.92 | 1.2852 / 73.84 | 1.1249 | 0.9386 / 81.18 | 1.2266 / 74.84 | 1.0826 |
| 2e-3 | 0.9946 / 80.48 | 1.3077 / 73.43 | 1.1512 | 0.9491 / 80.93 | 1.2273 / 74.78 | 1.0882 |
| 4e-3 | - | - | - | 0.9524 / 80.86 | 1.2587 / 74.31 | 1.1056 |

- **Chosen: TXL-w 5e-4 (mean 1.1212) and GDN-w 5e-4 (mean 1.0799).** Both are bracketed: the
  next rate down is worse (1.1318 and 1.1010). GDN-w's 1e-3 is 0.0027 behind (1.0826), a gap
  inside the seed spread below, and is the better of the two on chem prose (1.2266 against
  1.2280).

### Seven sets, two seeds

The baselines at 5e-4, seeds 0 and 1. The reader shift's seed 0, and its seed 1 on code native
and chem prose, are the section above's runs; its seed 1 on the other five sets is new (spec
`fields_27k_fm_shift_all`, with the compiled reader). Two-seed means:

| Set | Reader shift | GDN-w 5e-4 | TXL-w 5e-4 |
|---|---|---|---|
| code native | 0.9392 / 81.56 | 0.9514 / 80.95 | 0.9578 / 81.07 |
| bio prose | 1.2096 / 74.83 | 1.2667 / 73.38 | 1.2368 / 74.23 |
| code prose | 1.2067 / 76.11 | 1.2190 / 75.53 | 1.2193 / 75.84 |
| chem prose | 1.2272 / 75.16 | 1.2369 / 74.62 | 1.2610 / 74.37 |
| phys prose | 1.1621 / 75.75 | 1.1880 / 75.06 | 1.1851 / 75.20 |
| phys native | 1.3252 / 73.76 | 1.3459 / 72.78 | 1.3576 / 72.83 |
| chem native (SMILES) | 0.8615 / 78.80 | 0.8426 / 79.28 | 0.8626 / 78.85 |
| mean | 1.1331 / 76.56 | 1.1501 / 75.94 | 1.1543 / 76.05 |
| ms a window alone (run medians) | 52 - 56 with the compiled reader; 61 - 63 without (code native, chem prose) | 60 | 19 |

Each seed:

| Set | Reader shift s0 | Reader shift s1 | GDN-w s0 | GDN-w s1 | TXL-w s0 | TXL-w s1 |
|---|---|---|---|---|---|---|
| code native | 0.9328 / 81.66 | 0.9455 / 81.45 | 0.9318 / 81.35 | 0.9709 / 80.55 | 0.9609 / 80.99 | 0.9546 / 81.15 |
| bio prose | 1.2102 / 74.82 | 1.2090 / 74.83 | 1.2655 / 73.40 | 1.2678 / 73.36 | 1.2421 / 74.11 | 1.2314 / 74.34 |
| code prose | 1.2095 / 76.06 | 1.2039 / 76.15 | 1.2221 / 75.48 | 1.2159 / 75.58 | 1.2184 / 75.85 | 1.2201 / 75.82 |
| chem prose | 1.2293 / 75.12 | 1.2251 / 75.20 | 1.2280 / 74.79 | 1.2458 / 74.45 | 1.2815 / 73.91 | 1.2405 / 74.82 |
| phys prose | 1.1607 / 75.77 | 1.1635 / 75.72 | 1.1769 / 75.25 | 1.1991 / 74.86 | 1.1820 / 75.26 | 1.1881 / 75.14 |
| phys native | 1.3130 / 73.83 | 1.3374 / 73.69 | 1.3342 / 73.03 | 1.3576 / 72.52 | 1.3575 / 72.79 | 1.3577 / 72.87 |
| chem native (SMILES) | 0.8611 / 78.81 | 0.8619 / 78.79 | 0.8439 / 79.26 | 0.8412 / 79.30 | 0.8617 / 78.88 | 0.8635 / 78.82 |
| mean | 1.1309 / 76.58 | 1.1352 / 76.55 | 1.1432 / 76.08 | 1.1569 / 75.80 | 1.1577 / 75.97 | 1.1508 / 76.14 |

- **The reader shift is the best of the three on six of the seven sets in both measures** (the
  two-seed means), and on the mean: ahead of GDN-w by 0.017 bits and 0.62 points, of TXL-w by
  0.021 bits and 0.51 points. On seed 0 alone GDN-w is ahead in bits on code native (0.9318
  against 0.9328) and chem prose (1.2280 against 1.2293); on seed 1 the reader shift is ahead on
  both.
- **GDN-w wins chem native (SMILES) on both seeds**, in both measures, by 0.019 bits on the mean
  (0.8426 against 0.8615). TXL-w ties the reader shift there in bits (0.8626 against 0.8615) with
  slightly better accuracy (78.85 against 78.80).
- Bits and accuracy rank the two baselines differently: GDN-w is ahead of TXL-w in mean bits
  (1.1501 against 1.1543), TXL-w ahead in mean accuracy (76.05 against 75.94).
- **The new rates moved the seven-set means little.** On seed 0, GDN-w at 5e-4 is 1.1432 /
  76.08 against 1.1426 / 76.07 at 2e-3, TXL-w at 5e-4 1.1577 / 75.97 against 1.1590 / 75.94 at
  1e-3.
- **GDN-w's chosen rate does not carry to every set.** At its old 2e-3 (seed 0) it was better on
  bio prose (1.2496) and code prose (1.1900) than at 5e-4 (1.2655, 1.2221). At 2e-3 it beats the
  reader shift on code prose by 0.017 bits (1.1900 against the two-seed mean 1.2067) at about
  the same accuracy (76.06 against 76.11). TXL-w at 1e-3 was better on phys native (1.3425
  against 1.3575).
- **Each baseline at its best rate per set** (seed 0, the rate picked on the dev set it is
  scored on, among the rates run on that set): GDN-w 1.1358 (5e-4 on code native, phys prose,
  phys native; 1e-3 on chem prose; 2e-3 on bio prose, code prose, chem native), TXL-w 1.1555
  (5e-4 on code native, code prose, chem prose, phys prose; 1e-3 on bio prose, phys native, chem
  native). The reader shift's seed 0, at one rate for all sets, is 1.1309: still ahead, by 0.005
  and 0.025 bits.
- **GDN-w's seeds differ widely**: seed 1 is worse on four sets by 0.018 to 0.039 bits (code
  native 0.9709 against 0.9318). No divergences, rollbacks or skipped steps on any GDN-w run;
  seed 1's dev curve trails from the first evaluation (code native at steps 9,000 / 18,000 /
  27,000: 1.1819 / 1.0318 / 0.9709 against 1.1149 / 0.9848 / 0.9318). Seed variance, not a
  fault. TXL-w's widest pair is chem prose, 0.041 bits the other way (seed 1 1.2405 against
  1.2815); the reader shift's is phys native, 0.024 (below).
- **TXL-w is still about 2.8 times as fast a window** (19 ms against 52 to 56). Every run passed
  the 0.5 s/step alone check (the reader shift 0.155 to 0.189 s a step).

### The reader shift's seed 1

Seed 1 on the five other sets ran with the compiled reader (code native and chem prose without
it, as seed 0). Accuracy % on the first 6M bytes of dev at most
(`~/hsn-experiments/first-mention/fm_summary.py`), seed 1 (seed 0):

| Set | First mentions | Rare repeats 1024+ bytes back |
|---|---|---|
| code native | 74.40 (74.78) | 77.09 (77.49) |
| bio prose | 77.47 (77.50) | 82.79 (82.45) |
| code prose | 75.08 (74.91) | 75.02 (74.39) |
| chem prose | 74.28 (74.28) | 69.89 (69.02) |
| phys prose | 80.14 (80.22) | 81.72 (81.56) |
| phys native | 73.12 (73.11) | 66.93 (67.30) |
| chem native (SMILES) | 75.56 (75.51) | (no row) |
| mean | 75.72 (75.76) | |

- The seed pairs differ by 0.17 points of first mentions at most on the five new sets; code
  native's 0.38 is still the widest.
- **Phys native's pair differs by 0.024 bits on the whole dev set** (1.3374 against 1.3130) but
  not on the first 6M bytes (1.2938 against 1.2945): the difference is in the rest of its dev
  text.

### The 6-block reader

Reader 160 x 6 with a bank of 4 units, 3,364,741 parameters; specs `fields_27k_fm_shift6`
(code native, chem prose, without the compiled reader) and `fields_27k_fm_shift6_all` (the other
five, with it), seed 0, tree 115cbaf. Against the reader shift's seed 0:

| Set | 6-block (160 x 6, 4 units) | Reader shift (160 x 7, 2 units) | ms / step (6-block / reader shift) |
|---|---|---|---|
| code native | 0.9447 / 81.46 | 0.9328 / 81.66 | 174 / 183 |
| bio prose | 1.2212 / 74.61 | 1.2102 / 74.82 | 150 / 156 |
| code prose | 1.2163 / 75.91 | 1.2095 / 76.06 | 152 / 158 |
| chem prose | 1.2232 / 75.23 | 1.2293 / 75.12 | 179 / 188 |
| phys prose | 1.1647 / 75.70 | 1.1607 / 75.77 | 150 / 156 |
| phys native | 1.3311 / 73.66 | 1.3130 / 73.83 | 154 / 160 |
| chem native (SMILES) | 0.8603 / 78.81 | 0.8611 / 78.81 | 164 / 169 |
| mean | 1.1374 / 76.48 | 1.1309 / 76.58 | |

- **Verdict: the reader shift is ahead on five of the seven sets** in both measures, by 0.004
  to 0.018 bits. The 6-block reader is ahead on chem prose (1.2232 / 75.23 against 1.2293 /
  75.12) and ties chem native (0.8603 against 0.8611, 78.81 each). First mentions (capped dev,
  mean of seven): 75.61 against 75.76. The reader shift stayed the recipe (PR #118).
- The 6-block reader is 3 to 5 % faster a step (run medians).

### What this settles, and what is open

Settled, from the list above: "One seed on five sets" (the reader shift has two seeds on all
seven), "A reader 160 x 6 with a bank of 4 units ... is under test" (it is behind on five of
seven) and "One seed for the comparisons with TXL-w and GDN-w, at their 2M learning rates" (two
seeds at checked rates). Still open:

- **First mentions against the baselines.** The "Recall by distance (reader shift)" table above
  scored the baselines at their 2M rates; they were not re-scored at 5e-4.
- **SMILES**: GDN-w is ahead on chem native on both seeds.
- **Speed against TXL-w**: about 2.8 times.

### Where things are

In `~/hsn-experiments`: specs `fair-baselines/specs/fields_27k_goal_txlw_lr.yaml` and
`fields_27k_goal_gdnw_lr.yaml` (the check: TXL-w 5e-4 and 2e-3, GDN-w 1e-3 and 4e-3) and
`fields_27k_goal_txlw_lrb.yaml` and `fields_27k_goal_gdnw_lrb.yaml` (the lower rates and the
seeds: every set at three rates, seeds 0 and 1; only the named labels ran). TXL-w runs in
`wcells-runs` (tree main 0024951), GDN-w runs in `fields-gdn` (tree `hsn-fields-run`, 3c85c2a);
the reader shift's seed 1 and the 6-block reader in `first-mention` (tree 115cbaf). Result lines
in `overnight/overnight.log`: tags `fair1` to `fair15` and `fbs1` to `fbs32` (`fair9`, `fair10`,
`fbs7` and `fbs8` are the step-width runs of `docs/first_mention.md`), the 6-block reader `ffm16`
to `ffm22`.

## The 10M recipe (12 Dec 2026)

`configs/experiments/hsn_t_memory_words_carry_bal_qk_write_d128_10m.yaml` (the user's decisions of
12 and 13 Dec 2026) is the reader-shift recipe at about 10M parameters, with three-window steps
kept. Seven keys change: `model.d=128` (the memory core twice as wide; `model.context_dim` stays
64; the fused event block takes it since PR #120, `docs/kernel_width.md`),
`model.reader_width=320`, `model.reader_layers=6`, `model.reader_rotary_pairs=[40,40,40,40,40,0]`,
`model.reader_qk_norm=[false,false,false,false,false,true]`, `model.reader_short_conv=4` (the
reader's short causal convolution, `docs/amendments/reader_short_conv.md`, added to the file in
place on 13 Dec 2026) and `train.lr=6.25e-4`. 9,794,235 trainable parameters (9,771,195 without
the convolution). The CUDA arm's lines are the reader-shift recipe's; `model.word_contexts` stays
a data line of each set.
`tests/test_hsn_t_memory_words_carry_bal_qk_write_d128_10m_recipe.py` pins the file to that recipe
and to the four measured arms with the convolution: code native `7f4944a07ff5b30a` and
`0343fd5b2d5ab2d2`, chem prose `e3f61b41e19eee32` and `5abc86609a257d87` (seeds 0 and 1, all with
the compiled reader). With `model.reader_short_conv=0` the file still gives the four arms of
12 Dec: code native `a4ab3f88a732961a` and `45f0afeb3b318204`, chem prose `e42e7e143fb30e4e` and
`a20166e7608b99bb`.

27k windows (9,000 steps x 3 windows for the HSN-T arms, 27,000 x 1 for GDN-w), batch 32 x 256,
alone on the local RTX 3060; dev bits per byte / next-byte accuracy % on the whole dev set, the
mean of seeds 0 and 1. This recipe: specs `fields_27k_rsc` and `fields_27k_rsc_s1` (tree 36dc483),
in `~/hsn-experiments/fm10b`. Without the convolution: specs `fields_27k_scale10_d128` and
`fields_27k_scale10_d128_s1` (arms `*d128L6*`, tree 66b783d), in `~/hsn-experiments/kw-runs`.
The d 64 10M recipe is the reader-shift recipe with its reader 320 x 7 at lr 6.25e-4 (10,015,227
parameters; `~/hsn-experiments/first-mention`, specs `fields_27k_scale10` and
`fields_27k_scale10_s1`). GDN-w 10M is Gated DeltaNet at d 392, 4 blocks, lr 1e-3 (9,960,976
parameters; `~/hsn-experiments/fair-baselines`, specs `fields_27k_scale10_gdnw` and
`fields_27k_scale10_gdnw_b`).

| Set | This recipe | Without the convolution | d 64 10M recipe (reader 320 x 7) | GDN-w 10M |
|---|---|---|---|---|
| code native | 0.8588 / 82.94 | 0.8720 / 82.69 | 0.8801 / 82.59 | 0.8656 / 82.50 |
| chem prose | 1.1361 / 76.86 | 1.1512 / 76.56 | 1.1581 / 76.44 | 1.1508 / 76.31 |

- The convolution is better in both measures in every seed pair on both sets (by 0.013 and 0.015
  bits on the means), and no byte class gets worse (`docs/amendments/reader_short_conv.md`,
  "Results").
- Against GDN-w 10M the recipe is now better on both sets in both measures, and in bits in each
  same-seed pair; across seeds GDN-w's seed 1 on code native (0.8586) is still ahead of the
  recipe's seed 0 (0.8622). Without the convolution GDN-w was better in bits on code native (by
  0.006) and tied on chem prose (0.0004).
- Better than the d 64 10M recipe on both sets in both measures, with or without the convolution.
- A step of three windows takes 0.270 s on code native and 0.279 s on chem prose, alone on the RTX
  3060 (run medians): about 10 % more than without the convolution (0.245 and 0.254; the d 64 10M
  recipe 0.242 and 0.248).
- Two-window steps (`train.tbptt_windows=2`, `train.grad_accum=2`, 13,500 steps, without the
  convolution) score 0.8700 / 82.74 and 1.1468 / 76.67 over two seeds. They gain first mentions by
  0.009 bits but lose 0.03 to 0.11 bits on rare repeats 256+ bytes back, so three windows are kept
  (the user, 12 Dec 2026).
- Open: only code native and chem prose were run at this size. The convolution is untested at
  3.4M; the reader-shift recipe does not have it. GDN-w is still ahead on first mentions, by 0.028
  and 0.071 bits.
