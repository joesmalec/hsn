# First mentions: why the HSN write predicts new words worse than its bar

26 November 2026. Branch `claude/first-mention`, from `115cbaf` (the head of PR #116). An
investigation: per-position scoring of existing checkpoints and six config-only training runs.
**No code of the repository is changed** (this document is the branch's only change). Local RTX
3060, seed 0, one run each unless a line says otherwise. Scripts, dumps, specs, chain scripts
and logs are in `~/hsn-experiments/first-mention/` (its `README.md`); the runs were made from a
detached tree at `115cbaf` (`/home/joe/hsn-first-mention-run`). The size-matched reader shift
of section 6 ran on 27 Nov 2026: "Follow-up: the size-matched reader" at the end.

- **The HSN write** is HSN-T with the keyed word cells written by the HSN's own cell update
  (`docs/amendments/word_cells.md`: `model.word_cells=hash model.word_cells_value=word`,
  `train.tbptt_windows=3 train.grad_accum=3`, the fused event block): reader 160 x 4,
  3,405,689 parameters, 9,000 steps of 3 windows of 32 rows.
- **The bar** is HSN-T with its memory off and a 160 x 8 reader: 3,124,752 parameters, 27,000
  steps of one window of 32 rows. TXL-w and GDN-w are the widened Transformer-XL (3,426,304)
  and Gated DeltaNet (3,407,440), 27,000 steps of one window.
- Every cell of a table is **next-byte accuracy % / bits per byte**. A difference is written
  the same way (points / bits): a model that is behind has a negative first number and a
  positive second one.

## Result

The HSN write is behind its bar on first mentions on six of seven sets, by 0.36 to 1.93
points. The parts of that, on the three sets that have every run of the chain (points of
first-mention accuracy; section 1 has the bits):

| Part of the loss | Bio prose | Code native | Chem prose |
|---|---:|---:|---:|
| The reader: 160 x 4 with the memory core in place of the bar's 160 x 8 | +0.08 | -0.72 | -0.36 |
| The keyed cells, on single-window steps (written by rule) | -0.25 | -0.10 | -0.53 |
| - of that, the keyed read at the byte itself | -0.12 | +0.33 | -0.27 |
| The three-window optimiser step | -0.26 | -0.35 | -1.04 (with the HSN's write) |
| The HSN's own write, on that step | -0.02 | +0.07 | not separated |
| **Bar to HSN write** | **-0.45** | **-1.10** | **-1.93** |

- **The HSN's own write is not what costs first mentions.** With the keyed cells written by
  rule on the same schedule they are the same (-0.02 and +0.07 points).
- **The three-window step the HSN write is trained with** (`train.grad_accum=3` with
  `train.tbptt_windows=3`) is the largest part on chem prose and a part on every set
  measured. It is there on the bytes that read nothing from the memory and in a document's
  first 256 bytes: it trains a weaker predictor, it does not disturb a good one. The loss
  follows the documents' length (1.3k, 6.2k, 12.1k bytes a document on the three sets), and
  over all seven sets the two with the longest documents lose the most.
  **It is not the number of optimiser steps**: 27,000 steps of 3 windows x 11 rows (the bar's
  number of updates on the same data) give the first mentions of the 9,000 steps of 3 x 32 to
  0.06 points on both sets tried (chem prose 73.54 against 73.53, code native 73.75 against
  73.81).
  **It is the width of the step**: on chem prose the HSN write on 13,500 steps of two windows
  (run 6) has first mentions of 74.07 %, between the three-window step's 73.53 and the
  single-window table's 74.57. **But the write's recall goes the other way**: its rare repeats
  fall from 72.70 to 71.06 (256-1023 bytes back) and from 67.95 to 66.41 (1,024+).
- **The keyed read at a new word** is interference in the plain sense, measured exactly by
  zeroing the read on the same checkpoint. A byte inside a new word reads the entry of
  another word with the same first one to three bytes. Where that word continues differently
  the read costs 4.6 to 5.3 points, where it continues the same it gains 5.2 to 5.8. Net on
  the HSN write's first mentions: -0.15 to -0.45 points on five sets, -0.02 on SMILES, +0.38
  on code native (where a tenth of the scorer's first mentions are repeats for the cells). It
  is the price of a prefix key: the 160 x 8 reader does not change it and no rule on the bytes
  already read removes it.
- **The reader's size** is the largest part on code native and small elsewhere. Memory off,
  the 160 x 4 reader is 0.2 to 2.0 points behind the 160 x 8 bar (1.1 to 2.0 on the three
  sets above); but the word-event memory
  behind the same 160 x 4 reader (no keyed cells, single-window steps) is within -0.72 to
  +0.63 points of the bar on the seven sets (mean -0.15). The memory core makes up most of
  the reader's missing half, also where it has nothing stored. Of the mean 0.75 points
  between the bar and the HSN write, 0.60 lie between that memory and the HSN write.

**What repairs it, and at what price.** The bar's 160 x 8 reader on the HSN write (4,642,809
parameters, not size-matched, 205 to 219 ms a step against 158 to 171) lifts the first
mentions by 1.25 points on code native (75.06 / 1.2082; the bar 74.91 / 1.2087) and by 1.01 on
chem prose (74.54 / 1.1280; the bar 75.46 / 1.0841, still 0.92 behind), with the recall and
every other class better too.
Size-matched, the two-window step (run 6: the same parameters and the same training time)
gives back half a point of first mentions on chem prose (+0.54; 74.07 / 1.1493) and 0.013
bits over all bytes (74.91 / 1.2395 against 74.65 / 1.2524), and takes 1.5 to 1.6 points of
the recall on rare repeats, which stays 17 and 9 points above the bar's. Nothing size-matched
gives back all of it.

**The bad news, plainly.**

- **More than half of the gap to GDN-w is not the HSN write's.** The bar itself is 1.10
  points behind GDN-w on first mentions (mean of seven sets; 0.42 to 2.08), the HSN write a
  further 0.75. Nothing here closes the bar's part.
- **The step that teaches the HSN to write is the step that costs first mentions.** The HSN's
  write needs the cross-window gradient (detached it reaches 0.17 to 0.27 of the table's
  recall, `word_cells.md`), and that gradient comes with multi-window steps. On chem prose the
  table on single-window steps beats the HSN write on every class: all bytes 75.09 / 1.2325
  against 74.65 / 1.2524, first mentions 74.57 against 73.53, rare repeats 73.88 against 72.70
  (256-1023 bytes back) and 69.11 against 67.95 (1,024+). On code native and bio prose the HSN
  write keeps the better recall and the table the better first mentions, and all bytes are
  within 0.005 bits.
- **No size-matched arm reached the bar's first mentions.** The size-matched lever tried
  first (three times the optimiser steps) does nothing; the reader shift (reader 160 x 7, a
  unit bank of 2, 3.34M) has a spec and was not run.
- **One seed.** Four seed pairs put the seed-to-seed difference of the first-mention accuracy
  at 0.00 to 0.15 points, so the parts of 0.1 to 0.3 points above are at the edge of it; the
  chem prose numbers (0.5 to 1.9) are not.

## The finding to explain

27k-window runs, seed 0, all about 3.4M parameters, scored by word class on the same dev text
(up to 6M bytes a set; `~/hsn-experiments/wcells-runs/swap/goal_scores.json`,
`goal_scores_gdn.json`). On rare-word repeats 1,024 bytes back or more the HSN write is 4 to 11
points ahead of TXL-w and GDN-w. On first mentions it is the last of the four on every set:

| Set | HSN write | Bar | TXL-w | GDN-w | HSN write - bar | Bar - GDN-w |
|---|---|---|---|---|---|---|
| code native | 73.81 / 1.2724 | 74.91 / 1.2087 | 75.04 / 1.1995 | 75.33 / 1.1857 | -1.10 / +0.0637 | -0.42 / +0.0230 |
| bio prose | 76.63 / 1.0143 | 77.08 / 0.9908 | 77.46 / 0.9744 | 78.51 / 0.9270 | -0.45 / +0.0235 | -1.43 / +0.0638 |
| code prose | 74.32 / 1.1938 | 74.12 / 1.2007 | 75.36 / 1.1384 | 76.20 / 1.0975 | +0.20 / -0.0069 | -2.08 / +0.1032 |
| chem prose | 73.53 / 1.1728 | 75.46 / 1.0841 | 75.25 / 1.0947 | 76.68 / 1.0362 | -1.93 / +0.0887 | -1.22 / +0.0479 |
| phys prose | 79.57 / 0.8708 | 80.06 / 0.8473 | 80.32 / 0.8355 | 81.43 / 0.7854 | -0.49 / +0.0235 | -1.37 / +0.0619 |
| phys native | 72.60 / 1.2275 | 73.75 / 1.1678 | 73.85 / 1.1662 | 74.49 / 1.1354 | -1.15 / +0.0597 | -0.74 / +0.0324 |
| chem native (SMILES) | 75.32 / 1.0001 | 75.68 / 0.9847 | 75.60 / 0.9818 | 76.11 / 0.9616 | -0.36 / +0.0154 | -0.43 / +0.0231 |
| mean | | | | | -0.75 | -1.10 |

The gap to GDN-w has two parts, and this document is about the first:

- **The HSN write against its own bar: 0.75 points on average** (-1.93 to +0.20).
- **The bar against GDN-w: 1.10 points on average** (-0.42 to -2.08). The memory-off reader is
  behind GDN-w on first mentions on every set before any memory is added.

Three explanations were open: the reader's **capacity** (160 x 4 against the bar's 160 x 8),
the **schedule** (9,000 optimiser steps of three windows against 27,000 of one), and
**interference** (the memory's read hurting local prediction where there is nothing to recall).

## Method

**Classes** are the scorer's (`wcells-runs/swap/score_memory_wc.py`): a word is a run of ASCII
letters, digits or `_` of at least 4 bytes; the scored bytes are the word's bytes after its
first; a **first mention** is the word's first occurrence in its document, a repeat is scored by
the distance back to the previous occurrence, and a word is rare when it is in at most 1 % of
the dev documents.

**Per-position dumps** (`first-mention/fm_dump.py`): the scorer's evaluation pass (the trainer's
own evaluation, averaged weights, evaluation batch 32, the first whole dev documents up to 6M
bytes), keeping the loss and the hit of every byte, so that every table here is a sum over a set
of bytes of one pass. The dumps reproduce the scorer's rows of the nine runs that have both
(129 rows, no difference in the printed digits).

**The keyed read zeroed.** The keyed cells' read `p_t` enters the model in one place, the
decoder's input at its own byte (`logits = D([q; u; r; c; p])`); the cells, the routed memory,
the reader and every other byte do not depend on it, and a byte that matches no entry reads
`p_t = 0`. So a second pass with `p_t = 0` at every byte is the model with its keyed read
removed, on an input the decoder sees in training at every byte inside a word that matches no
entry (a quarter of those bytes on code native and chem prose, half on bio prose). The
difference between the two passes at a byte is what the read did there. The two passes are
identical at every byte that read no entry (checked: the largest difference is 0). A gate on
the read ("drop the entry where ...") is scored from the two passes without another evaluation
(`fm_gates.py`).

**What an entry holds** (`fm_lib.py`, by rule on the bytes): for a byte inside a word with `j`
bytes read, the key is the word's first `min(j, 3)` bytes and the entry is the latest word with
that prefix whose word end lies in an earlier window of the document. Which bytes matched an
entry, and how old it was, is the model's own record (the HSN write's pass); 94 to 97 % of the
rule's entries are read by the model (the rest were evicted) and 99.4 % or more of the model's
reads have the rule's entry.

**Runs compared.** Beside the four models of the table, existing 27k checkpoints that differ
from the HSN write in one thing each: memory off with the 160 x 4 reader; the bar on 9,000
steps of three windows; **the word-event memory without keyed cells** (the recipe
`hsn_t_memory_words_carry_bal_qk.yaml`: the HSN write's reader, routed memory and optimiser
settings, 27,000 steps of one window, 3,298,105 parameters); the keyed cells written by rule
(**the table**, `word_cells_value=bytes`) on 27,000 steps of one window and on 9,000 steps of
three. Code native and bio prose had all of them; chem prose got its table arm here (run 5).

**Noise.** One seed. The four seed pairs that exist (the HSN write and the bar, seeds 0 and 1,
on four sets; "The other sets and the seeds" below) differ by 0.00 to 0.15 points of
first-mention accuracy. The HSN write and its rerun on three times the steps of a third of
the rows (runs 3 and 4 below) differ by 0.01 and 0.06.

## 1. Existing checkpoints: the chain from the bar to the HSN write

Each step changes one thing between two runs. "No entry read" are the first-mention bytes at
which the HSN write's keyed read matched no entry (nothing the read does at the byte can
matter there); the third column are the first mentions of words that start in their
document's first 256 bytes, where no keyed entry is readable at all and the routed memory has
seen at most one window.

**Bio prose** (documents of 1,318 bytes on average; 25 % of the first-mention bytes read an entry):

| Step | first mentions | no entry read | word starts in the document's first 256 bytes | all bytes |
|---|---|---|---|---|
| bar -> word-event memory, no keyed cells (reader 160x8 -> 160x4 + memory core; 27,000 x 1) | +0.08 / +0.0004 | -0.01 / +0.0042 | -0.20 / +0.0119 | +0.10 / -0.0023 |
| -> + keyed cells, table (27,000 x 1) | -0.25 / +0.0124 | -0.16 / +0.0063 | -0.17 / +0.0072 | +0.79 / -0.0359 |
| -> the three-window step (table, 9,000 x 3) | -0.26 / +0.0098 | -0.22 / +0.0081 | -0.19 / +0.0068 | -0.15 / +0.0066 |
| -> the HSN's own write with its cross-window gradient (9,000 x 3) | -0.02 / +0.0009 | -0.02 / -0.0013 | -0.08 / +0.0028 | +0.12 / -0.0072 |
| (table on 27,000 x 1 -> HSN write: the three-window step and the HSN's write together) | -0.28 / +0.0107 | -0.24 / +0.0068 | -0.27 / +0.0096 | -0.03 / -0.0006 |
| (word-event memory -> HSN write, in one step) | -0.53 / +0.0231 | -0.40 / +0.0131 | -0.44 / +0.0168 | +0.76 / -0.0365 |
| total: bar -> HSN write | -0.45 / +0.0235 | -0.41 / +0.0173 | -0.64 / +0.0287 | +0.86 / -0.0388 |
| for scale: bar -> memory off 160x4 (27,000 x 1) | -1.48 / +0.0654 | -1.44 / +0.0626 | -1.57 / +0.0692 | -1.24 / +0.0625 |
| for scale: bar -> bar on 9,000 x 3 | -0.90 / +0.0391 | -0.92 / +0.0390 | -0.99 / +0.0444 | -0.60 / +0.0304 |
| for scale: memory off 160x4 -> word-event memory 160x4 | +1.56 / -0.0650 | +1.43 / -0.0584 | +1.37 / -0.0573 | +1.34 / -0.0648 |
| of the total: the keyed read at the byte (HSN write, read on - read zeroed) | -0.17 / +0.0105 | +0.00 / +0.0000 | +0.00 / +0.0002 | +1.08 / -0.0505 |

**Code native** (6,232 bytes a document; 43 %):

| Step | first mentions | no entry read | word starts in the document's first 256 bytes | all bytes |
|---|---|---|---|---|
| bar -> word-event memory, no keyed cells (reader 160x8 -> 160x4 + memory core; 27,000 x 1) | -0.72 / +0.0380 | -0.73 / +0.0393 | -0.58 / +0.0339 | -0.51 / +0.0285 |
| -> + keyed cells, table (27,000 x 1) | -0.10 / +0.0124 | -0.46 / +0.0228 | -0.37 / +0.0120 | +1.01 / -0.0474 |
| -> the three-window step (table, 9,000 x 3) | -0.35 / +0.0181 | -0.36 / +0.0174 | -0.13 / +0.0120 | -0.27 / +0.0121 |
| -> the HSN's own write with its cross-window gradient (9,000 x 3) | +0.07 / -0.0048 | +0.10 / -0.0073 | -0.02 / +0.0004 | +0.24 / -0.0166 |
| (table on 27,000 x 1 -> HSN write: the three-window step and the HSN's write together) | -0.28 / +0.0133 | -0.26 / +0.0101 | -0.15 / +0.0124 | -0.03 / -0.0045 |
| (word-event memory -> HSN write, in one step) | -0.38 / +0.0257 | -0.72 / +0.0329 | -0.52 / +0.0244 | +0.98 / -0.0519 |
| total: bar -> HSN write | -1.10 / +0.0637 | -1.45 / +0.0722 | -1.10 / +0.0583 | +0.47 / -0.0234 |
| for scale: bar -> memory off 160x4 (27,000 x 1) | -1.13 / +0.0565 | -1.08 / +0.0562 | -0.82 / +0.0498 | -0.84 / +0.0472 |
| for scale: bar -> bar on 9,000 x 3 | -0.80 / +0.0410 | -0.79 / +0.0424 | -0.66 / +0.0396 | -0.59 / +0.0347 |
| for scale: memory off 160x4 -> word-event memory 160x4 | +0.41 / -0.0185 | +0.35 / -0.0169 | +0.24 / -0.0159 | +0.33 / -0.0187 |
| run: HSN write -> HSN write on 27,000 steps of 3 x 11 rows | -0.06 / +0.0062 | -0.04 / +0.0045 | -0.02 / +0.0010 | +0.03 / +0.0029 |
| run: HSN write -> HSN write with the 160x8 reader (4.64M) | +1.25 / -0.0642 | +1.24 / -0.0654 | +1.12 / -0.0545 | +0.85 / -0.0465 |
| run: bar -> HSN write with the 160x8 reader (4.64M) | +0.15 / -0.0005 | -0.21 / +0.0068 | +0.02 / +0.0038 | +1.32 / -0.0699 |
| of the total: the keyed read at the byte (HSN write, read on - read zeroed) | +0.38 / -0.0080 | +0.00 / +0.0000 | +0.00 / +0.0000 | +1.43 / -0.0727 |

**Chem prose** (12,132 bytes a document; 50 %; the table arm is run 5, and no table run exists
on the three-window step, so the last step of the chain holds the step and the HSN's write
together):

| Step | first mentions | no entry read | word starts in the document's first 256 bytes | all bytes |
|---|---|---|---|---|
| bar -> word-event memory, no keyed cells (reader 160x8 -> 160x4 + memory core; 27,000 x 1) | -0.36 / +0.0201 | -0.42 / +0.0233 | -0.46 / +0.0231 | -0.14 / +0.0070 |
| -> + keyed cells, table (27,000 x 1) | -0.53 / +0.0212 | -0.41 / +0.0152 | -0.21 / +0.0075 | +0.89 / -0.0433 |
| (table on 27,000 x 1 -> HSN write: the three-window step and the HSN's write together) | -1.04 / +0.0474 | -0.69 / +0.0292 | -1.01 / +0.0387 | -0.44 / +0.0199 |
| (word-event memory -> HSN write, in one step) | -1.57 / +0.0686 | -1.10 / +0.0444 | -1.22 / +0.0462 | +0.45 / -0.0234 |
| total: bar -> HSN write | -1.93 / +0.0887 | -1.52 / +0.0677 | -1.68 / +0.0693 | +0.31 / -0.0164 |
| for scale: bar -> memory off 160x4 (27,000 x 1) | -2.03 / +0.0884 | -1.85 / +0.0803 | -1.97 / +0.0871 | -1.45 / +0.0730 |
| for scale: memory off 160x4 -> word-event memory 160x4 | +1.67 / -0.0683 | +1.43 / -0.0570 | +1.51 / -0.0640 | +1.31 / -0.0660 |
| run: HSN write -> HSN write on 27,000 steps of 3 x 11 rows | +0.01 / +0.0014 | -0.05 / +0.0043 | -0.11 / +0.0092 | +0.04 / +0.0031 |
| run: HSN write -> HSN write with the 160x8 reader (4.64M) | +1.01 / -0.0448 | +0.89 / -0.0413 | +0.83 / -0.0404 | +0.77 / -0.0386 |
| run: bar -> HSN write with the 160x8 reader (4.64M) | -0.92 / +0.0439 | -0.63 / +0.0264 | -0.85 / +0.0289 | +1.08 / -0.0550 |
| run: HSN write -> HSN write with two-window steps (13,500 x 2) | +0.54 / -0.0235 | +0.41 / -0.0177 | +0.49 / -0.0185 | +0.26 / -0.0129 |
| run: table on 27,000 x 1 -> HSN write with two-window steps | -0.50 / +0.0239 | -0.28 / +0.0115 | -0.52 / +0.0202 | -0.18 / +0.0070 |
| of the total: the keyed read at the byte (HSN write, read on - read zeroed) | -0.45 / +0.0277 | +0.00 / +0.0000 | +0.00 / +0.0001 | +1.49 / -0.0728 |

- **The HSN's own write is not the cause.** Against the table on the same three-window
  schedule: -0.02 points (bio prose) and +0.07 (code native). Whatever costs first mentions,
  the by-rule arm pays it too.
- **The three-window step is the largest part**: -0.26 (bio prose), -0.35 (code native) and,
  with the HSN's write in the same step, -1.04 points (chem prose). It is as large on the
  bytes that read no entry (-0.22, -0.36, -0.69) and in a document's first 256 bytes on chem
  prose (-1.01): it weakens the model's prediction as such, not its use of the memory. The
  memory-off bar loses 0.90 and 0.80 points when it is trained on 9,000 steps of three
  windows.
- **The keyed cells cost 0.25 (bio prose), 0.10 (code native) and 0.53 points (chem prose)**
  on single-window steps. The part that is the read itself at the byte (these checkpoints'
  zeroed passes, "Tables") is 0.12, none (a gain of 0.33) and 0.27 points. The rest is on the
  bytes that read nothing (-0.16, -0.46, -0.41 points): the model trained with the keyed read
  predicts a little worse where the read is silent. On bio prose that is at the edge of the
  seed noise.
- **Capacity: the reader alone would explain everything, but the memory core makes most of it
  up.** Memory off, the 160 x 4 reader is 1.13 to 2.03 points behind the 160 x 8 bar. With the
  word-event memory behind the same reader the difference to the bar is +0.08 (bio prose),
  -0.36 (chem prose) and -0.72 (code native). The memory core is worth 1.6 to 1.7 points of
  first-mention accuracy on the two prose sets and 0.4 on code, and nearly as much in a
  document's first 256 bytes (+1.4, +1.5, +0.2), where it has nothing stored: there it works
  as computation, not as memory.

## 2. The keyed read at first mentions

At a first mention the keyed cells hold nothing about the word, but the read does not know
that: the key is the word's first one to three bytes, so a byte inside a new word reads the
entry of **the latest other word with the same prefix**, when there is one. 25 % (bio prose),
43 % (code native) and 50 % (chem prose) of the first-mention bytes read such an entry. What
the read does there, from the two passes of the same checkpoint. The last two columns are the
HSN write with the 160 x 8 reader (runs 1 and 2); the partition of the bytes is the 160 x 4
HSN write's.

**Code native**

| First-mention bytes | Bytes | HSN write | HSN write, read zeroed | Read's effect (points / bits) | Bar | HSN write, reader 160 x 8 | - read zeroed |
|---|---:|---|---|---|---|---|---|
| all first mentions | 1,108,597 | 73.81 / 1.2724 | 73.43 / 1.2804 | +0.38 / -0.0080 | 74.91 / 1.2087 | 75.06 / 1.2082 | 74.71 / 1.2149 |
| no entry read | 631,133 | 76.52 / 1.1553 | 76.52 / 1.1553 | +0.00 / +0.0000 | 77.97 / 1.0831 | 77.76 / 1.0899 | 77.76 / 1.0897 |
| entry read | 477,464 | 70.22 / 1.4271 | 69.35 / 1.4458 | +0.87 / -0.0187 | 70.86 / 1.3746 | 71.48 / 1.3645 | 70.67 / 1.3804 |
| - the cells' own word (the scorer's word is longer) | 106,087 | 93.06 / 0.3472 | 86.33 / 0.6377 | +6.73 / -0.2905 | 87.56 / 0.5786 | 93.11 / 0.3412 | 86.68 / 0.6145 |
| - another word, already diverged from the bytes read | 84,029 | 78.53 / 1.0906 | 79.32 / 1.0294 | -0.79 / +0.0612 | 80.85 / 0.9660 | 79.86 / 1.0129 | 80.61 / 0.9618 |
| - another word, same so far, continues with the target byte | 111,491 | 90.39 / 0.4983 | 84.59 / 0.7489 | +5.80 / -0.2506 | 85.61 / 0.6958 | 90.52 / 0.4883 | 84.82 / 0.7311 |
| - another word, same so far, continues otherwise or ends | 175,555 | 39.69 / 2.8273 | 44.68 / 2.5731 | -4.99 / +0.2542 | 46.67 / 2.4786 | 42.37 / 2.7041 | 47.31 / 2.4526 |

**Chem prose**

| First-mention bytes | Bytes | HSN write | HSN write, read zeroed | Read's effect (points / bits) | Bar | HSN write, reader 160 x 8 | - read zeroed |
|---|---:|---|---|---|---|---|---|
| all first mentions | 1,473,509 | 73.53 / 1.1728 | 73.98 / 1.1451 | -0.45 / +0.0277 | 75.46 / 1.0841 | 74.54 / 1.1280 | 74.96 / 1.1032 |
| no entry read | 737,486 | 81.18 / 0.8593 | 81.18 / 0.8593 | +0.00 / +0.0000 | 82.70 / 0.7916 | 82.07 / 0.8180 | 82.10 / 0.8166 |
| entry read | 736,023 | 65.87 / 1.4868 | 66.76 / 1.4315 | -0.89 / +0.0553 | 68.22 / 1.3773 | 67.00 / 1.4386 | 67.81 / 1.3904 |
| - the cells' own word (the scorer's word is longer) | 1,806 | 81.78 / 1.0751 | 67.05 / 1.8898 | +14.73 / -0.8147 | 72.20 / 1.6247 | 83.00 / 0.9820 | 70.43 / 1.7621 |
| - another word, already diverged from the bytes read | 217,876 | 87.94 / 0.5375 | 88.15 / 0.5130 | -0.21 / +0.0245 | 89.24 / 0.4737 | 88.40 / 0.5178 | 88.73 / 0.4989 |
| - another word, same so far, continues with the target byte | 199,564 | 88.02 / 0.5710 | 82.84 / 0.7767 | +5.18 / -0.2057 | 84.10 / 0.7079 | 87.95 / 0.5671 | 83.22 / 0.7558 |
| - another word, same so far, continues otherwise or ends | 316,756 | 36.64 / 2.7192 | 41.91 / 2.4732 | -5.27 / +0.2460 | 43.73 / 2.4191 | 38.99 / 2.6237 | 43.70 / 2.4014 |

**Bio prose**

| First-mention bytes | Bytes | HSN write | HSN write, read zeroed | Read's effect (points / bits) | Bar |
|---|---:|---|---|---|---|
| all first mentions | 1,104,167 | 76.63 / 1.0143 | 76.80 / 1.0038 | -0.17 / +0.0105 | 77.08 / 0.9908 |
| no entry read | 825,433 | 80.71 / 0.8403 | 80.71 / 0.8403 | +0.00 / +0.0000 | 81.12 / 0.8230 |
| entry read | 278,734 | 64.55 / 1.5296 | 65.19 / 1.4880 | -0.64 / +0.0416 | 65.11 / 1.4877 |
| - the cells' own word (the scorer's word is longer) | 2 | 100.00 / 0.0965 | 0.00 / 4.7026 | +100.00 / -4.6061 | 100.00 / 0.6407 |
| - another word, already diverged from the bytes read | 59,825 | 89.50 / 0.4470 | 90.24 / 0.4132 | -0.74 / +0.0338 | 90.37 / 0.4001 |
| - another word, same so far, continues with the target byte | 84,985 | 89.02 / 0.5354 | 83.39 / 0.7492 | +5.63 / -0.2138 | 83.99 / 0.7210 |
| - another word, same so far, continues otherwise or ends | 133,922 | 37.87 / 2.6440 | 42.46 / 2.4369 | -4.59 / +0.2071 | 41.84 / 2.4601 |

- **Where the other word continues with the same byte the read helps: +5.2 to +5.8 points.**
  A new word often continues as its neighbour did (inflections, families of names).
- **Where it continues otherwise the read hurts: -4.6 to -5.3 points** (0.21 to 0.25 bits a
  byte). These are 12 % (bio prose), 16 % (code native) and 21 % (chem prose) of all
  first-mention bytes.
- **Net on the first mentions: -0.17 points / +0.011 bits (bio prose), -0.45 / +0.028 (chem
  prose), +0.38 / -0.008 (code native).** On code native the scorer's words are longer than the
  cells' (the scorer joins `get_value` with the underscore, the cells store `get` and `value`),
  so 10 % of its first-mention bytes are repeats for the cells and gain 6.7 points; on the
  words that are new to the cells too the read costs 0.29 points there (71.77 against 72.06
  zeroed).
- **The 160 x 8 reader does not change it**: -4.9 and -4.7 points where the other word
  continues otherwise, +5.7 and +4.7 where it continues the same.
- The table arms pay it too. On single-window steps the table loses 0.12 (bio prose) and
  0.27 points (chem prose) of first mentions to its read, on three-window steps 0.13 (bio
  prose); the HSN write loses 0.17 and 0.45.

By the key's level, and what gating the read would do (the HSN write; the change of each
class against the read as trained):

**Chem prose**

| Key | Bytes | Read on | Read zeroed | Read's effect (points / bits) |
|---|---:|---|---|---|
| 1 byte (predicting the word's byte 2) | 203,233 | 44.79 / 2.4013 | 45.68 / 2.3570 | -0.89 / +0.0443 |
| 2 bytes (byte 3) | 142,802 | 50.98 / 2.1285 | 52.63 / 2.0378 | -1.65 / +0.0907 |
| 3 bytes (byte 4) | 73,546 | 66.86 / 1.4466 | 68.20 / 1.3516 | -1.34 / +0.0950 |
| 3 bytes, later bytes (5+) | 316,442 | 85.90 / 0.6193 | 86.34 / 0.5820 | -0.44 / +0.0373 |

| The read is zeroed where | all | first | rare first | repeat <256 | rare repeat 256-1023 | rare repeat 1024+ |
|---|---|---|---|---|---|---|
| the entry's word has already diverged from the bytes read (causal: a rule on past bytes) | -0.01 / +0.0003 | +0.03 / -0.0037 | -0.06 / -0.0111 | -0.01 / +0.0004 | -0.25 / +0.0100 | -0.37 / +0.0198 |
| the key is 1 byte | -0.32 / +0.0178 | +0.12 / -0.0061 | -0.09 / -0.0036 | -0.50 / +0.0262 | -3.61 / +0.2022 | -1.78 / +0.0903 |
| the key is 1 or 2 bytes | -0.79 / +0.0412 | +0.28 / -0.0149 | -0.31 / -0.0030 | -0.97 / +0.0549 | -9.67 / +0.5205 | -5.51 / +0.2879 |
| the entry is younger than 256 bytes | -0.22 / +0.0130 | +0.13 / -0.0086 | -0.07 / -0.0074 | -1.38 / +0.0742 | -1.44 / +0.0763 | -0.64 / +0.0327 |
| the entry's word continues otherwise than the target (an oracle: it reads the next byte) | +0.10 / -0.0003 | +1.19 / -0.0576 | +0.58 / -0.0743 | +0.15 / -0.0010 | -1.58 / +0.0811 | -1.36 / +0.0790 |
| everywhere (the zeroed pass) | -1.49 / +0.0728 | +0.45 / -0.0277 | -0.81 / -0.0125 | -1.85 / +0.1034 | -23.40 / +1.2843 | -14.62 / +0.7685 |

**Code native**

| The read is zeroed where | all | first | rare first | repeat <256 | rare repeat 256-1023 | rare repeat 1024+ |
|---|---|---|---|---|---|---|
| the entry's word has already diverged from the bytes read (causal: a rule on past bytes) | +0.00 / +0.0000 | +0.06 / -0.0046 | +0.07 / -0.0067 | +0.01 / -0.0001 | -0.18 / +0.0078 | -0.22 / +0.0105 |
| the key is 1 byte | -0.25 / +0.0150 | +0.00 / +0.0007 | -0.15 / +0.0056 | -0.04 / +0.0036 | -2.26 / +0.1228 | -1.31 / +0.0752 |
| the key is 1 or 2 bytes | -0.67 / +0.0349 | -0.14 / +0.0043 | -0.54 / +0.0182 | -0.07 / +0.0067 | -5.55 / +0.2864 | -3.82 / +0.1977 |
| the entry is younger than 256 bytes | -0.12 / +0.0091 | -0.01 / -0.0008 | -0.10 / +0.0016 | -0.12 / +0.0098 | -0.95 / +0.0680 | -0.50 / +0.0385 |
| the entry's word continues otherwise than the target (an oracle: it reads the next byte) | -0.13 / +0.0109 | +0.76 / -0.0423 | +0.54 / -0.0425 | +0.17 / -0.0041 | -2.13 / +0.1204 | -1.84 / +0.1032 |
| everywhere (the zeroed pass) | -1.43 / +0.0727 | -0.38 / +0.0080 | -1.11 / +0.0309 | -0.13 / +0.0139 | -12.34 / +0.6372 | -9.15 / +0.4629 |

**Bio prose**

| The read is zeroed where | all | first | rare first | repeat <256 | rare repeat 256-1023 | rare repeat 1024+ |
|---|---|---|---|---|---|---|
| the entry's word has already diverged from the bytes read (causal: a rule on past bytes) | +0.00 / -0.0003 | +0.04 / -0.0018 | +0.06 / -0.0031 | +0.00 / -0.0001 | -0.26 / +0.0092 | -0.45 / +0.0179 |
| the key is 1 byte | -0.22 / +0.0109 | +0.07 / -0.0029 | -0.02 / -0.0012 | -0.50 / +0.0233 | -2.45 / +0.1137 | -1.54 / +0.0627 |
| the key is 1 or 2 bytes | -0.57 / +0.0270 | +0.09 / -0.0053 | -0.14 / -0.0005 | -0.90 / +0.0462 | -7.34 / +0.3414 | -4.91 / +0.2121 |
| the entry is younger than 256 bytes | -0.15 / +0.0077 | +0.08 / -0.0052 | +0.02 / -0.0046 | -1.05 / +0.0533 | -1.24 / +0.0637 | -0.84 / +0.0349 |
| the entry's word continues otherwise than the target (an oracle: it reads the next byte) | +0.17 / -0.0054 | +0.61 / -0.0274 | +0.49 / -0.0311 | +0.19 / -0.0038 | -1.18 / +0.0592 | -2.04 / +0.0846 |
| everywhere (the zeroed pass) | -1.08 / +0.0505 | +0.17 / -0.0105 | -0.17 / -0.0050 | -1.36 / +0.0730 | -17.80 / +0.8243 | -12.11 / +0.5123 |

- **A rule on past bytes does not remove the cost.** Dropping the entry once its word has
  diverged from the bytes already read (what longer keys would do) gains 0.03 to 0.06 points
  on first mentions and costs 0.2 to 0.45 on the rare repeats. The loss sits where the other
  word agrees with everything read so far and then continues differently: nothing before the
  byte tells the two cases apart.
- **Dropping the one-byte key** costs the rare repeats 1.3 to 3.6 points for 0.0 to 0.1 on
  first mentions.
- An oracle that drops the entry exactly where it continues otherwise gains 0.6 to 1.2 points
  on first mentions (the limit of any better use of the same entries) and loses 1.2 to 2.1 on
  the rare repeats beyond 256 bytes, where an entry whose latest word is another still helps
  (the HSN's cell is a convex mix of the words written under its key).

So interference at the read is real, it is the price of a prefix key, and it is the smaller
part: 0.17 of 0.45 points on bio prose, 0.45 of 1.93 on chem prose, none of the 1.10 on code
native. Over all bytes the same read is worth +1.1 to +1.5 points (0.05 to 0.07 bits).

## 3. Training runs

Six runs, config-only, on the HSN write's arm (`f27_*_word_xw3`) unless the line says
otherwise; seed 0, tree `115cbaf`, `hardware.reader_compile` off as in the runs they are
compared with. Specs: `~/hsn-experiments/first-mention/specs/`. Step times are alone on the
card: the trainer's own check (steps 22 to 89) and the run's median. The 160 x 8 run on chem
prose and the two 3 x 11 runs shared the card with a scoring pass of mine for about twelve
minutes each, after their alone checks; their medians are with that.

| Run | Set | What is changed | Parameters | ms / step (check / run median) | Dev, whole set |
|---|---|---|---:|---|---|
| | code native | the HSN write as it was run (23 Nov) | 3,405,689 | 158 / 162 | 80.98 / 0.9708 |
| | chem prose | the HSN write as it was run (24 Nov) | 3,405,689 | 165 / 171 | 74.61 / 1.2553 |
| 1 | code native | reader 160 x 8 | 4,642,809 | 205 / 209 | 81.82 / 0.9247 |
| 2 | chem prose | reader 160 x 8 | 4,642,809 | 215 / 219 | 75.36 / 1.2171 |
| 3 | chem prose | 27,000 steps of 3 windows x 11 rows | 3,405,689 | 114 / 116 | 74.64 / 1.2577 |
| 4 | code native | 27,000 steps of 3 windows x 11 rows | 3,405,689 | 109 / 112 | 81.00 / 0.9737 |
| 5 | chem prose | the table (`bytes`), 27,000 steps of one window | 3,397,433 | 50 / 51 | 75.04 / 1.2363 |
| 6 | chem prose | two-window steps: `train.tbptt_windows=2 train.grad_accum=2`, 13,500 steps | 3,405,689 | 107 / 108 | 74.87 / 1.2422 |

The class scores of every run are in "Tables" at the end; the comparisons are here.

### Runs 1 and 2: the bar's reader on the HSN write (4.64M, not size-matched)

| | All bytes | First mentions | Rare repeats 256-1023 | Rare repeats 1,024+ |
|---|---|---|---|---|
| code native: HSN write | 80.87 / 0.9765 | 73.81 / 1.2724 | 80.25 / 1.0169 | 76.39 / 1.2019 |
| code native: reader 160 x 8 | 81.72 / 0.9300 | 75.06 / 1.2082 | 81.06 / 0.9776 | 77.46 / 1.1538 |
| code native: the bar | 80.40 / 0.9999 | 74.91 / 1.2087 | 70.29 / 1.5295 | 69.72 / 1.5432 |
| chem prose: HSN write | 74.65 / 1.2524 | 73.53 / 1.1728 | 72.70 / 1.4279 | 67.95 / 1.6400 |
| chem prose: reader 160 x 8 | 75.42 / 1.2138 | 74.54 / 1.1280 | 74.50 / 1.3448 | 69.04 / 1.5860 |
| chem prose: the bar | 74.34 / 1.2688 | 75.46 / 1.0841 | 54.23 / 2.5194 | 57.01 / 2.2454 |

- **Verdict: the reader's size repairs first mentions on code native (+1.25 points, the bar's
  level: 75.06 against 74.91) and half of the way on chem prose (+1.01, still 0.92 behind the
  bar).** With the memory off the same four blocks add 1.13 points on code native and 2.03 on
  chem prose.
- On code native this model with its keyed read zeroed equals the bar on all bytes (80.37 /
  0.9973 against 80.40 / 0.9999): it is the bar plus the recall. On chem prose it is 0.36
  points behind the bar there (73.98 / 1.2846 against 74.34 / 1.2688). It has 36 % more
  parameters than the HSN write and takes 29 % more time a step.
- What is left on chem prose is the two things the reader does not touch: the read at the
  byte (-0.42 points, 74.54 against 74.96 zeroed) and the three-window step (the bytes that
  read no entry are 0.63 behind the bar's).
- Not a size-matched result: at 4.64M parameters GDN-w and TXL-w would be larger models too.

### Runs 3 and 4: three times the optimiser steps on the same data (size-matched)

The HSN write takes 9,000 steps of 3 windows x 32 rows; the bar takes 27,000 steps of 32
rows. These runs take 27,000 steps of 3 windows x 11 rows: the bar's number of updates, 33
row-windows an update, the same data to 3 % (228M bytes against 221M), everything else the
HSN write's.

| | All bytes | First mentions | First mentions, no entry read | Rare repeats 256-1023 | Rare repeats 1,024+ |
|---|---|---|---|---|---|
| chem prose: HSN write, 9,000 x 3 x 32 | 74.65 / 1.2524 | 73.53 / 1.1728 | 81.18 / 0.8593 | 72.70 / 1.4279 | 67.95 / 1.6400 |
| chem prose: 27,000 x 3 x 11 | 74.69 / 1.2555 | 73.54 / 1.1742 | 81.13 / 0.8636 | 73.54 / 1.4137 | 68.48 / 1.6122 |
| code native: HSN write, 9,000 x 3 x 32 | 80.87 / 0.9765 | 73.81 / 1.2724 | 76.52 / 1.1553 | 80.25 / 1.0169 | 76.39 / 1.2019 |
| code native: 27,000 x 3 x 11 | 80.90 / 0.9794 | 73.75 / 1.2786 | 76.48 / 1.1598 | 80.60 / 1.0018 | 76.53 / 1.1983 |

- **Verdict: no effect on first mentions (+0.01 and -0.06 points), none on all bytes (+0.04
  and +0.03), a little more recall (+0.1 to +0.8).** The number of optimiser steps is ruled
  out as the cause.
- It costs 2.1 to 2.2 times the training time (112 to 116 ms a step, three times the steps).
- With run 5 it says what the schedule's effect is: a step of three consecutive windows of
  the same rows, however many rows it has, trains a weaker predictor than single-window steps
  on the same data.

### Run 5: the table on chem prose, single-window steps

The arm `f27_*_recipe_bytes` of `fields_27k_wcells_bytes.yaml` on chem prose: the keyed cells
with neither the three-window step nor the HSN's write.

| Chem prose | All bytes | First mentions | First mentions, no entry read | Rare repeats 256-1023 | Rare repeats 1,024+ |
|---|---|---|---|---|---|
| word-event memory, no keyed cells, 27,000 x 1 | 74.20 / 1.2758 | 75.10 / 1.1042 | 82.28 / 0.8149 | 52.68 / 2.6041 | 56.00 / 2.3312 |
| **table, 27,000 x 1 (run 5)** | 75.09 / 1.2325 | 74.57 / 1.1254 | 81.87 / 0.8301 | 73.88 / 1.3906 | 69.11 / 1.6284 |
| - its keyed read zeroed | 74.01 / 1.2835 | 74.84 / 1.1105 | 81.94 / 0.8270 | 50.96 / 2.6362 | 54.42 / 2.3544 |
| HSN write, 9,000 x 3 | 74.65 / 1.2524 | 73.53 / 1.1728 | 81.18 / 0.8593 | 72.70 / 1.4279 | 67.95 / 1.6400 |
| the bar | 74.34 / 1.2688 | 75.46 / 1.0841 | 82.70 / 0.7916 | 54.23 / 2.5194 | 57.01 / 2.2454 |

- **Verdict: the keyed cells alone cost 0.53 points of first mentions on chem prose; the
  other 1.04 points to the HSN write come with the three-window step.** Half of the 0.53 is
  the read at the byte (74.57 against 74.84 zeroed).
- **The table on single-window steps is better than the HSN write on every class of chem
  prose**, the recall included. On all bytes it has 75.09 / 1.2325 against GDN-w's 74.81 /
  1.2283 and TXL-w's 73.85 / 1.2831: ahead in accuracy, 0.004 bits behind GDN-w. It is the
  control, written by rule, not an HSN memory.

### Run 6: two-window steps (size-matched)

`train.tbptt_windows=2 train.grad_accum=2`, 13,500 steps of 2 windows x 32 rows: the 27k
runs' data, the HSN write's training time (1,498 s against 1,556 s), a cross-window gradient
for the writes of a segment's first window only. The three rows are the step's three widths;
the single-window row is the table, because the HSN's write has no gradient there.

| Chem prose | All bytes | First mentions | First mentions, no entry read | Rare repeats 256-1023 | Rare repeats 1,024+ |
|---|---|---|---|---|---|
| table, single-window steps (run 5) | 75.09 / 1.2325 | 74.57 / 1.1254 | 81.87 / 0.8301 | 73.88 / 1.3906 | 69.11 / 1.6284 |
| **HSN write, two-window steps (run 6)** | 74.91 / 1.2395 | 74.07 / 1.1493 | 81.59 / 0.8416 | 71.06 / 1.5282 | 66.41 / 1.7177 |
| - its keyed read zeroed | 73.60 / 1.3027 | 74.45 / 1.1257 | 81.61 / 0.8405 | 50.03 / 2.6836 | 53.94 / 2.3806 |
| HSN write, three-window steps | 74.65 / 1.2524 | 73.53 / 1.1728 | 81.18 / 0.8593 | 72.70 / 1.4279 | 67.95 / 1.6400 |
| the bar | 74.34 / 1.2688 | 75.46 / 1.0841 | 82.70 / 0.7916 | 54.23 / 2.5194 | 57.01 / 2.2454 |

- **Verdict: the first mentions follow the step's width (74.57, 74.07, 73.53 for one, two and
  three windows), and so do all bytes (1.2325, 1.2395, 1.2524 bits).** Against the
  three-window HSN write: +0.54 points of first mentions, +0.41 on the bytes that read no
  entry, +0.26 points / -0.013 bits on all bytes.
- **The HSN's write pays for it in recall: -1.64 points on rare repeats 256 to 1,023 bytes
  back and -1.54 beyond 1,024** (0.10 and 0.08 bits a byte). It is still 17 and 9 points above
  the bar's and 7 above GDN-w's.
- The read's own cost at first mentions follows the width too: 0.27 points (table, one
  window), 0.38 (two), 0.45 (three).
- So on chem prose the width of the step trades first mentions against the write's recall,
  and the by-rule table, which needs no gradient, has the best of both. One run, one set.

## 4. The other sets and the seeds

The word-event memory without keyed cells and the HSN write with its read zeroed on all seven
sets (existing checkpoints):

| Set | Bar | Memory off, 160 x 4 | Word-event memory, no keyed cells | HSN write | HSN write, keyed read zeroed | Word-event memory - bar | HSN write - word-event memory | The keyed read at the byte (on - zeroed) | First-mention bytes that read an entry | Bytes a document |
|---|---|---|---|---|---|---|---|---|---:|---:|
| code native | 74.91 / 1.2087 | 73.78 / 1.2652 | 74.19 / 1.2467 | 73.81 / 1.2724 | 73.43 / 1.2804 | -0.72 / +0.0380 | -0.38 / +0.0257 | +0.38 / -0.0080 | 43 % | 6,232 |
| bio prose | 77.08 / 0.9908 | 75.60 / 1.0562 | 77.16 / 0.9912 | 76.63 / 1.0143 | 76.80 / 1.0038 | +0.08 / +0.0004 | -0.53 / +0.0231 | -0.17 / +0.0105 | 25 % | 1,318 |
| code prose | 74.12 / 1.2007 | 73.92 / 1.2108 | 74.75 / 1.1682 | 74.32 / 1.1938 | 74.47 / 1.1827 | +0.63 / -0.0325 | -0.43 / +0.0256 | -0.15 / +0.0111 | 33 % | 2,573 |
| chem prose | 75.46 / 1.0841 | 73.43 / 1.1725 | 75.10 / 1.1042 | 73.53 / 1.1728 | 73.98 / 1.1451 | -0.36 / +0.0201 | -1.57 / +0.0686 | -0.45 / +0.0277 | 50 % | 12,132 |
| phys prose | 80.06 / 0.8473 | 78.61 / 0.9064 | 79.97 / 0.8510 | 79.57 / 0.8708 | 79.72 / 0.8624 | -0.09 / +0.0037 | -0.40 / +0.0198 | -0.15 / +0.0084 | 24 % | 1,061 |
| phys native | 73.75 / 1.1678 | 72.49 / 1.2233 | 73.44 / 1.1883 | 72.60 / 1.2275 | 72.99 / 1.2030 | -0.31 / +0.0205 | -0.84 / +0.0392 | -0.39 / +0.0245 | 48 % | 13,882 |
| chem native | 75.68 / 0.9847 | 75.31 / 1.0086 | 75.37 / 0.9961 | 75.32 / 1.0001 | 75.34 / 0.9998 | -0.31 / +0.0114 | -0.05 / +0.0040 | -0.02 / +0.0003 | 55 % | 1,457 |

- On every set the word-event memory's first mentions are within 0.72 points of the bar's
  (mean -0.15; ahead on code prose and bio prose), with the HSN write's reader.
- On every set the HSN write is behind that memory: 0.05 (SMILES) to 1.57 points (chem
  prose), mean 0.60. The two sets with the longest documents, chem prose and phys native
  (12k and 14k bytes a document; the others 1k to 6k), lose the most (1.57 and 0.84).
- The read at the byte: -0.15 to -0.45 points on five sets, -0.02 on SMILES, +0.38 on code
  native.

First mentions of words that start in a document's first 256 bytes, where no keyed entry is
readable:

| Set | Bytes | Bar | Word-event memory, no keyed cells | HSN write | HSN write - bar | HSN write - word-event memory |
|---|---:|---|---|---|---|---|
| code native | 109,533 | 83.28 / 0.8178 | 82.70 / 0.8517 | 82.18 / 0.8761 | -1.10 / +0.0583 | -0.52 / +0.0244 |
| bio prose | 282,821 | 76.98 / 1.0096 | 76.78 / 1.0215 | 76.34 / 1.0383 | -0.64 / +0.0287 | -0.44 / +0.0168 |
| code prose | 213,011 | 76.75 / 1.0601 | 77.32 / 1.0311 | 77.11 / 1.0419 | +0.36 / -0.0182 | -0.21 / +0.0108 |
| chem prose | 65,681 | 77.26 / 1.0135 | 76.80 / 1.0366 | 75.58 / 1.0828 | -1.68 / +0.0693 | -1.22 / +0.0462 |
| phys prose | 279,171 | 81.40 / 0.8075 | 81.13 / 0.8185 | 80.84 / 0.8335 | -0.56 / +0.0260 | -0.29 / +0.0150 |
| phys native | 53,212 | 77.46 / 1.0043 | 77.03 / 1.0299 | 76.35 / 1.0574 | -1.11 / +0.0531 | -0.68 / +0.0275 |
| chem native | 184,236 | 76.23 / 0.9655 | 75.85 / 0.9769 | 75.80 / 0.9791 | -0.43 / +0.0136 | -0.05 / +0.0022 |

The HSN write is behind the word-event memory there too (0.05 to 1.22 points): this part is
how the model was trained, not what it reads.

The seed pairs that exist:

| Set | Class | HSN write s0 | HSN write s1 | s1 - s0 | Bar s0 | Bar s1 | s1 - s0 | HSN write - bar, s0 | HSN write - bar, s1 |
|---|---|---|---|---|---|---|---|---|---|
| chem prose | all | 74.65 / 1.2524 | 74.71 / 1.2497 | +0.06 / -0.0027 | 74.34 / 1.2688 | 74.39 / 1.2668 | +0.05 / -0.0020 | +0.31 / -0.0164 | +0.32 / -0.0171 |
| chem prose | first | 73.53 / 1.1728 | 73.58 / 1.1681 | +0.05 / -0.0047 | 75.46 / 1.0841 | 75.41 / 1.0854 | -0.05 / +0.0013 | -1.93 / +0.0887 | -1.83 / +0.0827 |
| phys prose | all | 75.23 / 1.1886 | 75.12 / 1.1934 | -0.11 / +0.0048 | 74.94 / 1.2007 | 74.99 / 1.1978 | +0.05 / -0.0029 | +0.29 / -0.0121 | +0.13 / -0.0044 |
| phys prose | first | 79.57 / 0.8708 | 79.42 / 0.8756 | -0.15 / +0.0048 | 80.06 / 0.8473 | 80.17 / 0.8419 | +0.11 / -0.0054 | -0.49 / +0.0235 | -0.75 / +0.0337 |
| phys native | all | 73.72 / 1.3222 | 73.68 / 1.3234 | -0.04 / +0.0012 | 73.00 / 1.3534 | 73.04 / 1.3523 | +0.04 / -0.0011 | +0.72 / -0.0312 | +0.64 / -0.0289 |
| phys native | first | 72.60 / 1.2275 | 72.60 / 1.2265 | +0.00 / -0.0010 | 73.75 / 1.1678 | 73.82 / 1.1651 | +0.07 / -0.0027 | -1.15 / +0.0597 | -1.22 / +0.0614 |
| chem native | all | 78.52 / 0.8746 | 78.56 / 0.8736 | +0.04 / -0.0010 | 78.85 / 0.8623 | 78.85 / 0.8620 | +0.00 / -0.0003 | -0.33 / +0.0123 | -0.29 / +0.0116 |
| chem native | first | 75.32 / 1.0001 | 75.34 / 0.9984 | +0.02 / -0.0017 | 75.68 / 0.9847 | 75.81 / 0.9835 | +0.13 / -0.0012 | -0.36 / +0.0154 | -0.47 / +0.0149 |

## 5. The three explanations

| Explanation | Verdict | Size, points of first-mention accuracy |
|---|---|---|
| **Schedule** | **Yes, as the width of the step and not the number of steps**: consecutive windows of the same rows in one update. The largest part on chem prose. | Three windows against one: -0.26 (bio prose), -0.35 (code native), -1.04 (chem prose, with the HSN's write in the same step). Two windows on chem prose: half of it back (+0.54). Three times the steps at a third of the rows: +0.01, -0.06. |
| **Interference** | **Yes at the read, small and built into the prefix key.** A second part on the bytes the read leaves alone. | The read at the byte: -0.15 to -0.45 on five sets, -0.02 SMILES, +0.38 code native. Trained with the keyed read, bytes without an entry: -0.16 (bio prose, at the noise), -0.46 (code native), -0.41 (chem prose). |
| **Capacity** | **The largest part on code native, small elsewhere; and the lever that repairs.** The word-event memory with the same 160 x 4 reader is within 0.4 points of the bar, or ahead, on six sets. | That memory against the bar: -0.72 (code native) to +0.63 on seven sets, mean -0.15. The 160 x 8 reader on the HSN write: +1.25 (code native), +1.01 (chem prose), at 4.64M. |
| The HSN's own write | **Ruled out.** | -0.02 (bio prose), +0.07 (code native) against the table on the same schedule. |
| The number of optimiser steps | **Ruled out.** | +0.01 (chem prose), -0.06 (code native). |

What is not known:

- **Why a wider step trains a weaker predictor.** The reading that fits is that consecutive
  windows of one document are redundant, so that a step of three holds less than three steps
  of one: it fits the order of the sets by document length, the 3 x 11 runs (more steps, fewer
  documents a step, the same result) and the two-window run. It is not tested directly. Chem
  prose has no table arm on the three-window step, so there the step and the HSN's write are
  not separated (on the two sets where they are, the write is -0.02 and +0.07).
- **Why the model trained with the keyed read is a little worse where the read is silent**
  (0.16 to 0.46 points). The decoder is one two-layer network of 512 hidden units for both
  cases; nothing here tests that.
- The other four sets have no table arms: their split of the HSN write's loss into the keyed
  cells and the step is not measured.

## 6. What I would run next

1. **Two-window steps on code native and bio prose, and a second seed on chem prose.** Does
   the trade of run 6 (first mentions +0.5, recall -1.6) hold where the three-window step
   costs 0.3 points, and is the recall loss more than one run's noise? 25 minutes each.
2. **The size-matched reader shift** (spec written, not run:
   `first-mention/specs/fields_27k_fm_shift.yaml`): the HSN write with reader 160 x 7 and a
   unit bank of 2, 3,344,267 parameters, 9,000 x 3, code native and chem prose, about 35
   minutes each. It asks whether the reader's share of the parameters repairs first mentions
   without the size, and what the smaller bank costs in recall. Four CPU steps of it train
   (the eager event loop; the fused block with a bank of 2 is untried).
3. **The table on the three-window step on chem prose** (spec written, not run:
   `fields_27k_fm_table_ga3.yaml`, 21 minutes): separates the step from the HSN's write on
   the set where the step costs most.
4. **A second seed of the chem prose chain** (word-event memory, table on both schedules, HSN
   write), and the table arms on phys native, the other set with a large loss.
5. If run 6's trade is confirmed: a trainer option that gives the write its cross-window
   gradient without widening every step (for example a three-window segment every n-th step
   and single-window steps between). A trainer option, no model equation; it needs a build
   and its tests. The by-rule table on single-window steps is the mark it has to reach on
   chem prose: first mentions 74.57, rare repeats 73.88 and 69.11.
6. Nothing is proposed for the read's own cost at first mentions: it is 0.15 to 0.45 points,
   a rule on past bytes recovers at most 0.06, and the same read is worth 9 to 23 points on
   the rare repeats beyond 256 bytes.

## Tables

The models on the three sets with the full chain. "First, no entry read" and "First, entry
read" split the first-mention bytes by the 160 x 4 HSN write's own record of its keyed read.
GDN-w has no per-position dump (another environment); its row is the scorer's.

**Code native**

| Model | Reader | Steps x windows | Parameters | ms / step | All bytes | First mentions | First, no entry read | First, entry read | Rare repeats 256-1023 | Rare repeats 1024+ |
|---|---|---|---:|---:|---|---|---|---|---|---|
| **bar**: memory off | 160 x 8 | 27,000 x 1 | 3,124,752 | 28.8 | 80.40 / 0.9999 | 74.91 / 1.2087 | 77.97 / 1.0831 | 70.86 / 1.3746 | 70.29 / 1.5295 | 69.72 / 1.5432 |
| memory off | 160 x 8 | 9,000 x 3 | 3,124,752 | 84.7 | 79.81 / 1.0346 | 74.11 / 1.2497 | 77.18 / 1.1255 | 70.07 / 1.4138 | 69.46 / 1.5771 | 68.75 / 1.5934 |
| memory off | 160 x 4 | 27,000 x 1 | 1,887,632 | 15.9 | 79.56 / 1.0471 | 73.78 / 1.2652 | 76.89 / 1.1393 | 69.68 / 1.4316 | 69.13 / 1.5980 | 68.51 / 1.6091 |
| memory off | 232 x 4 | 27,000 x 1 | 3,338,468 | 28.0 | 79.75 / 1.0341 | 74.10 / 1.2467 | 77.22 / 1.1200 | 69.99 / 1.4142 | 69.48 / 1.5735 | 68.79 / 1.5909 |
| word-event memory, no keyed cells | 160 x 4 | 27,000 x 1 | 3,298,105 | 61.5 | 79.89 / 1.0284 | 74.19 / 1.2467 | 77.24 / 1.1224 | 70.15 / 1.4110 | 69.63 / 1.5763 | 68.98 / 1.5906 |
| + keyed cells, table (`bytes`) | 160 x 4 | 27,000 x 1 | 3,397,433 | 48.8 | 80.90 / 0.9810 | 74.09 / 1.2591 | 76.78 / 1.1452 | 70.53 / 1.4097 | 79.91 / 1.0646 | 75.90 / 1.2688 |
| - the same, keyed read zeroed | | | | | 79.75 / 1.0353 | 73.76 / 1.2660 | 76.77 / 1.1449 | 69.78 / 1.4262 | 68.22 / 1.6328 | 67.88 / 1.6395 |
| + keyed cells, table (`bytes`) | 160 x 4 | 9,000 x 3 | 3,397,433 | 136.8 | 80.63 / 0.9931 | 73.74 / 1.2772 | 76.42 / 1.1626 | 70.19 / 1.4286 | 79.74 / 1.0728 | 75.68 / 1.2788 |
| - the same, keyed read zeroed | | | | | 79.44 / 1.0493 | 73.35 / 1.2851 | 76.41 / 1.1624 | 69.32 / 1.4473 | 67.86 / 1.6561 | 67.31 / 1.6636 |
| **HSN write** (`word`, tbptt 3) | 160 x 4 | 9,000 x 3 | 3,405,689 | 162.1 | 80.87 / 0.9765 | 73.81 / 1.2724 | 76.52 / 1.1553 | 70.22 / 1.4271 | 80.25 / 1.0169 | 76.39 / 1.2019 |
| - the same, keyed read zeroed | | | | | 79.44 / 1.0492 | 73.43 / 1.2804 | 76.52 / 1.1553 | 69.35 / 1.4458 | 67.91 / 1.6541 | 67.24 / 1.6648 |
| HSN write, 27,000 updates | 160 x 4 | 27,000 x 3 (11 rows) | 3,405,689 | 112.3 | 80.90 / 0.9794 | 73.75 / 1.2786 | 76.48 / 1.1598 | 70.15 / 1.4355 | 80.60 / 1.0018 | 76.53 / 1.1983 |
| - the same, keyed read zeroed | | | | | 79.41 / 1.0555 | 73.34 / 1.2878 | 76.48 / 1.1595 | 69.20 / 1.4575 | 67.72 / 1.6694 | 67.09 / 1.6764 |
| HSN write, reader 160 x 8 | 160 x 8 | 9,000 x 3 | 4,642,809 | 208.8 | 81.72 / 0.9300 | 75.06 / 1.2082 | 77.76 / 1.0899 | 71.48 / 1.3645 | 81.06 / 0.9776 | 77.46 / 1.1538 |
| - the same, keyed read zeroed | | | | | 80.37 / 0.9973 | 74.71 / 1.2149 | 77.76 / 1.0897 | 70.67 / 1.3804 | 69.23 / 1.5778 | 68.94 / 1.5783 |
| TXL widened | - | 27,000 x 1 | 3,426,304 | 19.2 | 80.85 / 0.9689 | 75.04 / 1.1995 | 77.97 / 1.0804 | 71.16 / 1.3569 | 77.57 / 1.1534 | 69.95 / 1.5328 |
| GDN widened (the scorer's rows) | - | 27,000 x 1 | 3,407,440 | 59.9 | 80.82 / 0.9544 | 75.33 / 1.1857 | | | 82.18 / 0.8709 | 71.81 / 1.4374 |

**Chem prose**

| Model | Reader | Steps x windows | Parameters | ms / step | All bytes | First mentions | First, no entry read | First, entry read | Rare repeats 256-1023 | Rare repeats 1024+ |
|---|---|---|---:|---:|---|---|---|---|---|---|
| **bar**: memory off | 160 x 8 | 27,000 x 1 | 3,124,752 | 28.8 | 74.34 / 1.2688 | 75.46 / 1.0841 | 82.70 / 0.7916 | 68.22 / 1.3773 | 54.23 / 2.5194 | 57.01 / 2.2454 |
| memory off | 160 x 4 | 27,000 x 1 | 1,887,632 | 15.9 | 72.89 / 1.3418 | 73.43 / 1.1725 | 80.85 / 0.8719 | 65.99 / 1.4737 | 51.39 / 2.6572 | 54.49 / 2.3835 |
| word-event memory, no keyed cells | 160 x 4 | 27,000 x 1 | 3,298,105 | 69.1 | 74.20 / 1.2758 | 75.10 / 1.1042 | 82.28 / 0.8149 | 67.90 / 1.3941 | 52.68 / 2.6041 | 56.00 / 2.3312 |
| + keyed cells, table (`bytes`) | 160 x 4 | 27,000 x 1 | 3,397,433 | 50.6 | 75.09 / 1.2325 | 74.57 / 1.1254 | 81.87 / 0.8301 | 67.27 / 1.4212 | 73.88 / 1.3906 | 69.11 / 1.6284 |
| - the same, keyed read zeroed | | | | | 74.01 / 1.2835 | 74.84 / 1.1105 | 81.94 / 0.8270 | 67.72 / 1.3946 | 50.96 / 2.6362 | 54.42 / 2.3544 |
| **HSN write** (`word`, tbptt 3) | 160 x 4 | 9,000 x 3 | 3,405,689 | 170.5 | 74.65 / 1.2524 | 73.53 / 1.1728 | 81.18 / 0.8593 | 65.87 / 1.4868 | 72.70 / 1.4279 | 67.95 / 1.6400 |
| - the same, keyed read zeroed | | | | | 73.16 / 1.3252 | 73.98 / 1.1451 | 81.18 / 0.8593 | 66.76 / 1.4315 | 49.30 / 2.7122 | 53.33 / 2.4085 |
| HSN write, two-window steps (tbptt 2) | 160 x 4 | 13,500 x 2 | 3,405,689 | 107.5 | 74.91 / 1.2395 | 74.07 / 1.1493 | 81.59 / 0.8416 | 66.55 / 1.4577 | 71.06 / 1.5282 | 66.41 / 1.7177 |
| - the same, keyed read zeroed | | | | | 73.60 / 1.3027 | 74.45 / 1.1257 | 81.61 / 0.8405 | 67.27 / 1.4115 | 50.03 / 2.6836 | 53.94 / 2.3806 |
| HSN write, 27,000 updates | 160 x 4 | 27,000 x 3 (11 rows) | 3,405,689 | 115.6 | 74.69 / 1.2555 | 73.54 / 1.1742 | 81.13 / 0.8636 | 65.93 / 1.4855 | 73.54 / 1.4137 | 68.48 / 1.6122 |
| - the same, keyed read zeroed | | | | | 73.15 / 1.3311 | 74.00 / 1.1483 | 81.17 / 0.8617 | 66.82 / 1.4355 | 49.02 / 2.7506 | 53.07 / 2.4230 |
| HSN write, reader 160 x 8 | 160 x 8 | 9,000 x 3 | 4,642,809 | 219.0 | 75.42 / 1.2138 | 74.54 / 1.1280 | 82.07 / 0.8180 | 67.00 / 1.4386 | 74.50 / 1.3448 | 69.04 / 1.5860 |
| - the same, keyed read zeroed | | | | | 73.98 / 1.2846 | 74.96 / 1.1032 | 82.10 / 0.8166 | 67.81 / 1.3904 | 50.60 / 2.6273 | 54.67 / 2.3373 |
| TXL widened | - | 27,000 x 1 | 3,426,304 | 19.2 | 73.85 / 1.2831 | 75.25 / 1.0947 | 82.53 / 0.7985 | 67.95 / 1.3916 | 60.19 / 2.1373 | 56.81 / 2.2637 |
| GDN widened (the scorer's rows) | - | 27,000 x 1 | 3,407,440 | 59.9 | 74.81 / 1.2283 | 76.68 / 1.0362 | | | 64.16 / 1.7942 | 59.66 / 2.0530 |

**Bio prose**

| Model | Reader | Steps x windows | Parameters | ms / step | All bytes | First mentions | First, no entry read | First, entry read | Rare repeats 256-1023 | Rare repeats 1024+ |
|---|---|---|---:|---:|---|---|---|---|---|---|
| **bar**: memory off | 160 x 8 | 27,000 x 1 | 3,124,752 | 28.8 | 73.32 / 1.2824 | 77.08 / 0.9908 | 81.12 / 0.8230 | 65.11 / 1.4877 | 66.82 / 1.5571 | 71.11 / 1.3080 |
| memory off | 160 x 8 | 9,000 x 3 | 3,124,752 | 84.9 | 72.72 / 1.3128 | 76.18 / 1.0299 | 80.20 / 0.8620 | 64.26 / 1.5273 | 65.83 / 1.6130 | 69.86 / 1.3609 |
| memory off | 160 x 4 | 27,000 x 1 | 1,887,632 | 16.0 | 72.08 / 1.3449 | 75.60 / 1.0562 | 79.68 / 0.8856 | 63.50 / 1.5616 | 65.34 / 1.6350 | 69.38 / 1.3726 |
| memory off | 232 x 4 | 27,000 x 1 | 3,338,468 | 27.9 | 72.89 / 1.3015 | 76.59 / 1.0087 | 80.68 / 0.8375 | 64.45 / 1.5158 | 66.60 / 1.5646 | 70.71 / 1.3239 |
| word-event memory, no keyed cells | 160 x 4 | 27,000 x 1 | 3,298,105 | 68.5 | 73.42 / 1.2801 | 77.16 / 0.9912 | 81.11 / 0.8272 | 65.46 / 1.4771 | 66.69 / 1.5745 | 70.59 / 1.3221 |
| + keyed cells, table (`bytes`) | 160 x 4 | 27,000 x 1 | 3,397,433 | 50.9 | 74.21 / 1.2442 | 76.91 / 1.0036 | 80.95 / 0.8335 | 64.94 / 1.5074 | 82.69 / 0.8536 | 80.45 / 0.9216 |
| - the same, keyed read zeroed | | | | | 73.28 / 1.2862 | 77.03 / 0.9956 | 80.95 / 0.8331 | 65.43 / 1.4768 | 65.49 / 1.6263 | 70.31 / 1.3616 |
| + keyed cells, table (`bytes`) | 160 x 4 | 9,000 x 3 | 3,397,433 | 140.2 | 74.06 / 1.2508 | 76.65 / 1.0134 | 80.73 / 0.8416 | 64.57 / 1.5222 | 82.60 / 0.8597 | 80.73 / 0.9160 |
| - the same, keyed read zeroed | | | | | 73.11 / 1.2935 | 76.78 / 1.0052 | 80.74 / 0.8411 | 65.04 / 1.4909 | 65.42 / 1.6341 | 69.70 / 1.3631 |
| **HSN write** (`word`, tbptt 3) | 160 x 4 | 9,000 x 3 | 3,405,689 | 166.4 | 74.18 / 1.2436 | 76.63 / 1.0143 | 80.71 / 0.8403 | 64.55 / 1.5296 | 83.27 / 0.8056 | 81.39 / 0.8635 |
| - the same, keyed read zeroed | | | | | 73.10 / 1.2941 | 76.80 / 1.0038 | 80.71 / 0.8403 | 65.19 / 1.4880 | 65.47 / 1.6299 | 69.28 / 1.3758 |
| TXL widened | - | 27,000 x 1 | 3,426,304 | 19.2 | 74.12 / 1.2414 | 77.46 / 0.9744 | 81.47 / 0.8059 | 65.55 / 1.4734 | 76.51 / 1.1155 | 71.61 / 1.2902 |
| GDN widened (the scorer's rows) | - | 27,000 x 1 | 3,407,440 | 59.9 | 73.72 / 1.2496 | 78.51 / 0.9270 | | | 76.16 / 1.0801 | 75.58 / 1.0848 |

## Where things are

`~/hsn-experiments/first-mention/`:

- `fm_dump.py` (the per-position dump and the zeroed pass), `fm_lib.py` (classes, the by-rule
  record of an entry), `fm_tables.py`, `fm_steps.py`, `fm_gates.py`, `fm_cross.py`,
  `fm_doc.py` (the tables), `build_doc.py` and `doc_prose.md` (this document).
- `dumps/*.npz`: 57 runs' per-position losses and hits (2.0 GB), `classes/*.npz` the classes
  of the seven sets, `*_tables.json` and `logs/tables_*.md` every table of every set.
- `specs/`: `fields_27k_fm_reader.yaml` (runs 1, 2), `fields_27k_fm_sched.yaml` (3, 4),
  `fields_27k_fm_table.yaml` (5), `fields_27k_fm_seg2.yaml` (6); written and not run:
  `fields_27k_fm_shift.yaml`, `fields_27k_fm_table_ga3.yaml`.
- `runs/`: the six runs with their last checkpoints; `experiments.sqlite` their database;
  `runs_fm1.sh`, `runs_fm2.sh`, `runs_fm5.sh`, `runs_fm7.sh` the chains that ran (run lines
  `ffm1` to `ffm6` in `~/hsn-experiments/overnight/overnight.log`).

## Follow-up: the size-matched reader (27 Nov 2026)

The reader shift of "What I would run next" (item 2) ran on 27 Nov 2026 on all seven sets: the
HSN write with the reader 160 x 7 (the top block unrotated and normalised, as the HSN write's)
and a unit bank of 2, 3,344,267 parameters against 3,405,689, 9,000 steps of 3 windows, seed 0;
seed 1 on code native and chem prose. Specs `fields_27k_fm_shift.yaml` (code native, chem prose)
and `fields_27k_fm_shift_all.yaml` (the other five, seed 1), tree `115cbaf`, run lines `ffm7` to
`ffm15`. Code native and chem prose ran without `hardware.reader_compile`, the other five sets
with it (on code native the compiled reader tied the HSN write's quality, `word_cells.md`). Since
28 Nov 2026 it is a recipe, `hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml`
(`docs/amendments/word_cells.md`, "The reader-shift recipe (28 Nov 2026)"). Scored as above
(`fm_dump_rc.py` reads the compiled reader's runs eagerly); GDN-w's row is the scorer's.

First mentions:

| Set | HSN write | Reader shift | Bar | TXL-w | GDN-w | Shift - HSN write | Shift - bar |
|---|---|---|---|---|---|---|---|
| code native | 73.81 / 1.2724 | 74.78 / 1.2224 | 74.91 / 1.2087 | 75.04 / 1.1995 | 75.33 / 1.1857 | +0.97 / -0.0500 | -0.13 / +0.0137 |
| bio prose | 76.63 / 1.0143 | 77.50 / 0.9752 | 77.08 / 0.9908 | 77.46 / 0.9744 | 78.51 / 0.9270 | +0.87 / -0.0391 | +0.42 / -0.0156 |
| code prose | 74.32 / 1.1938 | 74.91 / 1.1634 | 74.12 / 1.2007 | 75.36 / 1.1384 | 76.20 / 1.0975 | +0.59 / -0.0304 | +0.79 / -0.0373 |
| chem prose | 73.53 / 1.1728 | 74.28 / 1.1396 | 75.46 / 1.0841 | 75.25 / 1.0947 | 76.68 / 1.0362 | +0.75 / -0.0332 | -1.18 / +0.0555 |
| phys prose | 79.57 / 0.8708 | 80.22 / 0.8416 | 80.06 / 0.8473 | 80.32 / 0.8355 | 81.43 / 0.7854 | +0.65 / -0.0292 | +0.16 / -0.0057 |
| phys native | 72.60 / 1.2275 | 73.11 / 1.2015 | 73.75 / 1.1678 | 73.85 / 1.1662 | 74.49 / 1.1354 | +0.51 / -0.0260 | -0.64 / +0.0337 |
| chem native (SMILES) | 75.32 / 1.0001 | 75.51 / 0.9856 | 75.68 / 0.9847 | 75.60 / 0.9818 | 76.11 / 0.9616 | +0.19 / -0.0145 | -0.17 / +0.0009 |
| mean | 75.11 | 75.76 | 75.87 | 76.13 | 76.96 | +0.65 | -0.11 |

- **Verdict: the reader's share of the parameters gives back most of the first-mention loss
  without the size.** +0.19 to +0.97 points on every set (mean +0.65), of the HSN write's mean
  0.75 behind the bar; on code native and chem prose it is 0.97 of the 160 x 8 reader's 1.25 and
  0.75 of its 1.01 (runs 1 and 2, 4.64M), at 1.8 % fewer parameters than the HSN write.
- **The gain is on the bytes the keyed read leaves alone**: first mentions that read no entry
  rise by 0.24 to 0.92 points (code native 77.44 against 76.52, chem prose 81.78 against 81.18).
  The read's own cost at first mentions is what it was (on - zeroed: +0.39 code native, -0.47
  chem prose, -0.14 to -0.47 on the other prose and native sets, -0.01 SMILES; the HSN write
  +0.38, -0.45, -0.15 to -0.39, -0.02): it is still the price of the prefix key.
- **The smaller bank costs no recall.** Rare repeats 1,024+ bytes back rise by 0.91 to 2.63
  points on the six sets that have them (code native 77.49 against 76.39, chem prose 69.02
  against 67.95, phys native 67.30 against 64.67; the 160 x 8 reader had 77.46 and 69.04), and
  rare repeats 256-1023 rise on all seven sets.
- **Seed 1** (the scorer's text): code native first mentions 74.40 (seed 0 74.78), all bytes
  81.36 / 0.9507 (81.56 / 0.9384); chem prose first mentions 74.28 (seed 0 74.28; the HSN write's
  seed 1 73.58, the bar's 75.41), all bytes 75.27 / 1.2202 (75.17 / 1.2260).

The bad news:

- **It does not reach the bar on every set.** The bar is still ahead on four of seven (chem
  prose by 1.18 points, phys native 0.64, chem native 0.17, code native 0.13); the parts this
  shift does not touch, the three-window step and the read at the byte, remain. In bits the bar
  is ahead on the same four.
- **GDN-w is ahead on first mentions on every set** (by 0.55 to 2.40 points, mean 1.20) and
  TXL-w on six of the seven (all but bio prose, by 0.09 to 0.97 points; in bits TXL-w is ahead
  on all seven: on bio prose 0.9744 against 0.9752, so accuracy and bits rank them differently
  there). GDN-w still leads rare repeats 256-1023 bytes back on code native (82.18 against
  80.98) and code prose (79.68 against 78.06).
- **The bank has two units**, not eight: the cells have two units to choose from.
- **It is slower**: 155.6 to 169.4 ms a step with the compiled reader on five sets (the HSN write
  138.4 on bio prose in `docs/wcells_speed.md`'s timing, so about 13 % slower), 182.5 and 188.4
  ms without it on code native and chem prose (the HSN write 150.8 on code native on the same
  tree, about 21 %). TXL-w is about 2.8 times as fast a window.
- **One seed on five sets**, and code native's seed pair differs by 0.38 points of first
  mentions and 0.012 bits over all bytes, more than the earlier seed pairs of the HSN write and
  the bar (0.00 to 0.15 points, 0.0003 to 0.005 bits).
- A reader 160 x 6 with a bank of 4 units (3,364,741 parameters) is under test.

| Run | Set | Seed | `reader_compile` | ms / step (check / run median) | Dev, whole set |
|---|---|---|---|---|---|
| 7 | code native | 0 | off | 181 / 183 | 81.66 / 0.9328 |
| 8 | chem prose | 0 | off | 188 / 188 | 75.12 / 1.2293 |
| 9 | bio prose | 0 | default | 156 / 156 | 74.82 / 1.2102 |
| 10 | code prose | 0 | default | 157 / 158 | 76.06 / 1.2095 |
| 11 | phys prose | 0 | default | 154 / 156 | 75.77 / 1.1607 |
| 12 | phys native | 0 | default | 158 / 160 | 73.83 / 1.3130 |
| 13 | chem native | 0 | default | 169 / 169 | 78.81 / 0.8611 |
| 14 | code native | 1 | off | 182 / 182 | 81.45 / 0.9455 |
| 15 | chem prose | 1 | off | 190 / 189 | 75.20 / 1.2251 |

## Follow-up: step width on the reader shift, and mixed widths (28-29 Nov 2026)

Run 6 found that on chem prose the width of the step trades first mentions against the write's
recall. Two runs a set test that on the reader shift (the recipe
`hsn_t_memory_words_carry_bal_qk_write_r7u2.yaml`, the follow-up above): code native and chem
prose, seed 0, without `hardware.reader_compile`, against the reader shift's three-window pair
(seeds 0 and 1, run lines `ffm7`, `ffm8`, `ffm14`, `ffm15`, also without it).

- **Two-window steps**: `train.tbptt_windows=2 train.grad_accum=2`, 13,500 steps of 2 windows,
  run 6 repeated on the reader shift. Spec
  `~/hsn-experiments/first-mention/specs/fields_27k_fm_shift_seg2.yaml`, tree `115cbaf`, arm
  ids `e7dea60dbd28e587` (code native) and `c46a63a7b0c6a048` (chem prose), run lines `fair9`
  and `fair10`.
- **Mixed widths**: an opt-in training key, `train.tbptt_wide_every` (n): every n-th optimiser
  step is one gradient segment of `train.tbptt_windows` windows, the others are single-window
  steps; the run's step count keeps the window budget. Built on branch `claude/mixed-width`
  (`b6c5bcc`, its `docs/tbptt_windows.md`), not merged and not pushed. Off, training is
  bit-identical to main (CPU and card); on, the write's own parameters get a gradient only on
  the wide steps. Run with n = 3 (every third step the recipe's three windows): 16,200 steps,
  27,000 windows; spec `~/hsn-experiments/mixed-width/specs/fields_27k_mw3.yaml`, tree
  `b6c5bcc`, arm ids `612de581652185e9` (code native) and `d021380f1d6359fd` (chem prose), run
  lines `fbs7` and `fbs8`.

Scored as above: the whole dev set, and the classes on the first 6M bytes of dev at most
(`fm_summary.py`).

| Run | Dev, whole set | All bytes | First mentions | Rare repeats 256-1023 | Rare repeats 1,024+ |
|---|---|---|---|---|---|
| code native: three-window, seed 0 | 81.66 / 0.9328 | 81.56 / 0.9384 | 74.78 / 1.2224 | 80.98 / 0.9767 | 77.49 / 1.1477 |
| code native: three-window, seed 1 | 81.45 / 0.9455 | 81.36 / 0.9507 | 74.40 / 1.2440 | 80.72 / 0.9927 | 77.09 / 1.1697 |
| code native: **two-window** | 81.46 / 0.9451 | 81.36 / 0.9506 | 74.59 / 1.2327 | 79.94 / 1.0434 | 76.65 / 1.1955 |
| code native: **mixed widths, n = 3** | 81.27 / 0.9578 | 81.15 / 0.9640 | 74.23 / 1.2526 | 79.55 / 1.0589 | 76.33 / 1.2114 |
| chem prose: three-window, seed 0 | 75.12 / 1.2293 | 75.17 / 1.2260 | 74.28 / 1.1396 | 73.79 / 1.3684 | 69.02 / 1.5815 |
| chem prose: three-window, seed 1 | 75.20 / 1.2251 | 75.27 / 1.2202 | 74.28 / 1.1381 | 74.37 / 1.3407 | 69.89 / 1.5224 |
| chem prose: **two-window** | 75.28 / 1.2211 | 75.35 / 1.2164 | 74.74 / 1.1181 | 71.90 / 1.4875 | 68.07 / 1.6420 |
| chem prose: **mixed widths, n = 3** | 74.85 / 1.2451 | 74.90 / 1.2420 | 74.14 / 1.1455 | 70.52 / 1.5568 | 65.95 / 1.7523 |

Two-window steps, against the mean of the three-window pair:

- **On chem prose the trade of run 6 holds**: first mentions +0.46 points, rare repeats 256-1023
  -2.18 and 1,024+ -1.39, all bytes +0.13; on the whole dev set 0.006 bits better (1.2211
  against 1.2272).
- **On code native there is no first-mention gain** (74.59 against a pair mean of 74.59; the
  pair itself differs by 0.38) and recall falls (-0.91 and -0.64 points); the whole dev set is
  0.006 bits worse (0.9451 against 0.9392). So the trade does not carry to code native.
- A window costs the same: a two-window step is 122 ms (code native) and 126 ms (chem prose),
  run medians, 61 and 63 ms a window, against 182 to 183 and 188 to 189 ms for three windows (61
  and 63 ms a window).

Mixed widths:

- **Verdict: worse than the three-window pair and than two-window steps on every column of both
  sets.** Against the pair mean: the whole dev set 0.019 bits worse on code native (0.9578
  against 0.9392) and 0.018 on chem prose (1.2451 against 1.2272); first mentions -0.36 and
  -0.14 points; rare repeats 256-1023 -1.30 and -3.56; 1,024+ -0.96 and -3.51.
- Recall falls as the write trains on one step in three, and first mentions do not gain, not
  even on chem prose, where two-window steps gained 0.46.
- A window costs about what it does in the recipe: the median step, a single-window one, is 63
  ms (code native) and 66 ms (chem prose), against 61 and 63 ms a window for three-window steps.
- **Dropped by the user on 30 Nov 2026** ("Let's drop the mixed width"). n = 6
  (`fields_27k_mw6.yaml`) was not run; the branch stays unmerged as a record.

Where things are: `~/hsn-experiments/first-mention` (`dumps/`, `fm_summary.py`, `specs/`, the
two-window runs in `runs/fields_27k_fm_shift_seg2`) and `~/hsn-experiments/mixed-width` (its own
database, `specs/`, `runs/`).
