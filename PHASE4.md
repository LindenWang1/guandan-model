# Phase 4: Averaging, Step Size and Precision

Written before any Phase 4 training or game. Phases 1 to 3
([PREREGISTRATION.md](PREREGISTRATION.md), [PHASE2.md](PHASE2.md),
[PHASE3.md](PHASE3.md)) are finished and their results stay as reported.
Phase 4 is exploratory.

## What Phase 3 Found

- Continuing to train the Phase 1 network at learning rate 5×10⁻⁵ instead of
  3×10⁻⁴ is worth 0.93 levels per hand against Hard; training against Hard
  and Expert did not help.
- The chosen Phase 3 version (iteration 300 of the self-play-only run v3a,
  always passing to a winning partner) played Hard about evenly on fresh
  deals (−0.01, −0.14 to +0.11). Its lead over the Phase 2 version (+0.15,
  −0.01 to +0.31) was not conclusive on 500 deals.
- After iteration 50, v3a's checkpoints scored between −0.41 and +0.08 on
  the 200 choice deals with no trend. Some of that spread is the noise of 200
  deals; some may be real wobble from training on the latest games only.

## Questions

1. **Averaging.** Is the average of the gentle run's weights, taken over its
   checkpoints, stronger than a single checkpoint?
2. **Step size.** How small does the learning rate need to be? Two more
   self-play-only runs at 1×10⁻⁵ and 1×10⁻⁴ give four learning rates with v3a
   (5×10⁻⁵) and v3b (3×10⁻⁴).
3. **Precision.** On ten times as many fresh deals, is the kept version
   better than the Phase 2 version?
4. **Calibration.** Does the network's own prediction of a hand's result
   match how the hand ends?

Neural agents play a hand in a few hundredths of a second, so the self-play
comparisons can use thousands of deals. Search cannot: it takes about 2.5
seconds per hand.

## 1. Weight Averaging

Every run continues from the same network with a small learning rate, so its
checkpoints lie close together, and their weights can be averaged into one
network of the same size ("stochastic weight averaging", Izmailov et al.,
2018). Two averages are built, each played with the always-pass rule:

- **A1:** the mean weights of every saved v3a checkpoint from iteration 50 to
  its last (50, 60, …, 570, and 572).
- **A2:** the same for v3a and v2e together (both at 5×10⁻⁵ with the
  always-pass rule; v2e also played 30% of its hands against Hard or
  Expert).

**Choice.** A1, A2 and the Phase 3 version each play 2,000 new deals
(620001–622000) against Hard. The best is kept; a tie within 0.01 levels per
hand goes to the Phase 3 version.

## 2. Step Size

Two new runs, v4a (learning rate 1×10⁻⁵) and v4b (1×10⁻⁴), repeat v3a and
v3b exactly otherwise: three hours from `models/selfplay.json`, self-play
only, always passing to a winning partner in training, two actor processes,
seed 0. They are scored exactly as v3a and v3b were (every 50th checkpoint and
the last, deals 600201–600400, against Hard, always-pass rule), and each
run's score is averaged over iterations 50 to 400 as in Phase 3. The four
self-play-only runs are reported side by side, with paired differences
between neighbouring learning rates. These runs only describe the effect of
step size; they are not candidates for the kept version.

## 3. Confirmation

On new deals 50001–55000 (level 2, duplicate, 10,000 hands each), with the
same metric and intervals as before:

- the kept version against Hard, Medium and Expert;
- the Phase 3 version (if it is not the kept version) and the Phase 2 version
  (`models/selfplay-phase2.json`, near-finish rule) against the same three,
  so every difference is paired deal by deal;
- the kept version against the Phase 2 version, head to head.

The main comparison is the kept version's paired gain over the Phase 2
version against Hard. Search (t1) plays the kept version on the first 500 of
these deals (50001–50500).

## 4. Calibration

In the kept version's 5,000 deals against Hard, each of its real choices is
logged with the network's predicted result for the move it chose (in levels
per hand), the cards left in its hand and how the hand ended for its team.
Reported: the mean prediction against the mean result in ten bins of
prediction, the correlation between the two, and how both change as the hand
goes on. Logging does not change any move.

## Two Descriptive Checks

These use data already collected and test nothing:

- how much playing every deal twice with the seats swapped narrows the
  intervals, from the per-hand results of the final evaluation;
- whether a gradient-boosted tree model sees more in the deal than the
  logistic regression of analysis A4, with the same features and the same
  5-fold cross-validation.

## Deals (Seeds)

| Use | Deals |
| --- | --- |
| Step-size runs, scored as in Phase 3 | 600201–600400 |
| Choice among the averages and the Phase 3 version | 620001–622000 |
| **Phase 4 confirmation, level 2** | **50001–55000** |

None of these deals has been used for anything else except 600201–600400,
which Phases 2 and 3 used for the same purpose.

## Results

In [REPORT.md](REPORT.md) Section 6.8, with every table in
[`results/phase4/tables.md`](results/phase4/tables.md). Every run is
reproduced by [`ml/run_phase4.sh`](ml/run_phase4.sh) and
[`ml/run_phase4_confirm.sh`](ml/run_phase4_confirm.sh).
