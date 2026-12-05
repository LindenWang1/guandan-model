# Phase 3: What Made Retraining Work?

Written before any Phase 3 training or game. Phases 1 and 2
([PREREGISTRATION.md](PREREGISTRATION.md), [PHASE2.md](PHASE2.md)) are
finished and their results stay as reported. Phase 3 is exploratory.

## What Phase 2 Found

- Continuing to train the Phase 1 network at learning rate 5×10⁻⁵ with a rule
  that stops it playing over a winning partner gained 0.60 levels per hand
  against Hard on fresh deals (30001–30500). At 3×10⁻⁴, the same retraining
  made it worse.
- A control (idea 10) showed that the take-over rule used in training did not
  matter: always passing did as well as the near-finish exception.
- The gentle runs also changed a second thing from Phase 1 training: 30% of
  their hands were against Hard or Expert instead of all self-play. Which of
  the two changes did the work is unknown.

## Question

Does the gain come from the smaller learning rate, from training against
Hard and Expert, or from both together?

## Design: Two by Two

Every run continues from the Phase 1 network (`models/selfplay.json`), lets
the partner keep a winning trick in its self-play games (`--takeover inf`),
uses two actor processes, seed 0 and the Phase 2 settings otherwise (400
learner steps per iteration, exploration 5% falling to 2% over 100
iterations).

| Learning rate | 30% of hands against Hard or Expert | Self-play only |
| --- | --- | --- |
| 3×10⁻⁴ | Phase 2 run v2b (exists) | **v3b (new)** |
| 5×10⁻⁵ | Phase 2 run v2e (exists) | **v3a (new)** |

v3a and v3b train side by side for three hours, as v2b did. Every 50th
checkpoint and the last are scored on the Phase 2 choice deals (600201–600400)
against Hard with the always-pass rule (`neural-pass`), as v2b and v2e were.

**Measure.** For each run, each deal's score is averaged over the checkpoints
at iterations 50, 100, …, 400, the iterations all four runs reach (if a new run
stops short of 400, the iterations all four reach are used instead). That
gives one number per deal per run, and the runs are compared deal by deal on
the same 200 deals:

- learning-rate effect: (v2e + v3a)/2 − (v2b + v3b)/2;
- opponent effect: (v2b + v2e)/2 − (v3b + v3a)/2;
- interaction: (v2e − v2b) − (v3a − v3b).

Each comes with a Student-t 95% interval over the 200 deals. Averaging over
checkpoints measures each run's typical level after the first 50 iterations,
not its luckiest checkpoint.

## Choosing the Final Self-Play Version

Phase 2 chose its version as the best of 32 checkpoints on 200 deals, which
overstated it (−0.08 there, −0.19 on fresh deals). Phase 3 chooses in two
stages to reduce that:

1. **Candidates:** every scored checkpoint (iteration 50 or later) of the
   Phase 2 and Phase 3 runs v2b, v2c, v2d, v2e, v3a and v3b, each with the rule
   it was trained with, scored against Hard on deals 600201–600400.
2. **Shortlist:** the five with the best net levels per hand there play 600
   more deals against Hard (600401–601000).
3. **Choice:** the shortlisted version with the best result over all 800 deals
   is kept. Ties go to the later checkpoint, then to the Phase 2 version.

## Confirmation

On new deals 40001–40500 (level 2, duplicate, 1,000 hands each), with the
same metric and intervals as before:

- the chosen Phase 3 version against Hard, Medium and Expert;
- the Phase 2 version (`models/selfplay-phase2.json`, near-finish rule)
  against Hard, Medium and Expert on the same deals, so each difference is
  paired deal by deal (if the Phase 3 choice is the Phase 2 version, it is
  measured once);
- the Phase 1 network against Hard on the same deals;
- search (t1) against the chosen Phase 3 version, head to head.

## Deals (Seeds)

| Use | Deals |
| --- | --- |
| Two-by-two comparison and the first stage of the choice | 600201–600400 |
| Second stage of the choice | 600401–601000 |
| **Phase 3 confirmation, level 2** | **40001–40500** |

None of these deals has been used for anything else except 600201–600400,
which Phase 2 used for its choice.

## Results

In [REPORT.md](REPORT.md) Section 6.7, with every table in
[`results/phase3/tables.md`](results/phase3/tables.md). Every run is
reproduced by [`ml/run_phase3.sh`](ml/run_phase3.sh) and
[`ml/run_phase3_confirm.sh`](ml/run_phase3_confirm.sh).
