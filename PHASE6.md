# Phase 6: Smaller Steps, on Fresh Deals and Other Seeds

Written after the Phase 4 results and before any Phase 6 training or game,
and before any Phase 5 result. Phases 1 to 4
([PREREGISTRATION.md](PREREGISTRATION.md), [PHASE2.md](PHASE2.md),
[PHASE3.md](PHASE3.md), [PHASE4.md](PHASE4.md)) are finished and their
results stay as reported; Phase 5 ([PHASE5.md](PHASE5.md)) runs as planned
before this phase starts. Phase 6 is exploratory.

## What Phase 4 Found

- Every smaller learning rate tried did better. Each deal's score averaged
  over iterations 50 to 400 on the 200 choice deals (600201–600400) against
  Hard: +0.37 at 1×10⁻⁵ (v4a), −0.18 at 5×10⁻⁵ (v3a), −0.54 at 1×10⁻⁴ and
  −1.08 at 3×10⁻⁴. The run at 1×10⁻⁵ beat Hard on these deals at every scored
  checkpoint from iteration 50 to its last, 666.
- That run was not a candidate for the kept version, so no version of it has
  played fresh deals. Every run so far used training seed 0, and every run
  was scored on the same 200 deals.
- The kept Phase 4 version, the average of v3a's weights from iteration 50
  on, still loses narrowly to Hard on 5,000 fresh deals (−0.05, −0.09 to
  −0.02).

## Questions

1. **Fresh deals.** Is the average of v4a's weights stronger than the Phase
   4 version on deals neither has been chosen or scored on?
2. **Seeds.** Does 1×10⁻⁵ beat 5×10⁻⁵ for other training seeds?
3. **Smaller still.** Has the trend levelled off, or does 5×10⁻⁶ do better
   again?

## 1. The Average of v4a on Fresh Deals

**A3** is the mean of the weights of every saved v4a checkpoint from
iteration 50 to its last (50, 60, …, 660, and 666), built exactly as the
Phase 4 version (A1) was built from v3a, and played with the always-pass
rule it was trained with. It is saved as `models/selfplay-phase6.json`
whatever the result. No other candidate is built, so nothing is chosen on
these deals.

On new deals 55001–60000 (level 2, duplicate, 10,000 hands each), with the
same metric and intervals as before:

- A3 and the Phase 4 version each against Hard, Medium and Expert, so every
  difference is paired deal by deal;
- A3 against the Phase 4 version, head to head;
- search (t1) against A3 on the first 500 of these deals (55001–55500).

**Main comparison.** A3's paired gain over the Phase 4 version against Hard,
with a 95% Student-t interval over the 5,000 deals. A3 is called stronger if
the interval lies above 0. Also reported: whether A3 beats Hard (its interval
against Hard lies above 0).

## 2. and 3. More Runs at Small Learning Rates

Four new runs repeat v4a in every setting except the learning rate and the
seed. Each trains for three hours from `models/selfplay.json`, self-play only,
always passing to a winning partner in training, with two actor processes:

| Run | Learning rate | Seed | Compared with |
| --- | --- | --- | --- |
| v6a | 1×10⁻⁵ | 1 | v5a (5×10⁻⁵, seed 1) |
| v6b | 1×10⁻⁵ | 2 | v5c (5×10⁻⁵, seed 2) |
| v6c | 5×10⁻⁶ | 0 | v4a (1×10⁻⁵, seed 0) |
| v6d | 5×10⁻⁶ | 1 | v6a (1×10⁻⁵, seed 1) |

The games on fresh deals in Part 1 run first. Then v6a and v6b train side by
side with nothing else running, then v6c and v6d.
They are scored exactly as every earlier step-size run: every 50th
checkpoint and the last, deals 600201–600400, against Hard, always-pass rule,
each run's score on a deal being its mean over iterations 50 to 400.

**Seeds.** For each seed, the run at 1×10⁻⁵ minus the run at 5×10⁻⁵, paired
by deal, with a 95% Student-t interval over the 200 deals: seed 0 (v4a minus
v3a, already measured in Phase 4), seed 1 (v6a minus v5a) and seed 2 (v6b
minus v5c). The Phase 4 finding replicates for a seed if its interval lies
above 0. Also reported, with the same method: the effect averaged over the
three seeds (the mean of the three runs at each learning rate, paired by
deal), and its standard deviation across seeds.

**Smaller still.** For seeds 0 and 1, the run at 5×10⁻⁶ minus the run at
1×10⁻⁵, paired by deal, and the two seeds' average. This is descriptive: an
interval above 0 says the best rate is smaller still, one below 0 that the
trend has turned, and one that covers 0 that it has levelled off within what
200 deals can show.

## Deals (Seeds)

| Use | Deals |
| --- | --- |
| **A3 and the Phase 4 version, level 2** | **55001–60000** |
| Search against A3 | 55001–55500 |
| New runs, scored as in Phases 3 to 5 | 600201–600400 |
| Training, seeds 0, 1 and 2 | from 10,000,000, 110,000,000 and 210,000,000 |

55001–60000 have not been used before. 600201–600400 were used for the same
purpose in Phases 2 to 5. Seeds 1 and 2 train on the same deals as v5a to v5d
in Phase 5, and seed 0 on the same deals as every earlier run, so each
comparison above shares its training deals as well as its scoring deals. The
new code was checked with tiny settings before the runs; those check runs
were discarded and decided nothing.

## Results

In [REPORT.md](REPORT.md) Section 6.10, with every table in
[`results/phase6/tables.md`](results/phase6/tables.md). Every run is
reproduced by [`ml/run_phase6.sh`](ml/run_phase6.sh).
