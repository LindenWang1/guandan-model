# Phase 5: A Second Seed, Network-Guided Search and Play Style

Written before any Phase 5 training or game. Phases 1 to 4
([PREREGISTRATION.md](PREREGISTRATION.md), [PHASE2.md](PHASE2.md),
[PHASE3.md](PHASE3.md), [PHASE4.md](PHASE4.md)) are finished or running as
planned, and their results stay as reported. Phase 5 is exploratory.

## Why

- **One seed.** Phase 3's main finding, that continuing to train the Phase 1
  network at learning rate 5×10⁻⁵ instead of 3×10⁻⁴ is worth 0.93 levels per
  hand against Hard, rests on one training run at each learning rate. Its
  interval covers the noise of the 200 scoring deals, not the luck of training.
- **Two agents studied apart.** The search agent and the learned network have
  only played each other. Search beat the Phase 3 version by 1.78 levels per
  hand, but the network may still know something search can use.
- **What the network learned.** Section 6.5 of the report measured how the
  Phase 1 network plays. The later versions have not been measured the same
  way, and none of these figures has an interval.

## Questions

1. **Seed.** Does the learning-rate effect hold for a second training seed?
2. **Network-guided search.** Does search get stronger when the network
   proposes candidate moves, or when the network finishes the simulated
   hands?
3. **Play style.** How does continued training change the way the network
   plays, measured on the same positions?

## 1. A Second Seed

Two new runs, v5a (learning rate 5×10⁻⁵) and v5b (3×10⁻⁴), repeat v3a and
v3b exactly except for the seed (1 instead of 0): three hours from
`models/selfplay.json`, self-play only, always passing to a winning partner
in training, two actor processes. The seed sets the training deals, the
exploration moves and the order in which the learner samples its buffer.
Until now the training deals did not depend on the seed; from Phase 5 on,
seed s plays training deals from 10,000,000 + s × 100,000,000, so seed 0
reproduces every earlier run exactly. The two runs train side by side with
nothing else running. A run's speed depends on the machine's load, so runs
are compared at the same iterations, not the same time.

They are scored exactly as v3a and v3b were: every 50th checkpoint and the
last, deals 600201–600400, against Hard, always-pass rule. Each run's score
on a deal is its mean over iterations 50 to 400.

**Test.** v5a minus v5b, paired by deal, with a 95% Student-t interval over
the 200 deals. The Phase 3 finding replicates if the interval lies above 0.
Also reported, with the same method:

- the learning-rate effect averaged over both seeds (v3a and v5a against v3b
  and v5b);
- how much each learning rate's result moves between seeds (v5a minus v3a,
  v5b minus v3b).

## 2. Network-Guided Search

The search agent t1,

```
search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12
```

examines Expert's pick, the four moves that leave the best-planned hand and
passing, and finishes every simulated hand with Expert in all four seats.
Two variants each change one thing, using the Phase 4 network
(`models/selfplay-phase4.json`):

- **S1, network candidates:** the network's two highest-scoring moves join the
  candidate list (`netCandidates=2`). Rollouts and the gate that decides when
  to leave Expert's pick are unchanged.
- **S2, network rollouts:** the network, with the always-pass rule, finishes
  every simulated hand in all four seats instead of Expert (`netRollout=1`).
  The candidate list is unchanged.

t1, S1 and S2 each play Expert on new deals 60001–61000 (level 2, duplicate,
2,000 hands each). Search samples its deals from a stream seeded by the deal,
so the three agents start from the same sampled deals.

**Comparisons.** S1 minus t1 and S2 minus t1, paired by deal, with 95%
Student-t intervals. Two variants are tested, so a single interval that just
excludes 0 is weak evidence. Also reported: each agent's time per hand, and
how often S1 leaves Expert's pick for one of the network's proposals.

Expectation, stated in advance: the Phase 3 version lost to Expert by 1.53
levels per hand, so the network's rollouts are likely worse than Expert's,
and S2 is likely weaker than t1. S1 can only help if the network proposes
moves that Expert's rollouts then confirm.

## 3. Play Style

As in Section 6.5 of the report, Expert plays all four seats of deals
200001–200300 (the 100 deals used there and 200 more), and at each position
with a real choice every agent is asked what it would play. The agents:
Expert, Hard, search t1, the Phase 1 network as trained, the Phase 1 network
with the always-pass rule, the Phase 2 version (near-finish rule), and the
Phase 3 and Phase 4 versions (always-pass rule).

Measured for each agent: the share of choices identical to Expert's; when the
partner is winning the trick, the share of plays over it; when following, the
share of passes and the share of bombs; when leading, the share of bombs.
Each figure gets a 95% interval from a bootstrap over deals (2,000
resamples). The main contrast is the Phase 4 version against the Phase 1
network with the same always-pass rule, paired on the same positions: the
difference continued training made, with the rule held fixed. This part is
descriptive and tests nothing.

## Deals (Seeds)

| Use | Deals |
| --- | --- |
| Second-seed runs, scored as in Phases 3 and 4 | 600201–600400 |
| Network-guided search against Expert | 60001–61000 |
| Play style, Expert's positions | 200001–200300 |
| Training, seed 1 | from 110,000,000 |

60001–61000 and 110,000,000 onward have not been used before. 600201–600400
were used for the same purpose in Phases 2 to 4. 200001–200200 were the
learning-curve deals of Phase 1, and 200001–200100 gave the positions of
Section 6.5; here they only supply positions, and no agent is chosen on them.
The new code was checked on deals 60001–60004 and the positions of
200001–200004 before the runs; those check games were discarded and decided
nothing.
