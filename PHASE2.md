# Phase 2: Improving the Agents After the Pre-Registered Evaluation

Written before any Phase 2 confirmation game was played. Phase 1
([PREREGISTRATION.md](PREREGISTRATION.md)) is finished and its results stay as
reported. Phase 2 is exploratory: it tries to fix what Phase 1 found, chooses
among the attempts on deals that Phase 1 never used, and then measures the
chosen versions once on fresh deals.

## What Phase 1 Found

- Search beats Expert (+0.37 levels per hand).
- Self-play beats Medium but loses to Hard (−1.01). It plays over a partner
  who is already winning the trick in 72% of such positions; none of the
  built-in AIs ever does.

## Ideas Tried

1. **Let the partner keep control, with a learned exception.** When the
   partner is winning the trick, the network passes unless it expects taking
   over to gain more than a threshold (in levels per hand). The threshold is
   tuned, and "always pass" is one of the options.
2. **Take over only near the finish.** When the partner is winning the trick,
   consider only plays that leave the hand able to finish in k more plays or
   fewer, and let the network choose between those and passing. k is tuned.
3. **Train the way it plays.** Continue training the Phase 1 network with
   such a rule in the self-play games, so its value estimates come from games
   where partners cooperate, with 30% of the hands against Hard or Expert. One
   run always lets the partner keep the trick; one uses the near-finish rule
   with the tuned k. Three hours each, two actor processes each, side by side.
   (A first run with self-play only and always passing was stopped after ten
   iterations to make room for the near-finish run.)
4. **Search deeper where it is affordable.** Search from 18 cards instead of
   12, between the two Phase 1 settings.
5. **Measure when taking over pays, without the network.** Expert plays all
   four seats of 200 new deals. At every position where the partner is
   winning the trick and the player could beat it, passing and one take-over
   play fixed in advance (the one that leaves the fewest plays to finish) are
   each played out in the same 32 sampled deals of the unseen cards, with
   Expert finishing every seat ([`agents/takeover.mjs`](agents/takeover.mjs)).
   The average gain is reported by how many plays the hand still needs after
   taking over, with intervals that resample whole deals. This checks the
   near-finish rule with a method that does not depend on the network.
6. **Never take over with a bomb.** Added after the first 100 deals of idea 5
   showed that taking over with a bomb usually costs the team. The near-finish
   rule, but a bomb may be used over the partner only if it empties the hand. k is tuned on the same
   deals as idea 2, and the variant joins the selection only if it beats the
   tuned near-finish rule there.
7. **Do not go out over a winning partner with a bomb.** Idea 5 found one
   place where the game's Expert may go wrong: it always goes out when one
   play empties its hand, and in the 27 positions where that play was a bomb
   over a winning partner, passing did better by 0.18 levels (19 deals, too
   few to trust). Expert with only this change plays Expert on 2,000 new
   duplicate deals (610001–612000, level 2); the two agents differ only at
   those positions, so the deal-paired interval measures the change alone.
8. **Search that never takes over from its partner.** The search agent's
   candidate list includes plays over a winning partner, and idea 5 found
   such plays rarely pay. Setting t5 is t1 with those candidates removed
   (`keepPartner=1`), tried on the search tuning deals.
9. **Retrain more gently (added after idea 3's checkpoints were scored).**
   Against Hard, both idea 3 runs fell from −0.85 and −0.92 at the start to
   −1.25 and −1.20 at iteration 50 and stayed between −0.97 and −1.39, though
   the Phase 1 network had improved for 850 iterations at the same learning
   rate.
   One more run repeats the near-finish run (k = 3, 30% of hands against Hard
   or Expert, the same seed) with the learning rate cut from 3×10⁻⁴ to
   5×10⁻⁵, for two hours, to test whether the step size caused the fall. Its
   checkpoints join the choice below with the near-finish rule.

10. **Separate the rule from the learning rate (added after the
    confirmation, explanatory only).** Idea 9 changed only the learning rate,
    so its gain may come from gentler training rather than from the rule.
    The always-pass run is repeated at 5×10⁻⁵ for two hours, otherwise as in
    idea 3, and its checkpoints are scored on the choice deals against Hard
    with the always-pass rule, as the other runs were. Its scores are
    compared with idea 9's curve. It does not join the choice and is not
    confirmed, because the confirmation deals have been used.

## Deals (Seeds)

| Use | Deals |
| --- | --- |
| Take-over threshold tuning | 600001–600200 |
| Choosing among Phase 2 checkpoints and variants | 600201–600400 |
| Search tuning (as in Phase 1, extended for t1 and t4) | 300001–300400 |
| When taking over pays (idea 5) | 700001–700200 |
| Expert without going out with a bomb over a partner (idea 7) | 610001–612000 |
| **Phase 2 confirmation, level 2** | **30001–30500** |

## How the Final Versions Are Chosen

- **Self-play:** the Phase 1 network with the tuned rule, and the
  checkpoints of each Phase 2 run at every 50th iteration and the last (the
  runs save every 10 iterations, so `--every 25` picks multiples of 50), each
  with the rule it was trained with, play 200 duplicate deals (600201–600400)
  against Hard. The version with the best net levels per hand against Hard is
  kept. Ties go to the later checkpoint.
- **Search:** the Phase 1 rule. A Phase 2 setting (t4 or t5) replaces the
  Phase 1 setting only if its paired advantage over t1 on the tuning deals has
  a 95% interval entirely above 0; if both do, the one with the larger
  advantage is kept.
- **Search, second look (added after t4 and t5 ran).** On the 100 tuning
  deals, t5 matched t1 (−0.01) and t4 led by +0.14 (−0.11 to +0.38), too
  close to call. t1 and t4 therefore play 300 more tuning deals
  (300101–300400), and t4 replaces t1 only if its paired advantage over all
  400 tuning deals has a 95% interval entirely above 0. The relative cost of
  every setting is measured separately, one worker on an otherwise idle
  machine, because t4 and t5 ran while training shared the machine.

## Confirmation

On deals 30001–30500 (level 2, duplicate, 1,000 hands each), with the same
metric and intervals as Phase 1:

- the chosen Phase 2 self-play version against Hard, Medium and Expert;
- the Phase 1 self-play network against Hard on the same deals, so the gain is
  measured pair by pair;
- the chosen search setting against Expert.

These are reported as exploratory: Phase 2 was designed after seeing the
Phase 1 results.

## Results

In [REPORT.md](REPORT.md) Section 6.6, with the confirmation in
[`results/phase2/confirm_table.md`](results/phase2/confirm_table.md). Every
run is reproduced by [`ml/run_phase2.sh`](ml/run_phase2.sh) and
[`ml/run_phase2_confirm.sh`](ml/run_phase2_confirm.sh).
