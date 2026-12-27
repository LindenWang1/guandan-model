# Corrections

Made after a review on December 25, 2026, by separate reviewers of the
statistics, rules, training, search, benchmark, tests, write-up and related
work. They recomputed about 750 numbers from the raw results and found no
wrong digit. What was wrong is what some sentences said the numbers mean.

The results presented on December 8, 2026 stay as they were
([FROZEN.md](FROZEN.md)): where one of them is corrected, it is corrected here
and a dated note points to this page. Later documents were corrected in
place.

## Conclusions that changed

**1. "Smaller learning rates still do not help" (Phase 6) is not supported.**
The planned comparison averaged training iterations 50 to 400 and found no
difference between 5×10⁻⁶ and 1×10⁻⁵ (+0.02 levels per hand, −0.06 to +0.10).
The slower rate starts behind and gains later:

| Iterations | 5×10⁻⁶ minus 1×10⁻⁵, levels per hand, two seeds |
| --- | --- |
| 50 to 200 | −0.05 (−0.14 to +0.05) |
| 50 to 400, as planned | +0.02 (−0.06 to +0.10) |
| 250 to 400 | +0.09 (−0.02 to +0.20) |
| 450 to 650 | +0.15 (+0.05 to +0.25) |

The other windows were cut after seeing the data, so they are a hint and not a
finding. Whether a smaller rate helps with enough training is open.

**2. "The smaller learning rate explains the whole gain" (Phase 3) says too
much.** The 0.93 levels per hand compare 5×10⁻⁵ with 3×10⁻⁴, and the runs at
3×10⁻⁴ got worse than the network they started from (−0.23). Against that
start, 5×10⁻⁵ gained 0.70 (+0.53 to +0.88). And about 0.20 of the lead over
the Phase 1 network comes from the rule of passing to a partner who is winning,
which needs no training. The smaller rate is what made further training work;
it is not the whole gain.

**3. "The deal decides a lot but not most" does not follow.** That a model of
nine features picks the winner 65% of the time is a lower bound on what the
deal decides, not a measure of it, and one of the features (who leads first)
is not a card. The duplicate deals point higher: when Search and Expert swap
seats, the same cards win both times on 81% of 500 deals, on 81% of 500 more
and on 83% of 500 at random levels. That is not the answer either, because the
two play alike until 12 cards are left, so part of the 81% is the same play.
How much of a hand the deal decides depends on who plays, and is not settled
here.

**4. "More of the same training is unlikely to help" (step 4) was wrong,** and
the 10-times-longer run in the same project showed it. The step 4 runs had
not levelled off; 200 matches per checkpoint were too few to see the climb
([ml/MATCHES.md](ml/MATCHES.md)).

**5. The networks' losses to DanZero are not only a matter of training time.**
Every PPO network can only play one of the two moves that a weak earlier
network ranks highest, which no document said was a limit. DanZero itself,
held to those two moves and their other limits, wins 12.5% against DanZero
(46.0% with the other limits alone)
([ml/MATCHES.md](ml/MATCHES.md), "The two-move limit").

**6. "Predictions are calibrated" (Phase 4) holds on average, not early in a
hand.** The slope of 0.95 is over all 209,317 choices. With 21 to 27 cards in
hand it is 0.79 (the network expects too much of its good positions and too
little of its bad ones), and it rises to 0.99 with 1 to 6. REPORT.md says so
in its Phase 4 section; the summaries gave only the 0.95.

## A weakened opponent

**Expert played every whole match with a handicap.** The web game's online bots
plan which tribute card to hand back. The evaluation gave Expert, and the
endgame search built on it, the practice mode's rule instead: always the
weakest card. (In the game's repository at the pinned commit `630b460`,
`server/rooms.js` line 235 has bots call `chooseTributeReturn` and gives the
weakest card only for people who are away.) Found while checking the review's points, not by the reviewers.
Planning the return alone wins 59.6% of 1,000 fresh matches against the old
Expert (56.5 to 62.6), and the networks' results against Expert fall:

| Agent | vs Expert as scored | vs Expert with the planned return |
| --- | --- | --- |
| `ppo2.json` | 26.3% (23.0 to 30.0) | 15.0% (12.4 to 18.1) |
| `ppo-10x.json` | 49.3% (45.3 to 53.3) | 38.3% (34.5 to 42.3) |

Single hands have no tribute, so nothing presented on December 8 is affected.
Comparisons between networks stand, since they met the same Expert. The
whole-match results of Expert on OpenGuanDan are too low: on 250 of the step 6
deals, planned before they were played, the return adds 6.9 points on the hard
bots (+4.6 to +9.3; 71.5% against 64.6%). That puts Expert level
with or above the best network trained here (+2.7 points over the 10-times run,
not clear once every comparison is counted). The endgame search played with the same handicap; its
stronger version plans the return too
([benchmark/README.md](benchmark/README.md), "Endgame search 2").

## A bug

**Search sampled hands that the tribute rules out.** After a tribute everyone
knows the payer's highest card, and the samplers did not use it: about 25% of
the learned sampler's deals and 46% of the uniform sampler's broke that fact
at the positions where it applies. The recorded results are what the agent as
it was scored, and stay. With the fact added, neither search changed by more
than chance allows on 300 matches (72.3% against 75.7% for learned guesses,
63.3% against 64.3% for uniform ones; [ml/SEARCH.md](ml/SEARCH.md)).

## Statistics

- **Training luck.** Intervals here cover the luck of the deals. Claims about a
  way of training also depend on the luck of the run, which
  [results/benchmark/claims.md](results/benchmark/claims.md) now adds: the
  gain from 10 times the training, +7.8 points (+6.5 to +9.2 over deals), is
  +0.6 to +15.1 with each run counted as one draw. That assumes both recipes
  vary equally from run to run; if the longer one varies about 10% more, the interval
  reaches 0.
- **Many comparisons on the same 500 deals.** Tested together (Holm), the main
  differences between agents stay clear. Among those that do not
  ([claims.md](results/benchmark/claims.md) marks every one): search on DanZero's
  network against `ai2` (+5.0), the 10-times run ahead of the network search
  against DanZero (+2.6), search over the network alone against DanZero
  (+1.8), budget 1,200 over 600 against `ai3` (+2.7), and the opponent pool's
  loss to its control (−1.9). They are called suggestive now.
- **`ai1` and `ai4` counted twice.** They are nearly the same program, and
  their pooled intervals in the scorecard were too narrow. They now resample
  deals across bots.
- **"Matches" and "level with"** were used where a difference was not shown.
  They now say so, with the interval.

## Records

- **Plans.** The plans for steps 6 and 8 of the analysis round were first
  committed on December 25, after scoring. For step 8 the scoring script with
  its decision rule was committed before the run (`f335519`, December 23). For
  step 6 nothing committed shows the plan came first; its own file says it was
  written 11 minutes after the run started. Phases 1 to 6 were all committed
  before their results.
- **The tag** `v1.0-df-final` was missing from GitHub until December 26, 2026.
  The commit it names is `1c27b90`.
- **`ai5` is broken as published:** an error in its code makes it play the first
  listed move on every lead with a choice (434 of 434 seen). With that line
  repaired it won 49 of 157 hands against Hard instead of 1 of 91, and still
  lost all 16 matches. It is run as published, as DanZero's authors ran it, and
  it is one reason to read the three hard bots rather than all nine.
- **The DanZero port** is a translation of Apache-2.0 code and is now credited
  as one ([THIRD_PARTY.md](THIRD_PARTY.md)).
- **The selection matches behind `ppo2.json`** (27.5%, 25.5%, 27.7% against
  24.5%) were not kept, so those four numbers cannot be rechecked. The hand
  guesser's scores and the core-hours table need the training runs, which are
  not committed either.
