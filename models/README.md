# Trained Models

Every model is saved as JSON, so that the game's own JavaScript engine can run
it with no Python. This page starts with the five single-hand networks of
Phases 1 to 6, then the whole-match networks (`match/`, `replicate/`), the
hand-guessing model of step 5, and last the agents that beat DanZero (`deep/`),
which are the strongest here by far.

The five files directly in this folder are self-play networks for single
hands (`agents/neural.mjs`). They share one design and differ only in how they
were trained and chosen. The full account is in [REPORT.md](../REPORT.md),
Section 6.

## The Network

| | |
| --- | --- |
| Task | Score every legal move, passing included, and play the highest score |
| Output | Q(state, move): the hand's expected final result for the acting team, in levels divided by 3 |
| Inputs | 376 numbers for the position and 141 for the move (517 in all) |
| Layers | 517 → 256 → 128 → 64 → 1, ReLU between layers, 174k weights |
| Method | Deep Monte Carlo (as in DouZero and DanZero): every decision is labelled with how its hand ended, mean squared error, Adam |
| Size | About 0.9 MB each |
| Check | The JavaScript and PyTorch versions agree to within 3×10⁻⁸ (`ml/check_parity.py`) |

## The Five Versions

| File | Phase | How it was made | Play it as |
| --- | --- | --- | --- |
| `selfplay.json` | 1 | 5 hours of self-play from scratch, learning rate 3×10⁻⁴; iteration 850 (765,000 hands), chosen on the learning-curve deals | `neural:models/selfplay.json` |
| `selfplay-phase2.json` | 2 | Continued from Phase 1 at 5×10⁻⁵, 30% of hands against Hard and Expert, near-finish rule (run v2d); iteration 100 (60,000 more hands), the best of 32 checkpoints on 200 choice deals | `neural-finish:3:models/selfplay-phase2.json` |
| `selfplay-phase3.json` | 3 | Continued from Phase 1 at 5×10⁻⁵, self-play only, always passing to a winning partner (run v3a); iteration 300 (180,000 more hands), chosen in two stages over 800 deals | `neural-pass:models/selfplay-phase3.json` |
| `selfplay-phase4.json` | 4 | The mean of the weights of every v3a checkpoint from iteration 50 to its last, 572 (stochastic weight averaging) | `neural-pass:models/selfplay-phase4.json` |
| `selfplay-phase6.json` | 6 | The mean of the weights of every checkpoint from iteration 50 to its last, 666, of run v4a: continued from Phase 1 at 1×10⁻⁵, self-play only, always passing to a winning partner | `neural-pass:models/selfplay-phase6.json` |

The rule in the last column is the one each version was trained with and is
part of the agent: `neural` may play over a partner who is winning the trick,
`neural-finish:3` does so only with a play that leaves it three plays or fewer
from the finish, and `neural-pass` always lets the partner keep the trick, as
the game's built-in AIs do. The training seed was 0 for every version.

## How Strong Each One Is

Net levels per hand at level 2 on duplicate deals the version was never chosen
on, with 95% intervals. Phases 2 to 4 played the same 5,000 deals (50001–55000,
10,000 hands per matchup) in Phase 4; Phase 6 played 5,000 newer deals
(55001–60000), on which the Phase 4 version scored within 0.03 of its results
above; the Phase 1 network played the 500 deals of the pre-registered final
test (10001–10500, 1,000 hands per matchup).

| Version | vs Medium | vs Hard | vs Expert |
| --- | --- | --- | --- |
| Phase 1 | +0.29 (+0.16 to +0.43) | −1.01 (−1.13 to −0.90) | −2.20 (−2.28 to −2.11) |
| Phase 2 | +0.99 (+0.95 to +1.03) | −0.21 (−0.25 to −0.17) | −1.71 (−1.74 to −1.68) |
| Phase 3 | +1.08 (+1.04 to +1.12) | −0.11 (−0.14 to −0.07) | −1.60 (−1.63 to −1.56) |
| Phase 4 | +1.12 (+1.08 to +1.16) | −0.05 (−0.09 to −0.02) | −1.54 (−1.57 to −1.50) |
| Phase 6 | +1.57 (+1.53 to +1.60) | +0.43 (+0.39 to +0.47) | −0.99 (−1.03 to −0.95) |

The Phase 6 version is the strongest, and the only one that beats Hard: on
the same deals it scores 0.51 levels per hand more than the Phase 4 version
against Hard (+0.46 to +0.57) and beats it head to head by +0.59 (+0.55 to
+0.63). The endgame search agent still beats it by +1.26 (+1.15 to +1.37).
Among the earlier versions, the Phase 4 version beats the Phase 2 version head
to head by +0.17 (+0.13 to +0.20), and its predicted results are calibrated
(slope 0.95 over 209,317 choices). Sources:
[`results/final_table.md`](../results/final_table.md),
[`results/phase4/tables.md`](../results/phase4/tables.md) and
[`results/phase6/tables.md`](../results/phase6/tables.md).

## Whole-Match Versions (Step 4)

The files in `match/` play whole competition matches, from level 2 past A
with tribute and return, and are described in
[`ml/MATCHES.md`](../ml/MATCHES.md). They use features version 2 (878
numbers for the position, 143 for the move) and are played with
`agents/neural2.mjs`. Each is saved with the published agent's rule of
passing to a partner who is winning the trick (`"partner_pass": true`).

| File | How it was made | Layers |
| --- | --- | --- |
| `match/start.json` | The Phase 6 network's card play unchanged (`ml/dmc2.py`, `from_version1`); its return choices untrained (it always pays tribute by the fixed rule) | 1021 → 256 → 128 → 64 → 1 |
| `match/dmc.json` | DMC on whole matches from `start.json` at 1×10⁻⁵, self-play, seed 4; the mean of checkpoints 50 to 660 | as above |
| `match/ppo1.json` | 1-hour PPO pilot, seed 6, iteration 780; proposal: the mean of the same DMC run's checkpoints 50 to 300 | policy and proposal as above |
| `match/ppo2.json` | 3-hour PPO run from `dmc.json`, seed 7, iteration 2000, chosen over 600 selection matches; its fixed proposal is `dmc.json`, which offers its best 2 moves at each choice | policy and proposal as above |

Win rates in whole matches on 300 deal sequences none of them was chosen
on, each played from both sides (600 matches), with 95 % intervals:

| Version | vs Hard | vs Expert |
| --- | --- | --- |
| Phase 6 (`neural-pass`) | 77.8 % (74.3 to 81.0) | 9.5 % (7.4 to 12.1) |
| `match/start.json` | 81.7 % (78.4 to 84.6) | 14.7 % (12.1 to 17.7) |
| `match/dmc.json` | 85.0 % (81.9 to 87.6) | 14.5 % (11.9 to 17.5) |
| `match/ppo1.json` | 92.2 % (89.7 to 94.1) | 22.8 % (19.7 to 26.4) |
| `match/ppo2.json` | 92.3 % (89.9 to 94.2) | 26.3 % (23.0 to 30.0) |

Expert here and below hands back its weakest tribute card, which weakens it:
against Expert as the game's online bots play it, `match/ppo2.json` wins
15.0 % and `match/ppo-10x.json` 38.3 % ([`ml/MATCHES.md`](../ml/MATCHES.md)).

Later networks, all from the same recipe unless noted:

| File | How it was made | vs Expert | Hard bots |
| --- | --- | --- | --- |
| `replicate/ppo12.json` | The recipe again, DMC seed 11 (`replicate/dmc11.json`) and PPO seed 12 | 29.7 % | 60.1 % |
| `replicate/ppo13.json` | The recipe again, PPO seed 13 from `dmc.json` | 29.8 % | 62.6 % |
| `match/ppo-10x.json` | Ten times as long: 28,070 iterations, seed 70, its final network | 49.3 % | 68.8 % |
| `match/ppo-10x-i14030.json`, `match/ppo-10x-i2000.json` | The same run at iterations 14,030 and 2,000 | (i2000) 32.2 % | 66.0 %, 60.8 % |
| `match/ppo-dz.json` | `ppo2.json` trained on for 2,807 iterations, half its matches against DanZero and Expert | not played | 59.4 % |
| `match/ppo-dz-control.json` | The same, self-play only | not played | 61.3 % |

Hard bots: `ai2`, `ai3` and `ai7` pooled on OpenGuanDan, 3,000 matches
(`results/benchmark/scorecard.md`); `ppo2.json` wins 60.1 % there. Every
PPO network (the `ppo` files) plays only moves its proposal network ranks in its best 2
(`ml/MATCHES.md`, "The two-move limit").

Until December 25, 2026 the strongest agent here without DanZero's network was not a network alone but the endgame search over
Expert with `match/belief.json` guessing the hands
([`benchmark/README.md`](../benchmark/README.md), "Endgame search 2"); the agents of the last section are far stronger. Sources: `results/match/` and
`results/benchmark/`.

```bash
node agents/matcheval.mjs neural2:models/match/ppo2.json expert --matches 100
```

## Hand Guessing and Search (Step 5)

`match/belief.json` guesses where the cards a player cannot see are, and
`agents/netsearch.mjs` uses it to search on top of `match/ppo2.json`
([`ml/SEARCH.md`](../ml/SEARCH.md)).

| File | How it was made | Layers |
| --- | --- | --- |
| `match/belief.json` | `ml/train_belief.py`, 12 epochs, seed 0, on 1,191,414 positions from matches of `match/ppo2.json` against itself, Expert and Hard; chosen over two other trainings on check positions | 526 → 512 → 512 → 324 (6 answers for each of 54 card kinds) |

On 70,278 test positions its log-loss is 1.010 per hidden card kind against
1.246 for a uniform guess, and its calibration error is 1.0 %.

Search with `match/ppo2.json` and `match/belief.json`, 600 simulated moves
per choice (about 0.12 s per searched move on one core), on 300 deal
sequences played from both sides (600 matches):

| Matchup | Search wins |
| --- | --- |
| vs `match/ppo2.json` alone | 75.2 % (71.6 to 78.5) |
| vs Expert | 39.3 % (35.5 to 43.3), against 26.3 % for `match/ppo2.json` alone |

```bash
node agents/matcheval.mjs \
  "netsearch:weights=models/match/ppo2.json,belief=models/match/belief.json,budget=600,candidates=2,z=1" \
  expert --matches 100 --jobs 4
```

## Use

```bash
node agents/tournament.mjs neural-pass:models/selfplay-phase6.json hard --deals 100
```

Limits: each of the five single-hand networks was trained with one seed on one
laptop's budget, though training runs repeated with two other seeds in Phases 5
and 6 scored within 0.05 levels per hand of the seed-0 runs, and each was
scored against the game's own AIs. No model here has been scored against
people. Like the built-in AIs, all of them see only what a real player knows:
their own cards, public card counts and the cards already played.

## The Agents That Beat DanZero

| File | What it is |
| --- | --- |
| `deep/weights.json` | The 65 numbers of the tuned Expert's scoring, set by self-play (`agents/tune_expert.mjs`), generation 53 of the third round. Not a network |
| `deep/belief.json` | A hand-guessing model like `match/belief.json`, trained on 1.8 million positions of the tuned Expert's games (526 → 768 → 512 → 324; `ml/train_belief.py`) |
| `deep/refiner.json` | The refined Expert's network: 8,929 numbers that adjust the tuned Expert's score for each move (86 numbers about the table and 36 about the move → 64 → 16 → 1), after five rounds of self-play (`ml/train_refiner.py`). It runs in the compiled engine only |
| `deep/belief-refined.json` | The hand-guessing model again, trained on 2.9 million positions of the refined Expert's games (526 → 1024 → 512 → 324) |

| Agent | Play it as |
| --- | --- |
| Tuned Expert | `deep:weights=models/deep/weights.json,worlds=0` |
| Deep search | `deep:weights=models/deep/weights.json,belief=models/deep/belief.json` |
| Refined Expert | `deep:weights=models/deep/weights.json,net=models/deep/refiner.json,worlds=0` |
| Refined search | `deep:weights=models/deep/weights.json,net=models/deep/refiner.json,belief=models/deep/belief-refined.json,candidates=8` |

[ml/DEEP.md](../ml/DEEP.md) describes them.
