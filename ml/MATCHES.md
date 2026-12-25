# Training on whole matches (step 4)

The agents in `models/` were trained on single hands: every hand started at
level 2 with no tribute, and a hand's result was all that counted. A
competition match is different. It runs from level 2 until a team passes A,
the loser of each hand pays tribute, and how a hand is won (first and second
place, or first and last) decides how many levels a team climbs. An agent
that only knows single hands cannot choose its tribute and return cards (a fixed
rule does), cannot tell the Ace stage from any other hand, and does not know that conceding a level now
can matter less than reaching A later.

This step adds an agent that is trained on whole matches. It follows the two
published Guandan agents:

- DanZero (Lu et al., 2022, arXiv 2210.17087): Deep Monte Carlo (DMC)
  self-play, where a network scores each legal action by the result that
  followed it.
- DanZero+ (Zhao et al., 2023, arXiv 2312.02561): PPO on top of a trained DMC
  network, which proposes its best k actions at each choice and the policy
  chooses among them. k = 2 did best in their tests (55.13 % against the DMC
  agent it started from; 42.30 % with k = 3 and 38.45 % with k = 5).

## What is new

| File | What it does |
| --- | --- |
| `agents/features2.mjs` | Features version 2: the version 1 state (376 numbers) plus the match (36), the tribute and the cards it shows to be in other hands (54), finishing places (16) and the last 12 plays (396), 878 in all. An action is the version 1 action plus two flags, 143 numbers, so the same network can choose the card to return and, when cards tie, the card to pay as tribute. |
| `agents/neural2.mjs` | Plays a version 2 network: every play and the return (tied tribute cards differ only in suit, which its inputs do not show, so it always pays the first of them, as the fixed rule does). Greedy, epsilon-random or sampled with a temperature. Optionally restricted to the top k options of a second "proposal" network (the DanZero+ setup). A network saved with `"partner_pass": true` passes whenever its partner is winning the trick, as the published agent (`neural-pass`) and every built-in level do. |
| `agents/matchplay.mjs` | Self-play actor. Plays whole matches under a ruleset of `rules/competition.mjs` and writes one training record per choice. Optionally plays a share of matches against a built-in AI. `handValue` gives a hand's result (below). |
| `agents/matcheval.mjs` | Whole-match evaluation. Each deal sequence is played twice with the teams swapped (duplicate matches), and the win rate comes with a 95 % Wilson interval. Plays version 2 networks, the built-in AIs and every agent of `agents/tournament.mjs`, such as the published network as `neural-pass:models/selfplay-phase6.json`. |
| `ml/dmc2.py` | The version 2 network (default hidden layers 512, 256, 128), the record reader, the training target, JSON export and import, and `from_version1`, which starts a version 2 network from a published version 1 network. |
| `ml/train_match.py` | DMC on whole matches. `--init-v1` starts from a version 1 network; `--partner-pass` trains and saves the network with the pass rule; `--resume` continues a run with its optimizer state. |
| `ml/average2.py` | Averages the weights of a run's checkpoints into one network, as the published Phase 4 and Phase 6 networks were built. |
| `ml/train_ppo.py` | PPO after DMC, with a separate value network and generalised advantage estimation per team and match. |
| `ml/compare.py` | Compares two agents deal by deal, from two whole-match evaluations against the same opponent or from two OpenGuanDan benchmark results, with a 95 % interval from a bootstrap over deals. |
| `ml/check_parity2.py` | Checks that Node and PyTorch give the same scores for the same network on 120 positions from whole matches (plays, passes, tribute and returns), and that a network started from a version 1 network scores every play exactly as that network does. |
| `benchmark/seat.mjs` | The OpenGuanDan seat now follows the match (levels, the last hand, failed Ace attempts and the tribute) so a version 2 agent sees the same state there as in training, and it lets a version 2 agent choose its return. The networks ignore failed Ace attempts: the official rules they trained under have no such count, so its weights are all still 0. |

The record layouts are written out at the top of `agents/matchplay.mjs`, and
`ml/dmc2.py` and `ml/train_ppo.py` read exactly those layouts.

### The DMC target

A choice is valued by what it did for the hand and for the match:

    target = hand + match_weight * discount ** after * match

`hand` is how much this hand changed the chooser's team's lead in levels
(its level minus the other team's), divided by 3. Usually that is the levels
the winners climbed, but not at the Ace stage: a team on A that wins
without passing A climbs nothing, a team on Q that wins 1-2 climbs only 2,
and a team sent back from A to 2 loses up to 12 levels at once. The hand
that passes A counts as a climb of its usual size. Summed over a match, the
hand terms give the final lead plus that last climb, divided by 3. (A first
version counted every hand as the winners' usual climb; in 200 matches of
the Hard AI against itself that was wrong for 341 of 2,389 hands, 14 %.) `match` is +1 for a match win, -1 for
a loss and 0 for a draw at the hand limit. `after` is the number of hands
still played after this one, so a hand early in a long match carries less of
the match result than the hand that decided it. The defaults are
match_weight 1 and discount 0.9.

#### Starting from the published agent

`models/selfplay-phase6.json`, the published single-hand network (hidden
layers 256, 128, 64), already plays cards well. The version 1 state is the
first part of the version 2 state and the version 1 action the first part of
the version 2 action, so `dmc2.from_version1` builds a version 2 network that
keeps its weights and gives the new inputs zero weight. It scores every play
exactly as the published network does (`ml/check_parity2.py`: 97,202 plays
in 9,742 positions of 20 whole matches, largest difference 0, the same best
play every time), and training only has to learn the match. Its tribute and
return choices start untrained.

Two settings decide whether training from there helps or harms, and both
come from the published network's own history:

- **The pass rule.** The published network was trained, and is played, with
  the rule that it passes when its partner is winning the trick. Without the
  rule it plays worse (in 400 whole matches from seed 700,000: 70.3 %
  against Hard and 1.5 % against Expert, against 83.5 % and 12.8 % with it),
  and training then pulls its play away from what it learned. Runs that
  start from it use `--partner-pass`.
- **The step size.** Phase 4 and Phase 6 found that every smaller learning
  rate did better when training on from a trained network, and kept
  1×10⁻⁵ (PHASE6.md). A first run here at 1×10⁻⁴ and without the pass rule
  fell from 71 % to 31 % against Hard within 10 iterations and to about
  10 % by iteration 200. A run with only the hand target fell as fast, so the
  match target was not the cause. Runs that start from the published network
  use `--lr 1e-5`.

With both, the run keeps its strength (86.5 % against Hard at iteration 50,
200 matches). The kept network is the average of a run's checkpoints, as in
Phase 6 (`ml/average2.py`).

## The PPO stage

The policy starts as a copy of the DMC network, read as a softmax over its
scores with a temperature (0.1 by default). By default the DMC network stays
fixed and offers its best 2 options, as in DanZero+. Each team's choices in a
match form one trajectory. Its rewards are the hand results at the team's
last choice in each hand and the match result at its last choice in the
match. The exported policy carries the DMC network as `proposal`, so the
same Node code plays it in `matcheval.mjs`, the tournament and OpenGuanDan.

## Checks

- `tests/features2.test.mjs` (12 tests): sizes and the [0, 1] range over
  every state of several whole matches; the version 1 state is an unchanged
  prefix; no card face of another hand is read; a return between two other
  seats is invisible to a third; records are reproducible from their seed
  and their hand and match results agree with the game; the PPO record
  layout; a tiny temperature gives the greedy choice; the top-k proposal;
  version 1 networks are refused; the faster scoring used by version 2
  agents (`qValuesBatch` in `agents/neural.mjs`) gives exactly the values
  of the original; `handValue` at every stage of a match (an ordinary
  climb, the cap at A, a failed Ace attempt, a reset to 2 and the hand that
  passes A), and over whole matches the hand values of the two teams are
  opposite and add up to the final lead; and a network saved with the pass
  rule passes whenever its partner is winning the trick, records no choice
  for those passes, and otherwise plays exactly as without the rule.
- `ml/average2.py`: averaging a network with itself gives it back exactly,
  two networks average to their mean (largest difference 2.4e-7, float
  rounding), and networks with different settings are refused.
- The Python reader decodes the Node records exactly. With gamma and lambda
  set to 1 and a zero value network, the PPO returns equal the sum of the
  hand results plus the match result for every trajectory.
- A version 2 agent played 8 matches on OpenGuanDan against `agent:hard`
  and the `ai1` competition bot: 0 errors, the seat's moves matched the
  platform's every time (492 and 846 choices), and the agent chose its own
  return cards (its tribute choices are always the fixed rule's).
- `ml/compare.py`: gives exactly the paired differences and intervals of
  two separate scripts written during this step, for every comparison
  reported below.
- `ml/check_parity2.py` (needs PyTorch): Node and PyTorch scores must agree
  to within 1e-4 on every action (largest difference 1.9e-8 over 1,237
  actions), and the version 1 start must score every play exactly as the
  published network does.

## How to run

    # DMC on whole matches, official rules
    python ml/train_match.py --run runs/match --hours 5 --actors 3

    # the same, starting from the published network's card play, with its
    # pass rule and step size
    python ml/train_match.py --run runs/match --init-v1 models/selfplay-phase6.json \
        --partner-pass --lr 1e-5

    # the mean of a run's checkpoints from iteration 50 on
    python ml/average2.py --out runs/match/average.json runs/match/checkpoints/iter_00050.json runs/match/checkpoints/iter_00060.json ...

    # PPO from the DMC network, top 2 options
    python ml/train_ppo.py --run runs/ppo --init runs/match/latest.json --hours 5

    # whole-match evaluation, 100 deal sequences played both ways
    node agents/matcheval.mjs neural2:runs/ppo/latest.json expert --matches 100

    # the published network over whole matches, for comparison
    node agents/matcheval.mjs neural-pass:models/selfplay-phase6.json expert --matches 100

The commands above use the scripts' defaults, which are not the settings
behind `models/match/dmc.json` and `ppo2.json`. These are, every setting
written out (the seed and the run's own folder aside). The DMC run ended
after 668 iterations and the PPO run after 2,807 (at its 3-hour limit);
`--max-iters` gives those lengths on any machine.

    # dmc.json: self-play DMC from the published network (seed 4)
    python ml/train_match.py --run runs/r1self --max-iters 668 --hours 100 --actors 2 --matches 8 \
        --ruleset official --max-hands 80 --buffer 300000 --steps 100 --batch 1024 --lr 1e-5 \
        --hidden 512,256,128 --match-weight 1.0 --discount 0.9 --eps-start 0.05 --eps-end 0.01 \
        --eps-decay-iters 100 --mix 0.0 --opponents hard,expert --checkpoint-every 10 --threads 1 \
        --init-v1 models/selfplay-phase6.json --partner-pass --seed 4
    python ml/average2.py --out runs/dmc-avg.json runs/r1self/checkpoints/iter_00050.json ... iter_00660.json  # every 10th, 62 networks

    # ppo2.json: PPO from that average (seed 7); ppo2.json is checkpoints/iter_02000.json,
    # the checkpoint chosen on the selection matches (below)
    python ml/train_ppo.py --run runs/ppo2 --init runs/dmc-avg.json --max-iters 2807 --hours 100 \
        --actors 2 --matches 4 --ruleset official --max-hands 80 --temperature 0.1 --top-k 2 \
        --match-weight 1.0 --gamma 0.999 --lam 0.95 --clip 0.2 --entropy 0.01 --epochs 3 \
        --minibatch 256 --lr 3e-05 --value-lr 0.0003 --checkpoint-every 10 --threads 1 --seed 7

Averaging the 62 checkpoints of the DMC run gives `models/match/dmc.json`
exactly (the weights are identical; only the note of which files were
averaged differs).

    # the difference between two agents on the same deals
    python ml/compare.py matches results/match/ppo2-vs-expert.json results/match/phase6-vs-expert.json

    # OpenGuanDan: the same agent against the competition bots, with a config
    # like benchmark/baseline.json whose pairings name the agent as
    # "neural2:runs/ppo/latest.json"
    node benchmark/run.mjs --config runs/ppo/benchmark.json --out runs/ppo/benchmark-result.json

## Results

Five agents were scored on whole matches under the official rules. All
choices were made on the selection matches (seeds from 700,000); every
figure here is from matches none of them was chosen on: deal sequences
720,000 to 720,299, each played from both sides, 600 matches per pairing.
Win rates come with 95 % Wilson intervals, and differences between two
agents are paired by deal with a bootstrap over the 300 deal sequences
(`ml/compare.py`). The files are in `results/match/`.

| Agent | File | vs Hard | vs Expert |
| --- | --- | --- | --- |
| Published (Phase 6, single hands) | `models/selfplay-phase6.json` as `neural-pass` | 77.8 % (74.3 to 81.0) | 9.5 % (7.4 to 12.1) |
| Start (published play, network return) | `models/match/start.json` | 81.7 % (78.4 to 84.6) | 14.7 % (12.1 to 17.7) |
| DMC on whole matches | `models/match/dmc.json` | 85.0 % (81.9 to 87.6) | 14.5 % (11.9 to 17.5) |
| PPO, 1-hour pilot | `models/match/ppo1.json` | 92.2 % (89.7 to 94.1) | 22.8 % (19.7 to 26.4) |
| **PPO, 3-hour run** | `models/match/ppo2.json` | **92.3 % (89.9 to 94.2)** | **26.3 % (23.0 to 30.0)** |

- **Most of the gain is PPO's.** Against Expert the final agent scores 16.8 points
  more than the published network on the same deals (+12.3 to +21.3) and
  11.8 more than the DMC network it started from (+7.0 to +16.5). It beats
  the published network head to head in 464 of 600 matches (77.3 %,
  73.8 to 80.5).
- **Whole-match DMC on its own did not help against Expert:** the DMC
  network shows no gain on the start there (-0.2 points, -4.0 to +3.8) and
  no clear one against Hard (+3.3, -0.8 to +7.7). Its use is as the fixed
  proposal network for PPO, which also limits what PPO can learn ("The
  two-move limit", below).
- **Letting the network choose the card it returns already helps:** the
  start plays its cards and pays tribute exactly as the published network
  does, with the same pass rule, but chooses the card it hands back with the
  network instead of a fixed rule, and scores 5.2 points more against Expert
  (+1.8 to +8.7).
- **The longer PPO run was not clearly better than the 1-hour pilot:**
  +3.5 points against Expert (-1.5 to +8.3) and +0.2 against Hard
  (-2.8 to +3.2); head to head it wins 316 of 600 (52.7 %, 48.7 to
  56.6). Its checkpoints from iteration 400 to its last (2,807) scored
  between 21.5 % and 27.5 % against Expert on 200 selection matches each,
  too few to show a trend.
  *Corrected December 25, 2026:* this said that training had levelled off.
  It had not: both runs of "A second seed" climb over the same stretch (by
  3.0 and 4.8 points per 1,000 iterations, 2.3 and 3.7 standard errors), and
  a run 10 times as long won 49.3 % against Expert ("Longer training").
- **Expert is still stronger:** the final agent wins about a quarter of
  whole matches against it.

*Added December 25, 2026: these matches were played against a weakened Expert.*
Expert here hands back the weakest tribute card, as the web game's practice mode
does. The game's online bots hand back the card that hurts their own hand least,
and that alone wins 59.6 % of 1,000 matches on fresh deals against the Expert
of these tables (56.5 to 62.6; sequences 740,000 to 740,499). Against that
Expert, on the same deals as above (`ml/run_returns.sh`,
`results/match/returns/`):

| Agent | vs Expert, weakest card back | vs Expert, planned return | Difference, paired |
| --- | --- | --- | --- |
| `ppo2.json` | 26.3 % (23.0 to 30.0) | 15.0 % (12.4 to 18.1) | −11.3 points (−15.5 to −7.2) |
| `ppo-10x.json` | 49.3 % (45.3 to 53.3) | 38.3 % (34.5 to 42.3) | −11.0 points (−16.2 to −5.8) |

Comparisons between networks are not affected, since each met the same Expert.
What changes is how close they are to it: no network here is level with the web
game's best play.

How the final agent was chosen: checkpoints of both PPO runs (every 200
iterations of the pilot, every 400 of the 3-hour run, and each run's end)
played 200 selection matches against Expert; the best two (iteration 2000 of the 3-hour run,
27.5 %, and the pilot, 25.5 %) played 400 more selection matches, and the
higher total over all 600 was kept (27.7 % against 24.5 %).

Two runs that were tried and dropped: a first DMC run at 1×10⁻⁴ without the
pass rule (above), and a DMC run that played half its matches against Hard
and Expert, which stayed at 70 % to 79 % against Hard over 200 iterations
while self-play stayed at 84 % to 90 %, so it was stopped.

### Against the competition's bots

The final agent played the nine bots in OpenGuanDan on the step 2
baseline's deals (`benchmark/step4.json`, 1,800 matches), so every deal
pairs with the baseline's agents (`results/benchmark/step4.md`).

| Bot | Final agent | Published network | Difference, paired | Expert |
| --- | ---: | ---: | --- | ---: |
| `ai1` | 96.0 % | 91.0 % | +5.0 (+1.0 to +9.5) | 89.5 % |
| `ai2` | 15.0 % | 5.5 % | +9.5 (+3.0 to +15.5) | 23.0 % |
| `ai3` | 77.5 % | 57.0 % | +20.5 (+13.0 to +28.0) | 78.0 % |
| `ai4` | 96.0 % | 91.5 % | +4.5 (+0.5 to +8.5) | 89.0 % |
| `ai5`, `ai6`, `ai8`, `ai9` | 100 % | 99.5 % to 100 % | 0.0 to +0.5 | 99.0 % to 100 % |
| `ai7` | 86.5 % | 70.0 % | +16.5 (+9.0 to +24.5) | 90.5 % |
| **All** | **85.7 %** (84.0 to 87.2) | 79.4 % | | 85.4 % |

- **It does better than the published network against every bot that
  network did not already beat every time,** clearly against five, most
  against the three hardest (`ai2`, `ai3`, `ai7`), and it is now level with
  Expert overall.
- **`ai2` still beats it** (15.0 %), and Expert does better against `ai2`
  (23.0 %, a difference of 8.0 points, 0.5 to 15.5). The endgame
  search over Expert won 16 of 40 there; at full size it wins 33.5 %.
- **The pilot did as well:** 86.0 % overall, 0.3 points apart on the same
  deals. One match of 1,800 failed inside bot `ai8`, as in the baseline;
  `benchmark/levels.mjs` rebuilt every other match's levels with no
  difference from OpenGuanDan's. The pilot's run is kept as
  `results/benchmark/step4-pilot.json`.

### A second seed

To check that the final agent was not a lucky run, the whole recipe was run
again with new seeds, with every setting as above (December 13 to 14, 2026):

- **DMC, seed 11:** `train_match.py` exactly as for `dmc.json` with
  `--seed 11`, then the same average of its 62 checkpoints, kept as
  `models/replicate/dmc11.json`.
- **PPO, seed 12, from the new DMC network:** `train_ppo.py` exactly as for
  `ppo2.json` with `--init models/replicate/dmc11.json --seed 12`, kept as
  `models/replicate/ppo12.json`.
- **PPO, seed 13, from the original DMC network:** the same with
  `--init models/match/dmc.json --seed 13`, kept as
  `models/replicate/ppo13.json`. Between them, the two runs separate the
  luck of the DMC stage from the luck of the PPO stage.

Each PPO run was chosen exactly as `ppo2.json` was: its checkpoints every
400 iterations and its end played 200 selection matches against Expert; the
best two played 400 more, and the higher total over 600 was kept. Iteration
2,800 won in both runs (28.0 % and 34.3 % on the selection matches). The
selection matches are in `results/match/replicate/selection/`; the
checkpoints they name were not kept, only the two picks.

| Selection matches against Expert | 400 | 800 | 1,200 | 1,600 | 2,000 | 2,400 | 2,800 | End |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO seed 12 | 22.5 % | 19.0 % | 26.5 % | 24.5 % | 27.0 % | 29.5 % | 30.5 % | 24.5 % |
| PPO seed 13 | 18.5 % | 21.5 % | 22.0 % | 28.5 % | 29.0 % | 25.0 % | 33.0 % | 29.5 % |

On the fresh deals (720,000 to 720,299, both sides, 600 matches per
pairing; files in `results/match/replicate/`), with differences paired by
deal against the original:

| Agent | vs Hard | vs Expert | Difference from the original vs Expert | Head to head with `ppo2.json` |
| --- | --- | --- | --- | --- |
| DMC seed 11 | 82.5 % (79.3 to 85.3) | 11.5 % (9.2 to 14.3) | -3.0 from `dmc.json` (-6.7 to +0.5) | |
| PPO seed 12 | 90.0 % (87.3 to 92.2) | 29.7 % (26.2 to 33.4) | +3.3 (-1.7 to +8.3) | 322 of 600, 53.7 % (49.7 to 57.6) |
| PPO seed 13 | 93.7 % (91.4 to 95.4) | 29.8 % (26.3 to 33.6) | +3.5 (-1.5 to +8.3) | 349 of 600, 58.2 % (54.2 to 62.0) |
| Original, `ppo2.json` | 92.3 % (89.9 to 94.2) | 26.3 % (23.0 to 30.0) | | |

- **The recipe reproduces, with real spread between seeds.** Against Expert
  and Hard neither new agent differs clearly from the original, but seed 13
  beats it head to head (58.2 %, 54.2 to 62.0) and by 1.1 points on the bots
  below. The original was not a lucky seed; it sits a little below both.
- **Two DMC networks cannot say which stage the luck comes from.** The new
  one scores 3.0 points below the original against Expert, within noise
  (-6.7 to +0.5), and the PPO run from it reaches the same level.
- **A pick's selection score can run a few points high.** From iteration
  1,200 on, the checkpoints scored 22 % to 33 % on the selection matches.
  Seed 13's pick scored 34.3 % there and 29.8 % on fresh deals; seed 12's
  scored 28.0 % and 29.7 %, and the original's 27.7 % and 26.3 %. This is
  why every reported figure comes from deals no choice was made on.

Against the nine competition bots, on the step 6 deals (500 deals each
played from both sides, 1,000 matches per bot; `benchmark/replicate.json`,
run with `benchmark/run_replicate.sh`), with differences paired by deal
against the original's step 6 run (`results/benchmark/step6/network-*.json`).
Table: `results/benchmark/replicate.md`; every number:
`results/benchmark/replicate-summary.json`.

| Bot | Original, `ppo2.json` | PPO seed 12 | Seed 12 minus original, points | PPO seed 13 | Seed 13 minus original, points |
| --- | --- | --- | --- | --- | --- |
| ai1 | 94.5 % | 94.9 % | +0.4 (-1.4 to +2.2) | 95.6 % | +1.1 (-0.8 to +3.0) |
| ai2 | 14.5 % | 14.2 % | -0.3 (-3.3 to +2.5) | 18.5 % | +4.0 (+1.1 to +6.9) |
| ai3 | 78.1 % | 79.0 % | +0.9 (-2.4 to +4.2) | 80.0 % | +1.9 (-1.5 to +5.2) |
| ai4 | 94.3 % | 95.0 % | +0.7 (-1.2 to +2.6) | 95.4 % | +1.1 (-0.8 to +3.0) |
| ai5 | 100 % | 100 % | 0 | 100 % | 0 |
| ai6 | 100 % | 100 % | 0 | 100 % | 0 |
| ai7 | 87.6 % | 87.2 % | -0.4 (-3.2 to +2.4) | 89.4 % | +1.8 (-0.8 to +4.4) |
| ai8 | 993 of 993 | 996 of 996 | 0 | 996 of 996 | 0 |
| ai9 | 99.9 % | 99.8 % | -0.1 (-0.5 to +0.2) | 99.8 % | -0.1 (-0.5 to +0.2) |
| All nine | 85.4 % (84.9 to 85.9) | 85.6 % (85.1 to 86.0) | +0.1 (-0.5 to +0.8) | 86.5 % (86.0 to 87.0) | +1.1 (+0.4 to +1.7) |

- **The bots agree.** Seed 12 matches the original on every bot, within a
  point. Seed 13 is slightly stronger overall (+1.1 points, an interval clear
  of zero), mostly from ai2 (+4.0). That is the only one of the 14 per-bot
  differences that are not fixed at 100 % whose interval excludes zero; with
  14 such comparisons, one is about what chance alone gives, so it is a hint
  rather than a finding.
- **The weakness against ai2 is not one seed's.** All three networks win only
  14 % to 19 % against ai2, though the same recipe run 10 times as long wins
  24.5 % (`results/benchmark/loss-study.md`
  explains how ai2 plays differently).
- **Errors.** 4 of the 1,000 matches against ai8 stopped with a crash inside
  ai8's own code for each replicate, as in step 6 (7 for the original); they
  are left out, as there. No other match errored.
- **Checks.** `ml/replicate_table.py` builds the table and refuses a file
  that holds another network; `python3 ml/followup_check.py replicate`
  rebuilds every number independently from the match files (0 problems).
  The first two files (seed 12 against ai1 and ai2) record commit `281b812`
  and the rest `c9d989d`, as the code was pushed between them; the changes
  between the two only add DanZero's seat. 30 of the matches (the first 3
  deals from both sides of seed 12 against ai1, ai2 and ai8 and seed 13
  against ai3 and ai7) were played again from a fresh copy of `c9d989d` and
  came out identical, hand for hand.

## Compute

One actor process on an idle core of this workspace plays 23 hands a second
with the 256, 128, 64 network (about 1,000 choices a second) and 7 hands a
second with the 512, 256, 128 network (about 510 choices a second); a match
is about 13 hands. Three actors and the learner fill the four cores.

All of this step's training, counting one core for each actor and one for
the learner:

| Run | What it was | Matches | Time | Core-hours |
| --- | --- | ---: | ---: | ---: |
| First DMC run | 1×10⁻⁴, no pass rule; dropped | 5,592 | 20 min | 1.3 |
| Two diagnostics | 20 iterations each | 640 | 4 min | 0.2 |
| Self-play DMC | 1×10⁻⁵, pass rule; gives `dmc.json` | 10,688 | 70 min | 3.5 |
| Mixed DMC | half the matches against Hard and Expert; dropped | 3,456 | 24 min | 1.2 |
| PPO pilot | gives `ppo1.json` | 6,288 | 1 h | 3.0 |
| PPO main run | gives `ppo2.json` (iteration 2000, 16,000 matches) | 22,456 | 3 h | 9.0 |
| **All** | | **49,120** | | **18** |

Scoring and the two bot benchmarks took about 10 more core-hours. Training
ran at about 2,500 whole matches per core-hour (PPO) and 3,000 (DMC).

### What full scale would take

DanZero trained for 30 days on 160 CPU cores and one GPU, about 115,000
core-hours, roughly 6,000 times this step's training. That leaves out what
came before: with the Phase 1 network and the run behind the Phase 6 one
(about 24 core-hours), `ppo2.json` took about 42, roughly 1/2,700 of
DanZero's. At this pipeline's speed:

| Budget | Core-hours | Whole matches, about | On this 4-core workspace |
| --- | ---: | ---: | --- |
| This step | 18 | 49,000 | done |
| Ten times this step | 180 | 450,000 | about 2 days |
| 64 cores for a week | 10,750 | 27 million | about 4 months |
| DanZero's budget | 115,000 | 290 million | more than 3 years |

The match counts are at this pipeline's speed and network size; DanZero's
own count at its budget would differ.

*Corrected December 25, 2026.* This section ended by saying that more of the
same training was unlikely to be the best use of a larger budget, and that
other opponents to train against were more promising. Both were tested, and
both came out the other way.

### Longer training

The PPO recipe behind `ppo2.json`, run 10 times as long (28,070 iterations,
about 79 core-hours, `models/match/ppo-10x.json`), was planned and scored in
the analysis round ([benchmark/README.md](../benchmark/README.md), "Training
10 times as long"):

- On `ai2`, `ai3` and `ai7` pooled it wins 68.8 %, against 60.1 %, 60.1 % and
  62.6 % for the three networks above: 7.8 points more than their mean (+6.5
  to +9.2 over deals). That interval leaves out the luck of the training run.
  Counting each run as one draw from its recipe, it is +0.6 to +15.1, if both
  recipes vary equally from run to run, which one long run cannot show.
- Against Expert it wins 49.3 % (45.3 to 53.3) on this page's test matches
  (38.3 %, 34.5 to 42.3, when Expert plans its tribute return, above),
  and it beats `ppo2.json` in 70.3 % (66.6 to 73.8).

Two more seeds of this run were planned
([seeds-preregistration.md](../benchmark/seeds-preregistration.md)) and stopped
at iterations 1,077 and 1,080 of 28,070, too early to score. So the gain rests
on one training run.

Training on against DanZero and Expert for as long as step 4's run gave no
gain in the one run made (the same section, "Training against DanZero and
Expert").

### The two-move limit

DanZero+ lets PPO choose among the 2 best moves of its DMC network, which had
trained for 30 days, and this step copied that number. Our DMC network is far
weaker (14.5 % against Expert), and whatever it does not rank first or second
can never be played, however long PPO trains. A review measured how much that
costs. DanZero's published network played under our networks' limits, choosing
only among our DMC network's best k moves, against DanZero without limits (`agents/proposal_limit.mjs`, 100
deals from both sides, our engine). It also got their other limits: it always
passes to a winning partner, has one choice of cards for each combination, and
goes out whenever a move does.

| Moves offered | Wins against unlimited DanZero |
| --- | --- |
| 2 | 25 of 200 = 12.5 % (8.6 to 17.8) |
| 5 | 64 of 200 = 32.0 % (25.9 to 38.8) |
| all, with the other limits | 92 of 200 = 46.0 % (39.2 to 52.9) |

So even DanZero's judgement, held to two moves, loses to DanZero as our best
networks do. It is not a strict ceiling, since a policy trained under the
limit can adapt to it, but it means the losses to DanZero cannot be put down
to too little training alone.

Whether PPO does better with 5 moves is open. DanZero+ found the opposite with
its stronger proposals: 2 moves beat 5. Three runs with 5 moves were planned
([topk-preregistration.md](../benchmark/topk-preregistration.md)) and stopped
at 768 to 786 of 2,807 iterations, so they are not scored.
