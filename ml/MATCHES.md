# Training on whole matches (step 4)

The agents in `models/` were trained on single hands: every hand started at
level 2 with no tribute, and a hand's result was all that counted. A
competition match is different. It runs from level 2 until a team passes A,
the loser of each hand pays tribute, and how a hand is won (first and second
place, or first and last) decides how many levels a team climbs. An agent
that only knows single hands plays the tribute at random, cannot tell the
Ace stage from any other hand, and does not know that conceding a level now
can matter less than reaching A later.

This step adds an agent that is trained on whole matches. It follows the two
published Guandan agents:

- DanZero (Lu et al., 2022, arXiv 2210.17087): Deep Monte Carlo (DMC)
  self-play, where a network scores each legal action by the result that
  followed it.
- DanZero+ (Lu et al., 2023, arXiv 2312.02561): PPO on top of a trained DMC
  network, which proposes its best k actions at each choice and the policy
  chooses among them. k = 2 did best in their tests (55.13 % against the DMC
  agent it started from; 42.30 % with k = 3 and 38.45 % with k = 5).

## What is new

| File | What it does |
| --- | --- |
| `agents/features2.mjs` | Features version 2: the version 1 state (376 numbers) plus the match (36), the tribute and the cards it shows to be in other hands (54), finishing places (16) and the last 12 plays (396), 878 in all. An action is the version 1 action plus two flags, 143 numbers, so the same network can choose the card to return and, when cards tie, the card to pay as tribute. |
| `agents/neural2.mjs` | Plays a version 2 network: every play, the tribute card on ties, and the return. Greedy, epsilon-random or sampled with a temperature. Optionally restricted to the top k options of a second "proposal" network (the DanZero+ setup). A network saved with `"partner_pass": true` passes whenever its partner is winning the trick, as the published agent (`neural-pass`) and every built-in level do. |
| `agents/matchplay.mjs` | Self-play actor. Plays whole matches under a ruleset of `rules/competition.mjs` and writes one training record per choice. Optionally plays a share of matches against a built-in AI. `handValue` gives a hand's result (below). |
| `agents/matcheval.mjs` | Whole-match evaluation. Each deal sequence is played twice with the teams swapped (duplicate matches), and the win rate comes with a 95 % Wilson interval. Plays version 2 networks, the built-in AIs and every agent of `agents/tournament.mjs`, such as the published network as `neural-pass:models/selfplay-phase6.json`. |
| `ml/dmc2.py` | The version 2 network (default hidden layers 512, 256, 128), the record reader, the training target, JSON export and import, and `from_version1`, which starts a version 2 network from a published version 1 network. |
| `ml/train_match.py` | DMC on whole matches. `--init-v1` starts from a version 1 network; `--partner-pass` trains and saves the network with the pass rule; `--resume` continues a run with its optimizer state. |
| `ml/average2.py` | Averages the weights of a run's checkpoints into one network, as the published Phase 4 and Phase 6 networks were built. |
| `ml/train_ppo.py` | PPO after DMC, with a separate value network and generalised advantage estimation per team and match. |
| `ml/compare.py` | Compares two agents deal by deal, from two whole-match evaluations against the same opponent or from two OpenGuanDan benchmark results, with a 95 % interval from a bootstrap over deals. |
| `ml/check_parity2.py` | Checks that Node and PyTorch give the same scores for the same network on 120 positions from whole matches (plays, passes, tribute and returns), and that a network started from a version 1 network scores every play exactly as that network does. |
| `benchmark/seat.mjs` | The OpenGuanDan seat now follows the match (levels, the last hand, failed Ace attempts and the tribute) so a version 2 agent sees the same state there as in training, and it lets a version 2 agent choose its tribute and return. |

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
  tribute and return cards.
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
| Start (published play, network tribute and return) | `models/match/start.json` | 81.7 % (78.4 to 84.6) | 14.7 % (12.1 to 17.7) |
| DMC on whole matches | `models/match/dmc.json` | 85.0 % (81.9 to 87.6) | 14.5 % (11.9 to 17.5) |
| PPO, 1-hour pilot | `models/match/ppo1.json` | 92.2 % (89.7 to 94.1) | 22.8 % (19.7 to 26.4) |
| **PPO, 3-hour run** | `models/match/ppo2.json` | **92.3 % (89.9 to 94.2)** | **26.3 % (23.0 to 30.0)** |

- **PPO is what helps.** Against Expert the final agent scores 16.8 points
  more than the published network on the same deals (+12.3 to +21.3) and
  11.8 more than the DMC network it started from (+7.0 to +16.5). It beats
  the published network head to head in 464 of 600 matches (77.3 %,
  73.8 to 80.5).
- **Whole-match DMC on its own did not help against Expert:** the DMC
  network scores the same as the start (-0.2 points, -4.0 to +3.8), though
  it gains against Hard (+3.3, -0.8 to +7.7). Its value is as the fixed
  proposal network for PPO.
- **Letting the network choose the tribute and return already helps:** the
  start plays its cards exactly as the published network does, with the
  same pass rule, but chooses its tribute and return cards with the network
  instead of a fixed rule, and scores 5.2 points more against Expert
  (+1.8 to +8.7).
- **The longer PPO run was not clearly better than the 1-hour pilot:**
  +3.5 points against Expert (-1.5 to +8.3) and +0.2 against Hard
  (-2.8 to +3.2); head to head it wins 316 of 600 (52.7 %, 48.7 to
  56.6). Its checkpoints from iteration 400 to its last (2,807) scored
  between 21.5 % and 27.5 % against Expert on the selection matches with no
  trend, so three times the training levelled off rather than kept
  climbing.
- **Expert is still stronger:** the final agent wins about a quarter of
  whole matches against it.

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
  (23.0 %, a difference of 8.0 points, 0.5 to 15.5). Search, the strongest
  agent here, wins 40 % against `ai2` on fewer deals.
- **The pilot did as well:** 86.0 % overall, 0.3 points apart on the same
  deals. One match of 1,800 failed inside bot `ai8`, as in the baseline;
  `benchmark/levels.mjs` rebuilt every other match's levels with no
  difference from OpenGuanDan's. The pilot's run is kept as
  `results/benchmark/step4-pilot.json`.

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
core-hours, roughly 6,000 times this step's training. At this pipeline's
speed:

| Budget | Core-hours | Whole matches, about | On this 4-core workspace |
| --- | ---: | ---: | --- |
| This step | 18 | 49,000 | done |
| Ten times this step | 180 | 450,000 | about 2 days |
| 64 cores for a week | 10,750 | 27 million | about 4 months |
| DanZero's budget | 115,000 | 290 million | more than 3 years |

The match counts are at this pipeline's speed and network size; DanZero's
own count at its budget would differ.

More of the same training is unlikely to be the best use of a larger
budget. Both PPO runs levelled off at 22 % to 28 % against Expert on the
selection matches, the 3-hour run no better than the 1-hour pilot on fresh
deals, and the DMC stage did not gain against Expert. The changes most
likely to need, and use, more compute are a pool of past versions and other
agents to train against (opponent variety), a larger network, and search at
play time: the endgame search agent is already the strongest agent here
against the bots (90.6 %). Each is a reading of these runs, not a
measured result, and each would be tested with the same selection and
reporting split before being kept.
