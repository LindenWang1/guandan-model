# Hand guessing and search on top of the network (step 5)

The step 4 agent (`models/match/ppo2.json`, [MATCHES.md](MATCHES.md)) picks
each move with one pass of its network. This step adds a search that looks
ahead before it plays: it guesses the cards the other three players hold,
plays each candidate move in many guessed deals, finishes the hand with the
network, and keeps the move that did best. Search in card games with hidden
cards works this way (determinized or "perfect information" sampling), and
how good it is depends on how well the guessed deals match the real one, so
the step also trains a model that guesses the hidden hands.

The finish line, from the project plan: search on top must beat the network
alone at a fixed cost per move, with the lower end of the 95 % interval of
its win rate above 50 %.

## What is new

| File | What it does |
| --- | --- |
| `agents/belief.mjs` | What a player knows about the hidden cards (526 numbers): its own hand, the hidden cards, the level, and for each other seat its card count, the cards it played, the cards it is known to hold from the tribute, its finishing place, whether it resisted the tribute and what it passed on. The answer the model learns: for each of the 54 card kinds with hidden copies, how those one or two copies are split among the other three seats. It runs a trained model and samples deals from it, or samples them uniformly. |
| `agents/beliefgen.mjs` | Writes training positions for the hand-guessing model from whole matches of the step 4 network against itself, Expert or Hard. |
| `ml/train_belief.py` | Trains the hand-guessing model (PyTorch), keeps the epoch with the lowest check-data log-loss, exports it as JSON for Node, and scores a saved model (log-loss against a uniform guess and calibration). |
| `agents/netsearch.mjs` | The search agent (below). Plays as `netsearch:` in `agents/matcheval.mjs`. |
| `agents/matcheval.mjs` | Now plays `netsearch:` agents, reports their search statistics, and splits an evaluation over processes with `--jobs`, with the same results as one process. |
| `ml/run_step5.sh` | Every step 5 result from one command. |
| `models/match/belief.json` | The chosen hand-guessing model. |

## The hand-guessing model

**What it predicts.** A card kind (say, the 7 of hearts) has two copies in
the two decks. Each copy the player cannot see is in one of the other three
hands. With one hidden copy there are 3 answers; with two there are 6
(both with the partner, both with the next player, ..., one each with the
next and previous players). The model gives a probability for each answer,
for every hidden kind at once.

**Facts it must respect.** Some facts are certain: each seat holds a known
number of cards; a card paid or returned in the tribute is shown to all
(rule R-T7 in [rules/RULES.md](../rules/RULES.md)), so its holder is known
until it is played; and when the tribute is resisted, the resisting side
holds both Big Jokers. Both samplers keep all of these.

*Added December 25, 2026.* One certain fact was missed. A tribute is the
payer's highest card that is not wild, so whoever paid a King holds no Ace, no
level card but a wild one and no joker, apart from a card handed back to it.
In whole matches this applies at about 3 positions in 10, and there 46 % of
the uniform sampler's deals and 25 % of the learned sampler's broke it (the
real deal never did). `tributeTop=1` now keeps to it. It is off by default so
that the results below, which are what the agent as described scored, replay
exactly; what the fix changes is under "With the missing fact".

- **Uniform sampler.** Places the known cards first, then the Big Jokers
  restricted to the resisting seats, then shuffles the rest into the room
  left in each hand. Every deal consistent with the facts is possible.
- **Learned sampler.** Places the restricted kinds first and then the other
  kinds in random order, drawing each kind's split from the model's
  probabilities among the splits that still fit the room left in each hand.

**Passing tells you something.** A player who passes while an opponent is
winning the trick probably cannot beat that play. The state counts, for
each seat and each kind of play, how often it passed and how low the play
was that it did not beat, so the model can learn this.

**Data.** 1,191,414 training positions from 6,800 matches, a quarter of all
choices kept; half of the matches were the network against itself and half
against Expert or Hard, so the model sees more than one style of play.
68,782 check positions and 70,278 test positions come from separate deal
sequences (2,051,000,000 and 2,052,000,000).

**Model.** Two hidden layers of 512 units, one output per kind and answer,
masked softmax per kind, cross-entropy. Three trainings were compared on
the check positions only: 512, 512 for 6 epochs (log-loss 1.0198), 1024, 512
for 12 epochs (stopped at epoch 8 when it trailed, 1.0223), and 512, 512 for
12 epochs (1.0132, chosen). The choice used the check positions only. The
first training also printed its test score (1.0169); the chosen model was
scored on the test positions once.

| On the test positions | Log-loss per hidden kind |
| --- | --- |
| Uniform guess (the exact chance of each split given the room in each hand) | 1.246 |
| Hand-guessing model | 1.010 (19 % lower) |

That is on positions from the players it was trained on. On DanZero playing
itself (930 positions) it does less well: 13.8 % below the uniform guess, and
where it says 97 % it is right 90 % of the time.

Its calibration error is 1.0 %: when it says 30 %, about 30 % happens. It is
slightly overconfident between 50 % and 80 % (it says 64.5 % on average in
that range where 58.4 % happened).

## The search

At each play choice where the network would choose among two or more
options, with 27 cards or fewer in hand, and not when the network's pass
rule applies:

1. **Candidates.** The network's own pick, the next move in its proposal
   ranking, and passing when passing is allowed.
2. **Guessed deals.** Up to 64 deals from the learned sampler.
3. **Play-outs.** In each guessed deal, each candidate is played and the
   hand is finished by the network in all four seats. A candidate's score
   is the change in the team's lead in levels when the hand ends (as in
   step 4, it counts the Ace stage correctly). All candidates are scored on
   the same deals, so their differences are less noisy than their scores.
4. **Guard.** The network's pick stays unless another candidate is ahead by
   more than one standard error of the paired difference. Without a guard,
   search would often pick whichever move got the luckiest deals.

**Fixed cost per move.** The budget is 600 simulated moves per decision,
counted in moves rather than seconds so that results do not depend on the
machine. If the first guessed deal shows that 4 deals would not fit in the
budget (early in a long hand), the network's pick stands. Search therefore
works mostly in the later part of a hand, where a hand is decided and where
guessed deals are closest to the truth.

**What it never does.** It never reads the real hidden hands, only their
sizes. The same position always gets the same search, so every result
reproduces exactly from its seed, also when an evaluation is split over
processes.

**Settings.** Fixed before any scored game from timing alone, on deals not
used for any result (795,000 to 795,002; the last two were later among the 400
tuning deals of endgame search 2): 400 simulated moves left room to
search only the last few moves of a hand (75 % of searches stopped for lack
of budget), 600 moves with two candidates plus passing came to about 0.11 s
per searched move on one core, the cost the plan aimed for. No setting was
tuned on game results.

## Checks

- `tests/belief.test.mjs` (13 tests): the passes rebuilt from the plays match
  the real passes in whole matches; the state and the answer agree on which
  cards are hidden; sampled deals keep the facts above, including after a
  resisted tribute, and with `tributeTop` no payer is dealt a card above its
  tribute; the uniform sampler gives each seat its fair share
  (6,000 deals, within 4 standard errors); a saved model loads and gives
  valid probabilities; training records have the stated size and reproduce
  from their seed; search with one candidate plays exactly as the network;
  the network's ranking starts with its own pick; search never reads the
  real hidden hands and repeats itself exactly; and an evaluation split over
  processes equals one process.
- On 5,131 positions from whole matches, every sampled deal from both
  samplers kept the card counts, the known tribute cards and the Big Joker
  rule, and the real deal never broke the facts the samplers enforce.
- The Node and PyTorch models give the same probabilities (largest
  difference 8.9e-8).
- With one candidate and no passing, the search agent made the same choice
  as the network in all 4,436 choices of a test run.

## How to run

    # everything below, in order
    bash ml/run_step5.sh

    # training positions: the network against itself, Expert or Hard
    node agents/beliefgen.mjs --weights models/match/ppo2.json --first 2050000000 \
        --matches 1700 --rate 0.25 --mix 0.5 --out runs/belief/train0.bin

    # the hand-guessing model, then its score on the test positions
    python ml/train_belief.py --train "runs/belief/train?.bin" --val runs/belief/val.bin \
        --test runs/belief/test.bin --out runs/belief/belief.json --hidden 512,512 --epochs 12
    python ml/train_belief.py --score models/match/belief.json --test runs/belief/test.bin

    # search against the network alone, 300 deal sequences played both ways
    node agents/matcheval.mjs \
        "netsearch:weights=models/match/ppo2.json,belief=models/match/belief.json,budget=600,candidates=2,z=1" \
        neural2:models/match/ppo2.json --first 760000 --matches 300 --jobs 4

Search options (`key=value`, comma separated): `weights`, `belief`,
`sampler` (`learned` or `uniform`), `budget`, `minWorlds`, `maxWorlds`,
`candidates`, `pass`, `margin`, `z`, `maxCards`, `seed`.

## Results

Each deal sequence is played twice with the teams swapped (600 matches), with
95 % intervals. Sequences 760,000 to 760,299 were used for nothing else before;
the matches against Expert reuse step 4's test sequences, so that the two
pair, and nothing was tuned on either. Differences are paired
by deal sequence (`ml/compare.py`, bootstrap over sequences).

| Matchup | Search wins | Network alone | Difference |
| --- | --- | --- | --- |
| Search vs the network alone (760,000 to 760,299) | 75.2 % (71.6 to 78.5) | | |
| Search with uniform guessing vs the network alone (same deals) | 63.5 % (59.6 to 67.3) | | learned guessing +11.7 points (+6.8 to +16.7) |
| Search vs Expert (720,000 to 720,299) | 39.3 % (35.5 to 43.3) | 26.3 % (23.0 to 30.0) | +13.0 points (+8.2 to +17.7) |

- **The finish line is met.** Search on top beats the network alone in
  75.2 % of matches; the interval's lower end, 71.6 %, is well above 50 %.
  It won both matches of a deal sequence 172 times, split 107 and lost both
  21 times.
- **Guessing the hands well matters.** With uniform guessing, the same search
  wins 63.5 %. The learned guesses add 11.7 points on the same deals.
  (Both searches dealt some impossible hands; see "With the missing fact".)
- **It holds against a different opponent.** Against the network itself,
  the play-outs use the opponent's own network, which flatters search.
  Expert plays differently, and search still adds 13.0 points against it on
  the same deals as step 4's result (39.3 % against 26.3 %). Search still
  loses to Expert more often than not. The published Phase 6 network won
  9.5 % on these deals. *Added December 25, 2026:* that Expert hands back its
  weakest tribute card; one that plans its return is stronger
  ([MATCHES.md](MATCHES.md)), so 39.3 % flatters search too.

**Cost per move.** The budget is fixed in simulated moves; the times below
are on one core of the 4-core cloud machine, with every core busy.

| Run | Choices searched | Average per searched choice | Longest | Stopped after the first deal | Switched from the network's pick |
| --- | --- | --- | --- | --- | --- |
| vs the network alone | 52 % of 283,249 | 122 ms | 567 ms | 35 % | 10.9 % |
| uniform guessing | 51 % of 296,121 | 113 ms | 534 ms | 41 % | 9.4 % |
| vs Expert | 50 % of 280,026 | 133 ms | 621 ms | 35 % | 11.1 % |

A choice is not searched when there is one legal option or the pass rule
applies. When a search runs to the end it uses about 13 guessed deals on
average, but short endgames pull that up: the median is 7 and the most common
number 5 (287 searches checked), so many choices rest on few deals. A
whole match with search on one side took about 31 seconds of one core.

### With the missing fact

*Added December 25, 2026.* The learned and uniform searches again, now keeping
to the payer's highest card (`tributeTop=1`), on half of the deals above
(760,000 to 760,149, 300 matches each; planned in
[tribute-fact-preregistration.md](tribute-fact-preregistration.md), halved to
fit the machine's time limit, `ml/run_tribute_fact.sh`):

| Search against the network alone | As recorded, same deals | With the fact | Difference, paired |
| --- | --- | --- | --- |
| Learned guessing | 227 of 300 = 75.7 % | 217 of 300 = 72.3 % | −3.3 points (−10.3 to +3.7) |
| Uniform guessing | 193 of 300 = 64.3 % | 190 of 300 = 63.3 % | −1.0 points (−8.3 to +6.3) |

Neither moved by more than chance allows, so impossible hands did not visibly
hurt this search, and the recorded results stand. Learned guessing is still
ahead of uniform guessing with the fact in both: +9.0 points (+2.0 to +16.0),
against +11.3 (+4.3 to +18.3) as recorded on the same deals. At this size, an
effect of a few points either way would not show.

## What could make these results wrong

- **Search could be seeing the hidden cards.** It reads only their count:
  a test changes the real hidden hands while keeping everything public and
  checks that search makes exactly the same choices.
- **Settings tuned on the scoring deals.** None were: the settings were
  fixed and written in the project log before any scored game, from timing
  on separate deals. The Expert matches reuse step 4's test sequences.
- **The deal decides.** Every deal sequence is played from both sides, and
  differences are paired by sequence.
- **Flattering opponent.** Against the network itself the play-outs model
  the opponent exactly. Against Expert, which they do not model, the gain
  is about half as large: 13.0 points, or about 100 Elo, against 25.2 points
  over even, or about 190.
- **Faster machine, better result.** The budget is counted in moves, so the
  same command gives the same moves on any machine; only the times change.
- **A bug in the evaluation split over processes.** A test checks that a
  split run gives exactly the same matches as one process.

## Compute

About 18 core-hours on the 4-core cloud machine: 1.1 for the training
positions, about 1.1 for three trainings of the hand-guessing model, and
15.4 for the three evaluations (search is about 60 times slower per match
than the network alone). No GPU was used.

## Against the competition's bots (step 6)

The same search, with the same settings, then played the nine bots of the
DanZero competition on OpenGuanDan, 1,000 matches per bot, with the network
alone on the same deals ([benchmark/README.md](../benchmark/README.md),
Step 6). It won 88.7 % of 8,994 finished matches (88.3 to 89.1) against
85.4 % for the network alone, a gain of 3.3 points (+2.7 to +3.9), and the
gain was clear against four of the five bots that were not already beaten
every time (largest against `ai3`, +14.5 points; `ai1`, +1.7, 0.0 to +3.4,
is the fifth). `ai2` still won 78.8 % of its
matches against search. A searched choice took 150 ms on average there,
with search running on 80 % of choices.
