# Guandan Model: Search vs. Self-Play

Can a computer learn to play Guandan (掼蛋) better than a carefully hand-tuned
AI, on a few processor cores? This project compares two ways: **search**, which
thinks ahead over guessed hands, and **self-play**, where a neural network
teaches itself. It measures both against the four AI levels of the
[Guandan web game](https://github.com/LindenWang1/guandan)
([play it](https://lindenwang1.github.io/guandan/)), the rule-based bots of the
national AI competition, and DanZero, the published network.

*SAAS Data Foundations final project · Linden Wang · Fall 2026, and work since*

## What we found

**An agent built here now beats DanZero, on 4 processor cores and without using
its network.** DanZero is the published network, trained for 30 days on 160 CPUs
and one GPU. Four agents beat it in whole matches, by plans fixed before the
matches ([ml/DEEP.md](ml/DEEP.md)). All four grew from the web game's
hand-written Expert:

- **The tuned Expert** wins 616 of 1,000 matches (61.6%) against DanZero. It is
  Expert with 65 numbers in its scoring set by self-play, half an hour's work on
  this machine. No network, no thinking ahead.
- **The refined Expert** wins 842 of 1,000 matches (84.2%). A small network,
  1/150 the size of DanZero's, adjusts the tuned Expert's score for each move.
  It taught itself in about 4 hours and does not think ahead either.
- **Deep search** wins 435 of 500 matches (87.0%). It thinks ahead with the
  tuned Expert over many guesses of the hidden hands, drawn from a trained model
  and from what the others have played and passed on.
- **Refined search** wins 476 of 500 matches (95.2%): the same search with the
  refined Expert and a hand-guessing model of its own.

| Agent | DanZero | Hard bots |
| --- | --- | --- |
| **Refined search**† | 95.2% (93.2 to 97.0) | 99.9% (99.6 to 100.0) |
| **Deep search**† | 87.0% (84.0 to 89.8) | 98.5% (97.6 to 99.3) |
| **Refined Expert**, no search | 84.2% (82.0 to 86.4) | 98.4% (97.9 to 98.8) |
| **Tuned Expert**, no search and no network | 61.6% (58.8 to 64.3) | 94.2% (93.4 to 95.0) |
| DanZero, the published network | (itself) | 91.6% (90.8 to 92.5) |
| Endgame search 2: the original Expert, thinking ahead over learned guesses* | 26.2% (22.5 to 30.2) | 84.4% (82.9 to 85.9) |
| Endgame search, as first scored | 7.4% (5.9 to 9.2) | 74.5% (73.5 to 75.5) |
| Expert with its planned tribute return* | 7.0% (5.1 to 9.6) | 71.5% (69.7 to 73.3) |
| Self-play network, trained 10 times as long | 6.6% (5.2 to 8.3) | 68.8% (67.6 to 69.9) |
| Search on the self-play network | 4.0% (3.0 to 5.4) | 68.5% (67.4 to 69.6) |
| Expert, as first scored | 3.9% (2.9 to 5.3) | 65.0% (63.8 to 66.3) |
| Self-play network (step 4) | 2.2% (1.5 to 3.3) | 60.1% (58.8 to 61.3) |

Whole matches on OpenGuanDan, the competition's open simulator: 500 deals per
opponent, each played from both sides. Rows marked * played the first 250 of
those deals; rows marked † the first 250 against DanZero and the first 125
against each bot. The hard bots are `ai2`, `ai3` and `ai7` pooled; the other six
lose nearly every match to every agent or nearly repeat one another. Intervals
are 95%. They cover the luck of the deals; in the DanZero column that holds for
the top four rows (from [claims.md](results/benchmark/claims.md)), and the
others count each match as separate. Every agent and opponent:
[results/benchmark/scorecard.md](results/benchmark/scorecard.md), whose
intervals there differ from claims.md's by a few tenths for this reason.

- **A small network over a good hand-written player went much further than
  larger ones that started from nothing.** Those reach 68.8% on the hard bots,
  the refined Expert 98.4%. Its network only has to correct the tuned Expert,
  and it learns from positions where every move it considers was tried on the
  same cards. Which of the two matters more was not tested apart.
- **Good guesses of the hidden cards make search work.** In tuning, the endgame
  search gained 0.65 levels per hand on Expert (a hand won moves a side up by 1
  to 3 levels) with hands dealt by a model trained to guess them, and 0.33 with
  uniform guesses
  ([results/tuning/search2/summary.md](results/tuning/search2/summary.md)). The
  same held for search on a network: 75% against 64%
  ([ml/SEARCH.md](ml/SEARCH.md)). Weighing the guesses by how well they explain
  what each player played and passed on seems to help again
  ([ml/DEEP.md](ml/DEEP.md)).
- **Longer training pays, as far as one run can show.** Ten times the training
  added 7.8 percentage points on the hard bots (+6.5 to +9.2 over deals, +0.6 to
  +15.1 if the luck of training runs counts too).
- **The self-taught networks were held back by their setup.** They can only play
  one of two moves that a weak earlier network proposes. DanZero itself, held to
  those two moves and the networks' other limits, wins 12.5% against DanZero,
  and 46.0% with the other limits alone ([ml/MATCHES.md](ml/MATCHES.md)).
- **Small rules matter.** After a hand the losers give the winners their best
  card, the tribute, and get one back. Planning which card to hand back instead
  of giving the weakest one adds 6.9 points to Expert (+4.6 to +9.3; 71.5%
  against 64.6% on the same deals). The first whole-match results left it out
  ([CORRECTIONS.md](CORRECTIONS.md)).
- **Search improves DanZero too:** on top of its network it wins 60.0% against
  DanZero (56.9 to 63.0).

## What this does not show

- **Chosen on DanZero, though not trained on it.** Which versions to keep was
  decided on practice hands against DanZero. The matches above use other deals,
  but another opponent of its strength might do better against these agents.
- **Unequal thinking time.** Against DanZero, deep search takes 53 seconds of
  one core per match on average and refined search 67, at most two and a half
  minutes. The tuned and refined Experts take about a second, DanZero 1 to 3.
- **No games against people.** Published tests of DanZero against people
  disagree with each other, so its strength does not place these agents either.
- **One long training run.** Two more seeds of it, and three runs that choose
  among five moves instead of two, were planned and stopped far too early to
  score. Whether the gain holds for other seeds, and what five moves would do,
  is open.
- **The same 500 deals served for many comparisons,** most of them chosen after
  seeing earlier results. [results/benchmark/claims.md](results/benchmark/claims.md)
  tests them together and says which stay clear.
- **Six of the nine bots say little:** `ai5` is broken as published, `ai6`,
  `ai8` and `ai9` lose to everyone, and `ai1` and `ai4` are nearly the same
  program.
- **Only H1 to H3 below were pre-registered in the strict sense,** and later
  plans were written while the project was going on.

## The talk's results, December 8, 2026

These are frozen at commit `1c27b90` ([FROZEN.md](FROZEN.md)); the report is
[REPORT.md](REPORT.md). On 500 fresh duplicate deals (1,000 single hands per
matchup), with the plan committed before any of these games
([PREREGISTRATION.md](PREREGISTRATION.md)):

| | Matchup | Net levels per hand (95% CI) | Verdict |
| --- | --- | --- | --- |
| H1 | Search vs Expert | +0.37 (+0.29 to +0.45) | Supported |
| H2a | Self-play vs Hard | −1.01 (−1.13 to −0.90) | Not supported |
| H2b | Self-play vs Expert | −2.20 (−2.28 to −2.11) | Supported (does not beat Expert) |
| H3 | Search vs Self-play | +2.39 (+2.31 to +2.47) | Supported |

Five exploratory rounds followed. A smaller learning rate made further training
work, and averaging a run's checkpoints helped again: the best single-hand
network beats Hard by 0.43 levels per hand (+0.39 to +0.47) and still loses to
Expert (−0.99).

**Corrections since.** A review on December 25, 2026 found no wrong number and
several conclusions that went further than their numbers, among them how much
the learning rate explains, whether smaller rates help, how much the deal
decides and whether longer training pays. [CORRECTIONS.md](CORRECTIONS.md)
lists every one.

## Where to read more

The work was numbered as it was done, so older documents say "Phase" and "step".

| Topic | Older name | Read |
| --- | --- | --- |
| Endgame search and self-play on single hands | Phase 1 | [REPORT.md](REPORT.md), sections 5 and 6 |
| When to play over a partner | Phase 2 | [PHASE2.md](PHASE2.md), REPORT 6.6 |
| Learning rates, averaging, seeds | Phases 3 to 6 | [PHASE3.md](PHASE3.md) to [PHASE6.md](PHASE6.md), REPORT 6.7 to 6.10 |
| Rules checked against the national rules and OpenGuanDan | step 1 | [rules/RULES.md](rules/RULES.md) |
| The benchmark and its first results | step 2 | [benchmark/README.md](benchmark/README.md) |
| Whole-match networks, longer training, the two-move limit | step 4; analysis round, step 8 | [ml/MATCHES.md](ml/MATCHES.md) |
| Hand guessing and network search | step 5 | [ml/SEARCH.md](ml/SEARCH.md) |
| All nine bots, DanZero, search budgets | step 6 and follow-ups | [benchmark/README.md](benchmark/README.md) |
| DanZero with search, training against DanZero | the analysis round | [benchmark/README.md](benchmark/README.md) |
| The four agents that beat DanZero | December 25 and 26, 2026 | [ml/DEEP.md](ml/DEEP.md) |

## Layout

| Folder | Contents |
| --- | --- |
| `game/` | Pinned, hash-checked copy of the web game's rules engine and built-in AI (v3.5.1) |
| `fast/` | The same engine with a faster legal-move generator, checked to give identical output; every agent plays on it ([fast/README.md](fast/README.md)) |
| `rules/` | The national competition rules, OpenGuanDan's and the web game's, as selectable rulesets, with every difference documented ([rules/RULES.md](rules/RULES.md)) |
| `benchmark/` | Whole matches in OpenGuanDan, the competition's open simulator, against the competition's rule-based bots, from one command, with confidence intervals ([benchmark/README.md](benchmark/README.md)) |
| `agents/` | The search agent, the self-play agent, the tournament and the data generators (Node) |
| `ml/` | Training, analysis and figure scripts (Python) |
| `models/` | The trained networks, with a model card ([models/README.md](models/README.md)) |
| `tests/` | Node tests: legal moves only, no peeking at hidden cards, reproducible results, one test per competition rule, our rules checked against OpenGuanDan's recorded play, the fast engine's moves identical to the original's, the whole-match features and training records, hand guessing and search, and committed results replayed game for game; Python tests of the training and statistics code are in `tests/python/` |
| `data/` | Game-log dataset: 10,000 Expert-vs-Expert hands and every play |
| `results/`, `figures/` | Every number and figure in the report |

## Quick Start

Requirements: Node 22 or newer, Python 3.12 or newer.

```bash
npm test                                           # rules, agents and recorded games
pip install -r ml/requirements-lock.txt
python -m unittest discover -s tests/python        # training and statistics code
node agents/tournament.mjs hard normal --deals 100 # any matchup, with 95% confidence intervals
```

[REPRODUCE.md](REPRODUCE.md) says how to recheck every table from the committed
files in minutes, and how to replay the games behind them.

## License

MIT, like the game ([LICENSE](LICENSE)), except `agents/danzero.mjs`, which
translates Apache-2.0 code. [THIRD_PARTY.md](THIRD_PARTY.md) has the credits and
the papers this builds on.
