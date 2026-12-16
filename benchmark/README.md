# OpenGuanDan benchmark

Plays our agents in whole Guandan matches inside OpenGuanDan, the open
simulator of the national AI Guandan competition, against the competition's
rule-based bots, and reports win rates with 95% confidence intervals.

```sh
sh benchmark/fetch.sh          # once: OpenGuanDan and the bots, at pinned commits
node benchmark/run.mjs         # the baseline in benchmark/baseline.json
npm test                       # includes tests/benchmark.test.mjs (offline)
```

`run.mjs` writes `results/benchmark/baseline.json` (every match, the software
versions and the summary) and `results/benchmark/baseline.md` (the table).
`--only <text>` runs the pairings whose name contains the text, `--jobs`
sets the number of parallel matches (default 4) and `--config` takes another
pairing list. Every match is fixed by its seeds, so a rerun gives the same
results; this was checked by running the same matches twice and comparing
every match record. For a long run, `--resume` saves each finished match to
a `.partial.jsonl` file beside `--out` and, when started again after a stop
(the cloud workspace restarts now and then), plays only the matches not yet
saved; the file is removed once the run is written. A run stopped by force
after 5 of 12 matches and resumed gave every match record and the summary
exactly as one unbroken run.

Needs Node 22, Python 3 with numpy (one bot imports it) and Java 8 or later
(OpenGuanDan's move generator).

## Outside code

Nothing from either project is copied into this repository. `fetch.sh`
downloads both into `.cache/benchmark` (ignored by git) and checks the
commit.

| Project | Commit | License | Used for |
| --- | --- | --- | --- |
| [OpenGuanDan](https://github.com/GameAI-NJUPT/OpenGuanDan) | `c3e89f9` | No license file in the repository | Its Python table (`guandan-java/engine`) and Java move generator (`guandan-java-action.jar`), run unchanged |
| [guandan_mcc](https://github.com/AltmanD/guandan_mcc) | `e816ca3` | Apache-2.0 | The nine rule-based bots in `rl-frame/wintest/ai1` to `ai9`, run unchanged |
| [Danzero_plus](https://github.com/submit-paper/Danzero_plus) | `e2b900b` | No license file in the repository | DanZero's trained network (`wintest/danzero/q_network.ckpt`) and its two seat programs (`client0.py`, `client2.py`), run unchanged |

DanZero's paper (and DanZero+'s) tests against eight bots it calls
baseline1 to baseline8, the top eight of the first Chinese Guandan AI
competition, ranked by their place there. DanZero+'s code ships eight bots
in `wintest/ai1` to `ai8`, the same programs as guandan_mcc's `ai1` to `ai8`
with small fixes (one of them the `ai4` crash below), so baselineN is most
likely aiN, though neither paper says so. guandan_mcc adds a ninth, `ai9`.
OpenGuanDan's paper tests against four rule bots it calls Rule One to Rule
Four, also from a Chinese Guandan AI competition, without saying which
they are; its repository contains neither those bots nor the learned
agents the paper lists.

The recordings in `fixtures/` are OpenGuanDan's output, not its code: deals,
action lists and events of seeded random matches, made with
`capture.py` (below).

## Files

| File | What it does |
| --- | --- |
| `fetch.sh` | Downloads the three projects at their pinned commits |
| `run.mjs` | The one command: builds the match list from a config, runs it over several processes, writes results and the table |
| `baseline.json` | The step 2 baseline: our four strongest agents against each bot, and a seat check |
| `step4.json` | Step 4: the whole-match agent `models/match/ppo2.json` against each bot on the baseline's deals, so each result pairs deal by deal with the baseline (`ml/compare.py benchmark`) |
| `step6-search.json`, `step6-network.json` | Step 6, the fair test: the step 5 search and the step 4 network alone against each bot, 500 deals each played from both sides, on the same seeds, so every deal pairs between the two |
| `run_step6.sh` | Runs step 6 one agent and bot at a time into `results/benchmark/step6/`, carries on after a stop, then writes the table (`ml/step6_table.py`) |
| `danzero.json` | Follow-up: DanZero's published network against each bot, and our network alone and search against DanZero, on the step 6 seeds |
| `run_danzero.sh` | Runs `danzero.json` one pairing at a time into `results/benchmark/danzero/`, carries on after a stop |
| `budget.json` | Follow-up: search with 2 and 4 times its budget (1,200 and 2,400 simulated moves) against `ai2` and `ai3`, on the step 6 seeds |
| `run_budget.sh` | Runs `budget.json` into `results/benchmark/budget/`, then writes the table (`ml/budget_table.py`) |
| `budget-timing.json` | Follow-up: the first 20 deals of each budget against `ai2` again, in one run on one machine, to compare the time per move fairly |
| `replicate.json` | Follow-up to step 4: the networks of two more training runs of the step 4 recipe against each bot, on the step 6 seeds |
| `run_replicate.sh` | Runs `replicate.json` one network and bot at a time into `results/benchmark/replicate/`, carries on after a stop, then writes the table (`ml/replicate_table.py`) |
| `trace.mjs`, `trace.py` | Plays a config's matches with every choice recorded (the cards held, the play to beat and the play chosen), for `ml/loss_study.py`; the matches are the same as `run.mjs` plays |
| `seatcheck.json` | A larger seat check: the Hard AI on all four seats for 800 more deals |
| `bots.json` | Where each bot lives and which two client files fill its two seats |
| `driver.py` | Plays the matches of one job file in OpenGuanDan's table, with each seat a separate process |
| `seat.mjs` | One of our agents as a seat |
| `bothost.py` | One competition bot as a seat |
| `wire.mjs` | Converts cards and plays between the competition's message format and our engine |
| `compare.mjs` | The checks of OpenGuanDan against our engine, used by the tests |
| `levels.mjs` | Rebuilds every recorded match's levels from its hands and checks them against OpenGuanDan's |
| `stats.mjs` | Wilson confidence intervals |
| `capture.py` | Records OpenGuanDan's behaviour into `fixtures/` |

## How a match runs

`driver.py` creates OpenGuanDan's `Table`, seeds Python's `random` with the
match seed (the table deals and picks the first leader from it) and starts
four seat processes. It passes every message the table produces to its seat
as one JSON line and gives each "act" answer back to the table after
checking it with the table's own `validate`. An illegal answer, a crash or a
seat that takes longer than the timeout ends that match with an error, which
the results list. The table runs tribute, resisting, return, every hand and
the climb to A, and ends the match when a team wins at A (or after 50 resets
from A, its safety valve). Seats get `PYTHONHASHSEED=0` and their own seed,
and each runs in its own scratch directory, deleted afterwards.

### Our agents as seats (`seat.mjs`)

The seat rebuilds a game in our engine before each decision from what a
player at the table sees: its hand, every card played this hand, who has
finished, the play to beat, both teams' levels and each player's card count.
The three hidden hands are a seeded random deal of the unseen cards with the
right counts, so an agent that looked at them would learn nothing. The
chosen move is found in OpenGuanDan's action list by type, rank and cards
(`indexOf` in `wire.mjs`). Two kinds of move are read differently by
OpenGuanDan (`rules/RULES.md`, D15 and D16); the seat then plays the same
cards under OpenGuanDan's reading. Each seat counts how its moves were
matched, and the results report those counts.

Our agents were not built to choose tribute and return cards. The seats pay
the first top card in hand order and return the weakest offered card, the
web game's own choices (`defaultTributeChoice` and `defaultReturnChoice` in
`rules/competition.mjs`).

A whole-match agent, `neural2:<weights.json>`, makes both choices itself
and also sees the match as the seat has followed it in the messages: the
levels, the last hand's result, the tribute and the Ace attempts that
failed.

The step 5 search, `netsearch:<options>` (the options of
`agents/netsearch.mjs`), makes the tribute and return choices with its
network. For its plays the seat rebuilds the table as a `CompetitionGame`
under OpenGuanDan's rules, so a hand that ends inside a simulated play-out
moves the levels as OpenGuanDan would. Search deals its own guesses of the
hidden hands from what the seat has seen and never reads the random fill;
`tests/benchmark.test.mjs` checks that its answers do not change when the
fill does. Its statistics (searched choices, time per choice) are added to
the seat's counts as `search`.

Any spec `agents/tournament.mjs` accepts works; a relative weights path is
read from the repository root.

### The bots as seats (`bothost.py`)

Each bot is a ws4py `WebSocketClient` subclass that receives messages in
`received_message()` and answers with `self.send('{"actIndex": i}')`. The
host installs a stand-in for ws4py that opens no connection, loads the
bot's client file unchanged and feeds it the messages. What a bot prints
goes to its log, not to the protocol. A bot that does not answer an "act"
message with exactly one index, or answers a notification, stops the match
with an error.

Two bots need an import fixed, without changing their files: `ai5` imports
`utils.utils` but ships `utils.py`, so the host maps one onto the other;
`ai7` imports `tsolve` from a `test.py` that was never published and never
calls it, so the host supplies a stand-in that fails if it is ever called.
`ai6` reads and writes `data1.txt` to `data4.txt` in its working directory,
so its two seats each get fresh copies of the files they read. `ai1` writes
a log file in its working directory, which is deleted with it.

Read before running: the bots use only `json`, `random`, `copy`, `time`,
`logging` and `numpy`, open no sockets and start no programs; the only files
they write are their logs and `ai6`'s data files in their working directory.

### DanZero as a seat

DanZero+'s repository publishes the trained DanZero network
(`wintest/danzero/q_network.ckpt`) with two seat programs, `client0.py` and
`client2.py`, written like the bots: each is a ws4py client that turns the
platform's message into DanZero's state (`util.py`, 567 numbers for the
state and each legal action) and sends it over zmq, packed with pyarrow, to
a separate TensorFlow process (`actor.py`, `model.py`) that returns the
index of the action with the highest value. Tribute and the return use
fixed rules in the client.

`bothost.py --model <file>` runs the two client files unchanged and stands
in for the rest: a zmq whose socket computes the answer itself, a pyarrow
that passes the state through, and the network computed with numpy, so
neither TensorFlow, zmq nor pyarrow is installed. The checkpoint is a
Python pickle; the host reads it with an unpickler that accepts only numpy
arrays (anything else stops the load) and checks it holds exactly the 12
float32 arrays of a 567-512-512-512-512-512-1 network with tanh between
layers, as `model.py` builds it. Checks made before the runs:

- The file holds nothing but numpy arrays: its pickle opcodes name only
  numpy's array functions (md5 `93c1e920f6c2ee3dc1003b96ca871704`).
- The numpy network equals the same network built separately in PyTorch:
  on 2,000 random sets of 2 to 59 actions, with inputs of -1 to 2 as in
  DanZero's encoding, the values differ by at most 0.00003 and the chosen
  action is the same every time.
- DanZero's view of the game is right: over 3,374 of its choices in 12
  matches, the cards it counts as its own, as unseen and as each player's
  remaining match the table's.
- One numpy thread per seat (`OPENBLAS_NUM_THREADS=1`), so four seats on
  four cores do not slow each other down; matches came out the same with
  and without it.

## OpenGuanDan's messages

OpenGuanDan sends the competition's messages (the offline platform's
documentation, 离线平台使用说明.pdf) with five differences:

- **W1.** In the opening notice (`beginning`), `curRank`, `selfRank` and
  `oppoRank` are numbers, 2 to 14, that index `Card.RANKS`, not rank strings
  as in every later message.
- **W2.** When a seat leads, the platform sends `curPos` and `greaterPos` as
  -1 and `curAction` and `greaterAction` as None. OpenGuanDan repeats an
  earlier play there instead: the seat's own last play when the others all
  passed, and on the first lead after a return the previous hand's last
  play. Tribute and return requests repeat it too. A lead is therefore
  recognised by the absence of PASS in the action list. In the recordings,
  29 of the 6,000 sampled play decisions are first leads after a return.
- **W3.** With nothing to beat, `greaterAction` and `curAction` are
  `[null, null, null]` rather than None.
- **W4.** The anti-tribute notice names its count `antiNum`; the
  documentation says `antiNums`. The bots store every key as an attribute
  and read `_antiNum`, so they match OpenGuanDan.
- **W5.** The four jokers are a type of their own, `FourKings`, with rank
  `B`. The platform's documentation lists no such type, and the bots know
  the play only as a bomb of rank `JOKER` (`ai1`, `ai2`, `ai3`, `ai4`, `ai5`,
  `ai6` and `ai9` all test for that rank; none knows `FourKings`).

Our seat (`seat.mjs`, through `wire.mjs`) handles all five. The bot host
rewrites every message into the platform's form before a bot sees it
(`platform_message()` in `bothost.py`): W1's numbers become rank strings,
a lead and a tribute or return request carry -1 and None as the platform
sends them (W2, W3), and `FourKings` becomes `["Bomb", "JOKER", cards]`
(W5). Only values change; the action list keeps its length and order, so a
bot's answer, an index into it, is passed on unchanged.

The first baseline run, on December 12, 2026, passed OpenGuanDan's messages
to the bots unchanged. Two bots crashed when the four jokers came up
(`ai9` when it held them, `ai6` when they were played against it: 24 of the
first 2,700 matches), and every bot saw numeric levels in the opening notice
and stale plays when leading. That run was stopped and its results discarded;
the baseline is played with the rewrite.

## Checks against OpenGuanDan

`tests/benchmark.test.mjs` compares our engine with OpenGuanDan's recorded
behaviour (`compare.mjs`): legal plays in 5,971 positions, 484 tribute and
return decisions, and 40 whole matches (551 hands) replayed hand by hand
under the `openguandan` ruleset with zero differences. The results are in
`rules/RULES.md`, "Checked live against OpenGuanDan". The test file also
covers the message conversions, the seat (leads, follows, W2, tribute and
return), the bot host (with a stand-in bot written for the test), the match
list and the summary.

To remake the recordings (identical output given the same arguments):

```sh
PYTHONHASHSEED=0 python3 -I benchmark/capture.py \
  --ogd .cache/benchmark/OpenGuanDan/guandan-java \
  --states benchmark/fixtures/ogd-states.json.gz \
  --log benchmark/fixtures/ogd-log.json.gz --log-matches 40 --seed 2
```

## Method

- **Both sides of every deal.** Each pairing plays each table seed twice:
  our agent at seats 0 and 2, then at seats 1 and 3. With the same seed the
  first deal is the same, so the teams swap cards and seats. Every pairing
  uses the same seeds.
- **Win rate.** The share of matches our team wins, with a Wilson 95%
  interval. The results also give, per seed, whether our agent won both
  sides, one or neither, the mean number of hands, Ace resets and errors.
- **Seat check.** The last pairing puts the Hard AI on all four seats. It
  plays each deal once (both sides would be the same match), and seats 0
  and 2 should win about half. `seatcheck.json` repeats it for 800 more
  deals.
- **Search plays fewer deals.** A search match takes 20 to 90 seconds on
  average, depending on the bot, so the search agent plays 20 seeds (40 matches) per bot where
  the others play 100 (200 matches); its intervals are wider.
- **Errors.** A match that ends in an error counts for neither side: it is
  left out of the win rate and listed in the results with its message.

## Results

The baseline was played on December 12, 2026, at commit `caff908`, with
OpenGuanDan at `c3e89f9` and the bots at `e816ca3`: 5,960 matches in about
three hours on 4 cores. Every match, the software versions and the summary
are in [results/benchmark/baseline.json](../results/benchmark/baseline.json);
the full table, with every interval, is
[results/benchmark/baseline.md](../results/benchmark/baseline.md).

Our team's win rate in whole matches (200 matches per cell, 40 for search):

| Bot | Hard | Expert | Self-play network | Search |
| --- | ---: | ---: | ---: | ---: |
| `ai1` | 90.5% | 89.5% | 91.0% | 95.0% |
| `ai2` | 11.0% | 23.0% | 5.5% | 40.0% |
| `ai3` | 33.0% | 78.0% | 57.0% | 90.0% |
| `ai4` | 89.5% | 89.0% | 91.5% | 95.0% |
| `ai5` | 100.0% | 100.0% | 100.0% | 100.0% |
| `ai6` | 100.0% | 100.0% | 100.0% | 100.0% |
| `ai7` | 71.5% | 90.5% | 70.0% | 97.5% |
| `ai8` | 100.0% | 100.0% | 100.0% | 100.0% |
| `ai9` | 98.0% | 99.0% | 99.5% | 97.5% |
| All nine | 77.0% | 85.4% | 79.4% | 90.6% |

The self-play network is `neural-pass:models/selfplay-phase6.json`.

- **`ai2` is the strongest bot by far.** It beats every one of our agents:
  it wins 89% of matches against Hard, 77% against Expert, 94.5% against
  the self-play network and 60% against search (95% intervals: Hard 7.4% to
  16.1%, Expert 17.7% to 29.3%, network 3.1% to 9.6%, search 26.3% to
  55.4%). It is also the slowest: its matches take about 13 seconds of
  thinking by all four seats, against about 2 seconds for most bots.
  `ai3` is second: Hard wins only 33% against it.
- **`ai5`, `ai6` and `ai8` lose every match**, and `ai9` nearly every one,
  to all four agents. `ai1` and `ai4` give nearly the same results.
- **Search is our strongest agent** here, then Expert. Search is the only
  agent whose interval against `ai2` reaches above 50%, but at 40 matches
  that interval is wide.
- **Two matches ended in an error, both inside `ai8`'s own code** (Hard,
  seed 20261230, side B; the self-play network, seed 20261253, side A). Its
  `client3.py` and `client4.py`, line 278, read the cards of the k-th
  straight in its hand at positions 4k+1 to 4k+5 of a list that stores five
  cards per straight from position 5k, so with a single straight they ask
  for a sixth entry. The message the bot received was in the platform's own
  form, so the same crash would happen on the platform. The bots run
  unchanged, so both matches are left out; every other cell has all its
  matches.
- **Our seats read every move correctly.** Over 2,202,173 decisions by our
  seats, 1,476,232 plays were found in OpenGuanDan's action list exactly and
  37 under OpenGuanDan's reading of the same cards (D15, D16); none failed
  to match, and every card count agreed with the platform's.
- **No seat edge.** In the baseline's seat check seats 0 and 2 won 88 of 200
  deals (44.0%, 37.3% to 50.9%). The 800 more deals of `seatcheck.json`
  gave 404 wins (50.5%, 47.0% to 54.0%; results in
  [results/benchmark/seatcheck.json](../results/benchmark/seatcheck.json)),
  492 of 1,000 (49.2%) in all. Every bot pairing plays both sides of every
  deal in any case.
- **Levels follow the rules.** `node benchmark/levels.mjs <results.json>`
  rebuilds every match's levels from its hands under the rules the seat
  follows (D1: a team on A that wins with its partner last has failed, and
  its 4th failure sends it back to 2) and compares each hand's level and the
  number of resets with what OpenGuanDan recorded. All 5,958 finished
  baseline matches and all 800 seat-check matches agree, 14 and 2 resets
  included; `tests/benchmark.test.mjs` runs this check on both files. No
  match reached OpenGuanDan's limit of 50 Ace resets.

**Step 4.** The whole-match agent `models/match/ppo2.json` played the same
deals (`step4.json`, December 12, 2026, 63 minutes on 4 cores) and won
85.7% of 1,799 matches, against 79.4% for the Phase 6 network and 85.4% for
Expert on the same deals; `ai2` still beats it (15.0%). One match failed
inside `ai8`, as in the baseline, and `levels.mjs` found every other
match's levels the same as OpenGuanDan's. Results:
[results/benchmark/step4.md](../results/benchmark/step4.md), with the
1-hour pilot's run in
[results/benchmark/step4-pilot.md](../results/benchmark/step4-pilot.md); the
analysis is in [ml/MATCHES.md](../ml/MATCHES.md).

### Step 6: the fair test

The step 5 search (`benchmark/step6-search.json`) and the step 4 network on
its own (`benchmark/step6-network.json`) played every bot on the same 500
deals, each from both sides: 1,000 matches per bot and agent, 18,000 in all,
from December 12 to 13, 2026 (22.8 hours on 4 cores; 2.7 hours for the
network, 20.1 for search), at commit `400a713` with OpenGuanDan at `c3e89f9`
and the bots at `e816ca3`. The deals start at the baseline's seed, so the
network's first 100 deals per bot are the step 4 matches; all 1,800 of them
came out the same, every hand included. `sh benchmark/run_step6.sh` reruns it
all and writes the table; `python3 ml/step6_check.py` rechecks the table from
the match files.

Our team's wins out of finished matches, with 95% intervals, and the gain
from search taken deal by deal:

| Bot | Search | Network alone | Gain from search, points |
| --- | ---: | ---: | ---: |
| `ai1` | 962/1,000 = 96.2% (94.8 to 97.2) | 945/1,000 = 94.5% (92.9 to 95.8) | +1.7 (0.0 to +3.4) |
| `ai2` | 212/1,000 = 21.2% (18.8 to 23.8) | 145/1,000 = 14.5% (12.5 to 16.8) | +6.7 (+3.9 to +9.6) |
| `ai3` | 926/1,000 = 92.6% (90.8 to 94.1) | 781/1,000 = 78.1% (75.4 to 80.6) | +14.5 (+11.7 to +17.4) |
| `ai4` | 966/1,000 = 96.6% (95.3 to 97.6) | 942/999 = 94.3% (92.7 to 95.6) | +2.3 (+0.6 to +4.0) |
| `ai5` | 1,000/1,000 = 100% (99.6 to 100) | 1,000/1,000 = 100% (99.6 to 100) | 0 |
| `ai6` | 1,000/1,000 = 100% (99.6 to 100) | 1,000/1,000 = 100% (99.6 to 100) | 0 |
| `ai7` | 917/1,000 = 91.7% (89.8 to 93.3) | 876/1,000 = 87.6% (85.4 to 89.5) | +4.1 (+1.6 to +6.6) |
| `ai8` | 994/994 = 100% (99.6 to 100) | 993/993 = 100% (99.6 to 100) | 0 |
| `ai9` | 1,000/1,000 = 100% (99.6 to 100) | 999/1,000 = 99.9% (99.4 to 100) | +0.1 (0.0 to +0.3) |
| All nine | 7,977/8,994 = 88.7% (88.3 to 89.1) | 7,681/8,992 = 85.4% (85.0 to 85.9) | +3.3 (+2.7 to +3.9) |

The full table and every number behind it are in
[results/benchmark/step6.md](../results/benchmark/step6.md) and
[results/benchmark/step6-summary.json](../results/benchmark/step6-summary.json);
each run's matches are in `results/benchmark/step6/`.

- **Search beats the network alone wherever there was room.** The gain is clear against `ai2`, `ai3`, `ai4` and `ai7`, and
  largest against `ai3` (+14.5 points). Against `ai5`, `ai6`, `ai8` and
  `ai9` the network alone already wins every match or all but one.
- **`ai2` still beats both.** It wins 78.8% of matches against search and
  85.5% against the network alone.
- **How search spent its time.** Search ran on 1,666,746 of the search
  seats' 2,091,423 plays (79.7%; the others had only one candidate). A
  searched choice took 150 ms on average and at most 1.5 seconds.
  On 35.9% of searched choices 4 guessed deals did not fit in the budget
  (long hands early on), so the network's choice stood, as designed; search
  changed the network's choice on 11.4%.
- **Fourteen matches ended in an error inside the bots' own code** and count
  for neither side: 13 inside `ai8` (7 with the network, 6 with search; the
  `client3.py`/`client4.py` line 278 crash described above) and 1 inside
  `ai4`, which returns tribute from a bomb with `for key, value in
  bomb_info:` over a dict (`action.py`, line 1304, `choose_in_bomb`) and so
  fails whenever it has to. The bots run unchanged. Counting all 14 as
  losses would give 88.6% for search and 85.3% for the network alone.
- **Our seats read every move correctly.** All 4,232,195 plays by our seats
  were found in OpenGuanDan's action list (6 of them under its reading of
  the same cards), and every card count agreed with the platform's. `levels.mjs`
  found the levels of all 17,986 finished matches the same as OpenGuanDan's.
- **The results replay.** Every match is set by its seeds; search counts its
  budget in simulated moves, not seconds, so the load on the machine does
  not change its choices. Eight search matches against `ai2` and `ai3`,
  played again four at a time, came out the same move for move.

What could make these numbers wrong:

- **Time per move is not fixed.** The plan said a fixed time per move; the
  budget is fixed in simulated moves instead (600 per choice), so that
  results do not depend on the machine's load. The time a searched choice
  took varied from bot to bot (139 to 222 ms on average) because our seats
  and the bots shared 4 cores.
- **The pooled interval covers these nine bots only.** It resamples deals
  within each bot, so it measures the luck of the deals, not the choice of
  bots; over another set of opponents the average would differ.
- **The deals are not new to the network.** Its first 100 deals per bot
  are the step 4 matches. Nothing was chosen on them: search's settings come
  from step 5 against Expert in our own simulator, and the network was
  trained on self-play.
- **The bots' crashes.** Fourteen matches are left out. Their deals are
  spread over the run, and counting them as losses changes the totals by
  0.1 points.

### Follow-up: DanZero, the published network

DanZero (Lu et al., 2022, arXiv 2210.17087) is the only published Guandan
agent whose trained network is public. It played the nine bots on the step 6
deals, 500 deals from both sides per bot, and then our network alone and
search played it on the same 500 deals (`benchmark/danzero.json`,
`sh benchmark/run_danzero.sh`), from 7:15 AM to 5:37 PM UTC on December 14,
2026 (10.4 hours on 4 cores). DanZero sits in seats 0 and 2 against the bots
exactly where our agents sat in step 6, so every match pairs with a step 6
match on the same deal. `python3 ml/danzero_table.py` writes the table;
`python3 ml/followup_check.py danzero` rechecks it from the match files.

| Bot | DanZero | Paper's Table I | Our search | Our network alone | Search minus DanZero, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ai1` | 998/1,000 = 99.8% (99.3 to 99.9) | 90.12% | 96.2% | 94.5% | -3.6 (-4.8 to -2.4) |
| `ai2` | 762/1,000 = 76.2% (73.5 to 78.7) | 82.61% | 21.2% | 14.5% | -55.0 (-58.4 to -51.6) |
| `ai3` | 993/1,000 = 99.3% (98.6 to 99.7) | 100% | 92.6% | 78.1% | -6.7 (-8.4 to -5.1) |
| `ai4` | 998/1,000 = 99.8% (99.3 to 99.9) | 87.45% | 96.6% | 94.3% | -3.2 (-4.4 to -2.1) |
| `ai5` | 1,000/1,000 = 100% (99.6 to 100) | 100% | 100% | 100% | 0 |
| `ai6` | 1,000/1,000 = 100% (99.6 to 100) | 100% | 100% | 100% | 0 |
| `ai7` | 994/1,000 = 99.4% (98.7 to 99.7) | 100% | 91.7% | 87.6% | -7.7 (-9.5 to -6.0) |
| `ai8` | 997/997 = 100% (99.6 to 100) | 100% | 100% | 100% | 0 |
| `ai9` | 1,000/1,000 = 100% (99.6 to 100) | not tested | 100% | 99.9% | 0 |
| All nine | 8,742/8,997 = 97.2% (96.9 to 97.5) | | 88.7% | 85.4% | -8.5 (-9.0 to -8.0) |

Head to head, on the same 500 deals from both sides:

| Our agent | Wins against DanZero | Hands won | Deals won from both sides | Deals lost from both sides |
| --- | ---: | ---: | ---: | ---: |
| Network alone | 22/1,000 = 2.2% (1.5 to 3.3) | 21.8% | 0 | 478 |
| Search | 40/1,000 = 4.0% (3.0 to 5.4) | 23.5% | 0 | 460 |

The full tables are in
[results/benchmark/danzero.md](../results/benchmark/danzero.md) and
[results/benchmark/danzero-summary.json](../results/benchmark/danzero-summary.json);
each run's matches are in `results/benchmark/danzero/`.

- **DanZero is much stronger than our agents.** It beats the nine bots
  8.5 points more often than search and 11.8 more than the network alone,
  on the same deals, and it beats both of our agents in about 96 to 98% of
  matches. Search gains 1.8 points over the network alone against it (+0.3
  to +3.3).
- **The difference is mostly `ai2`.** DanZero beats `ai2` 76.2% of the
  time; our agents win 14.5% and 21.2%. Against every other bot DanZero
  loses at most 7 matches in 1,000.
- **Our measurement of DanZero agrees with its paper only in part.** Against
  `ai2`, `ai3`, `ai5` to `ai8` it is within 7 points of Table I (76.2%
  against 82.61% for `ai2`). Against `ai1` and `ai4` it does 10 to 12 points
  better than the paper says (99.8% against 90.12% and 87.45%). The paper
  plays 1,000 games per bot without saying whether a game is a whole match,
  does not say which bot is which baseline, and some of its cells do not add
  up to 100%; and DanZero+'s copies of the bots carry small fixes. Any of
  these could account for the difference.
- **`ai1` and `ai4` are nearly the same program.** They carry the same
  author's header, and their `action.py` files differ mostly in logging and
  comments. In step 6, the network's matches against them came out the same,
  every hand included, on 899 of 1,000 deals (search: 911); no other two
  bots share more than 26. The nine bots are in effect eight opponents.
- **The network file is DanZero's own, run with numpy** (see "DanZero as a
  seat" above); the checks there found its choices identical to the same
  network built in PyTorch.

What could make these numbers wrong:

- **The commit in the result files.** Every DanZero result file records
  this repository at `281b812`, the last commit before DanZero support was
  added; that support was not yet committed when the matches ran and is in
  commit `0420cbb`. To confirm nothing changed, 24 matches were played
  again from a fresh copy of the repository at `88b60cd` (DanZero against
  `ai2` and `ai8`, and our network alone and search against DanZero, 3
  deals each from both sides), and every hand came out the same.
- **DanZero's tribute and return are fixed rules** in its client files, as
  published; only its play comes from the network.
- **Three matches are left out.** They crashed inside `ai8`'s own code
  (the `client3.py`/`client4.py` line 278 crash of step 6) and count for
  neither side; counted as DanZero losses they would lower its total by
  0.03 points.

### Follow-up: a second training seed

Two more networks trained with the step 4 recipe and new seeds
(`models/replicate/ppo12.json` and `ppo13.json`; how they were trained and
chosen is in `ml/MATCHES.md`, "A second seed") played the nine bots on the
step 6 deals, 1,000 matches per bot (`benchmark/replicate.json`,
`sh benchmark/run_replicate.sh`), from 2:01 PM to 9:06 PM UTC on December
14, 2026. `python3 ml/replicate_table.py` writes the table
(`results/benchmark/replicate.md`); `python3 ml/followup_check.py replicate`
rechecks it from the match files (0 problems).

| | Step 4 network | Seed 12 | Seed 13 |
| --- | ---: | ---: | ---: |
| All nine bots | 7,681/8,992 = 85.4% | 7,697/8,996 = 85.6% | 7,783/8,996 = 86.5% |
| Minus the step 4 network, paired by deal | | +0.1 (-0.5 to +0.8) | +1.1 (+0.4 to +1.7) |
| `ai2` | 14.5% | 14.2% | 18.5% |

Both replicates play the bots as well as the step 4 network, so its step 6
result is not a lucky seed; all three lose to `ai2` most of the time.

### Follow-up: why our agents lose to `ai2`

`ai2` is the one bot that beats both agents in step 6. To see why,
`benchmark/trace.mjs` played step 6 matches again with every choice
recorded: the cards held, the play to beat and the play chosen. It replays
the same matches as `run.mjs`, and `ml/loss_study.py` refuses a traced match
unless its id, winner and hand order agree with the step 6 match file; all
2,200 traced matches agreed. The traces cover the network against `ai1`
(1,000 matches, as a comparison with a bot it beats), the network against
`ai2` (1,000) and search against `ai2` (the first 200). The network's trace
against `ai2` was made with an earlier recorder; its first 20 matches,
recorded again with `trace.mjs`, came out the same choice for choice, as
did 3 matches against `ai1` traced again from a fresh copy of the code. The
traces themselves are not kept (about 450 MB); `trace.mjs` remakes them.

```
node benchmark/trace.mjs --config benchmark/step6-network.json --only bot:ai1 --out net-ai1.trace.jsonl
node benchmark/trace.mjs --config benchmark/step6-network.json --only bot:ai2 --out net-ai2.trace.jsonl
node benchmark/trace.mjs --config benchmark/step6-search.json --only bot:ai2 --first 200 --out search-ai2.trace.jsonl
python3 ml/loss_study.py --trace network:ai1=net-ai1.trace.jsonl \
  --trace network:ai2=net-ai2.trace.jsonl --trace search:ai2=search-ai2.trace.jsonl
```

The tables are in
[results/benchmark/loss-study.md](../results/benchmark/loss-study.md) and
[results/benchmark/loss-study-summary.json](../results/benchmark/loss-study-summary.json),
with 95% intervals from a bootstrap over matches. The main findings:

- **The gap is in card play, not the cards dealt.** The network wins 67% of
  hands against `ai1` but 34% against `ai2`. When both teams start a hand
  with the same number of bombs, it still wins 71% against `ai1` and 33%
  against `ai2`. At every difference in bombs, from 3 fewer to 3 more,
  the gap stays between 25 and 38 points.
- **`ai2` plays long combinations.** It leads 5 or more cards (not bombs) on
  37% of its leads, against 10% for `ai1` and 30 to 32% for our agents, and
  leads a straight 41% of the time when it holds one without a wild card,
  against 11% for `ai1` and 19 to 23% for ours.
- **Our agents spend bombs early; the bots keep them for later.** Our team
  plays 1.7 to 2.0 bombs per hand while the other team still holds more than
  15 cards each, against 0.73 to 0.77 for the bots. Late in a hand (an
  opponent holding 6 cards or fewer), facing a plain play with a bomb in
  hand, the bots bomb 56 to 59% of the time and pass 7 to 14%; our agents
  bomb 35 to 40% and pass 24 to 30%.
- **`ai2` is not flawless.** It plays out its last cards on only 86% of the
  turns where it could (our agents and `ai1`: 100%).
- **Search does not change the pattern.** Over its first 200 matches
  against `ai2`, search wins 38% of hands (the network 34% over all 1,000),
  but it leads, bombs and passes within a point or two of the network. Its
  600 simulated moves per choice refine single choices; they do not teach
  the network to save bombs or to lead long combinations.

What could make these findings wrong:

- **Bombs are counted approximately.** A rank of 4 or more cards, a triple
  completed by a wild card and all four jokers count; straight flushes do
  not.
- **These are associations, not causes.** The study shows how `ai2` plays
  differently, not that playing like it would win; that needs training
  against `ai2` or a change in the network's rewards.
- **Search's sample is smaller.** Its 200 matches give intervals 2 to 3
  times wider than the network's.

### Follow-up: a bigger search budget

Step 6 fixed search at 600 simulated moves per choice. To see whether more
search helps, the same search with 2 and 4 times that budget (1,200 and
2,400; everything else as in step 5) played `ai2` and `ai3`, the bots where
search gained least and most over the network alone in step 6, on the step 6
deals: 500 deals per bot, each played from both sides, so every match pairs
with the same deal at budget 600 and with the network alone
(`benchmark/budget.json`, `sh benchmark/run_budget.sh`). The games ran from
9:11 PM UTC on December 14 to 12:06 PM UTC on December 16, 2026, four
matches at a time. `python3 ml/budget_table.py` writes the table
([results/benchmark/budget.md](../results/benchmark/budget.md),
[results/benchmark/budget-summary.json](../results/benchmark/budget-summary.json));
`python3 ml/followup_check.py budget` rechecks it from the match files
(0 problems). Intervals are 95% Wilson intervals for wins and a bootstrap
over deals for differences. No match ended in an error. All four match files
record the code at commit d8baa07; 24 of their matches (deals 21 to 23 of
each pairing, both sides) played again from a fresh clone of that commit
came out the same, field for field apart from the time taken.

| Bot | Network alone | Budget 600 (step 6) | 1,200 | 2,400 |
| --- | ---: | ---: | ---: | ---: |
| `ai2` | 145/1,000 = 14.5% | 212/1,000 = 21.2% | 192/1,000 = 19.2% | 281/1,000 = 28.1% |
| `ai3` | 781/1,000 = 78.1% | 926/1,000 = 92.6% | 953/1,000 = 95.3% | 976/1,000 = 97.6% |

Differences on the same deals, in points:

| Bot | 1,200 minus 600 | 2,400 minus 600 | 2,400 minus 1,200 | 2,400 minus network alone |
| --- | ---: | ---: | ---: | ---: |
| `ai2` | -2.0 (-5.1 to +1.1) | +6.9 (+3.4 to +10.3) | +8.9 (+5.6 to +12.2) | +13.6 (+10.4 to +16.8) |
| `ai3` | +2.7 (+0.8 to +4.6) | +5.0 (+3.2 to +6.8) | +2.3 (+0.8 to +3.9) | +19.5 (+17.0 to +22.1) |

The first two columns are from the table; the last two use the same
bootstrap (20,000 resamples over deals, seed 1) run separately.

- **Four times the budget helps against both bots.** Against `ai3` each
  doubling adds 2 to 3 points, to 97.6%. Against `ai2`, 2,400 moves win
  28.1%, 6.9 points more than 600, but `ai2` still wins most matches
  (DanZero's published network wins 76.2% against it on the same deals).
- **Against `ai2`, 1,200 moves did no better than 600.** The difference,
  -2.0 points, has an interval that includes zero, so it may be chance. One
  possible cause: at 600, 4 guessed deals did not fit in the budget on 33
  to 38% of searched choices (long hands early on), so the network's choice stood;
  at 1,200 they fit on all but 0.2 to 0.3%, so search now decides those early
  choices too, from about 16 guessed deals on average instead of the 26 at
  2,400. That is a guess; these runs do not test it.
- **Search changes the network's choice more often with more budget**, on
  19% of searched choices at 1,200 and 2,400 against 11% at 600; of the
  searches that completed, the share is 17 to 19% at every budget.
- **Time per move.** The full runs moved between two machines (below), so
  their times are not comparable. To compare them fairly, the first 20 deals
  of each budget against `ai2` were played again in one run, four matches at
  a time on one machine (Xeon at 2.30 GHz, 4 cores) with nothing else
  running (`node benchmark/run.mjs --config benchmark/budget-timing.json
  --out results/benchmark/budget/timing.json`;
  [results/benchmark/budget/timing.md](../results/benchmark/budget/timing.md)).
  A searched choice took 121 ms at 600, 328 ms at 1,200 and 653 ms at 2,400
  on average, and at most 0.5, 1.0 and 1.8 seconds. The time at 600 is low
  partly because 38% of its searches stop after one guessed deal. All 120
  matches came out the same as in the full runs, field for field apart from
  the time taken (`followup_check.py budget` checks this).

What could make these results wrong:

- **The machine changed and restarted during the runs.** The 1,200 runs
  and the first 765 matches of 2,400 against `ai2` ran on a Xeon at 2.10 GHz;
  the rest ran on one at 2.30 GHz after the machine restarted at about 1:00 AM
  UTC on December 16, and it restarted again at about 5:35 AM. `run.mjs
  --resume` kept the finished matches each time (`resumedWith` in the match
  files: 765 for 2,400 against `ai2`, 249 for 2,400 against `ai3`). Results do
  not depend on the machine: the budget counts simulated moves, not time, and
  the timing run reproduced 120 matches exactly. Only the times do. Before
  `--resume` existed, a restart at about 12:15 AM UTC on December 15 stopped
  the 1,200 run against `ai2`, which was then played again from the start.
- **Two bots only.** `ai2` and `ai3` were chosen as the extremes; the other
  seven bots were not played at the bigger budgets.
- **The last check of the 1,200 dip is missing.** Whether searching early
  choices on few guessed deals hurts against `ai2` would need a run at 1,200
  that keeps the 600 rule for those choices.
