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
every match record.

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

DanZero's paper evaluates against four bots it calls Rule One to Rule Four;
its code ships these nine, and which four the paper used is not stated.
OpenGuanDan's repository never contained bots.

The recordings in `fixtures/` are OpenGuanDan's output, not its code: deals,
action lists and events of seeded random matches, made with
`capture.py` (below).

## Files

| File | What it does |
| --- | --- |
| `fetch.sh` | Downloads the two projects at their pinned commits |
| `run.mjs` | The one command: builds the match list from a config, runs it over several processes, writes results and the table |
| `baseline.json` | The step 2 baseline: our four strongest agents against each bot, and a seat check |
| `step4.json` | Step 4: the whole-match agent `models/match/ppo2.json` against each bot on the baseline's deals, so each result pairs deal by deal with the baseline (`ml/compare.py benchmark`) |
| `step6-search.json`, `step6-network.json` | Step 6, the fair test: the step 5 search and the step 4 network alone against each bot, 500 deals each played from both sides, on the same seeds, so every deal pairs between the two |
| `run_step6.sh` | Runs step 6 one agent and bot at a time into `results/benchmark/step6/`, carries on after a stop, then writes the table (`ml/step6_table.py`) |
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
