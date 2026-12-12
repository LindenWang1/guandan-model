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
| `bots.json` | Where each bot lives and which two client files fill its two seats |
| `driver.py` | Plays the matches of one job file in OpenGuanDan's table, with each seat a separate process |
| `seat.mjs` | One of our agents as a seat |
| `bothost.py` | One competition bot as a seat |
| `wire.mjs` | Converts cards and plays between the competition's message format and our engine |
| `compare.mjs` | The checks of OpenGuanDan against our engine, used by the tests |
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
  and 2 should win about half. A trial run of 200 deals gave 88 wins
  (44.0%, interval 37.3% to 50.9%).
- **Search plays fewer deals.** The search agent takes about 75 seconds a
  match against the expert AI, so it plays 15 seeds (30 matches) per bot
  where the others play 50 (100 matches); its intervals are wider.
