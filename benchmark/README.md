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

No weights or files from these projects are in this repository, but one file
is a translation of outside code. `fetch.sh` downloads them into `.cache/benchmark` (ignored by git) and
checks the commit. `agents/danzero.mjs` is a port to Node of what
DanZero's client computes (its state and action encoding and its fixed
tribute and return rules), translated function by function to match it
decision for decision. The same functions are published under the Apache
License 2.0 in guandan_mcc (`rl-frame/actor_ppo/` and `rl-frame/wintest/my/`, at the commit
below), whose license and notice are in
[THIRD_PARTY.md](../THIRD_PARTY.md); and `fixtures/danzero-back.json` records the client's choices on
random hands: its output, not its code.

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
| `dzsearch.json` | Analysis round: search on DanZero's network against DanZero (with a control that never searches) and against `ai2`, on the step 6 seeds |
| `run_dzsearch.sh` | Runs `dzsearch.json` one pairing at a time into `results/benchmark/dzsearch/`, carries on after a stop |
| `dzserver.py` | DanZero's network in numpy as a server for the search, over two named pipes |
| `dzparity.mjs` | Checks the Node port of DanZero against the client on traces from `bothost.py` |
| `dzback_cases.py` | Records the client's tribute and return choices on random hands into `fixtures/danzero-back.json` |
| `budget.json` | Follow-up: search with 2 and 4 times its budget (1,200 and 2,400 simulated moves) against `ai2` and `ai3`, on the step 6 seeds |
| `run_budget.sh` | Runs `budget.json` into `results/benchmark/budget/`, then writes the table (`ml/budget_table.py`) |
| `budget-timing.json` | Follow-up: the first 20 deals of each budget against `ai2` again, in one run on one machine, to compare the time per move fairly |
| `budget-gate.json` | Analysis round: search at 1,200 simulated moves that keeps budget 600's rule for which choices to search, against `ai2` |
| `run_budget_gate.sh` | Runs `budget-gate.json` into `results/benchmark/budget/` |
| `expert.json` | Analysis round: the web game's Expert AI against DanZero and all nine bots, and the step 2 endgame search over Expert against DanZero, `ai2`, `ai3` and `ai7`, on the step 6 seeds |
| `run_expert.sh` | Runs `expert.json` one pairing at a time into `results/benchmark/expert/`, carries on after a stop |
| `training-eval.json` | Analysis round, step 6: the final networks of the opponent-pool run and its self-play control against DanZero, `ai2`, `ai3` and `ai7`, on the step 6 seeds |
| `run_training_eval.sh` | Runs `training-eval.json` one pairing at a time into `results/benchmark/training/`, carries on after a stop |
| `step6-preregistration.md`, `step8-preregistration.md` | The analysis round's steps 6 and 8 as fixed before their runs: what is scored, the primary outcome and the decision rule |
| `step8-eval.json` | Analysis round, step 8: three networks of the step 4 recipe run 10 times as long against DanZero, `ai2`, `ai3` and `ai7`, and the two step 4 replicates against DanZero, on the step 6 seeds |
| `run_step8_eval.sh` | Copies step 8's three networks from the run, checks and records their sha256, and runs `step8-eval.json` one pairing at a time into `results/benchmark/step8/`, carries on after a stop. Without the training run, which is not committed, it checks and scores the committed copies |
| `run_step8_engine.sh` | Step 8 in our own engine: two of its networks against Expert and the final one against `ppo2.json`, on step 4's test deals, into `results/match/step8/` |
| `replicate.json` | Follow-up to step 4: the networks of two more training runs of the step 4 recipe against each bot, on the step 6 seeds |
| `search2.json`, `returns.json` | December 25, 2026: endgame search 2, and Expert with the planned tribute return, against `ai2`, `ai3`, `ai7` and DanZero on 250 step 6 deals (`search2-preregistration.md`) |
| `search10x.json` | Planned but not played: step 5's search on the 10-times network (`search10x-preregistration.md`) |
| `run_arms.sh` | Plays every pairing of a config that names its pairings (`returns.json`, `search2.json`, `search10x.json`, `tuned.json`, `deep.json`, `refined.json`, `refined-search.json`), one file each, carries on after a stop |
| `refined-fresh.json` | A later check of the refined agents against DanZero on new deals |
| `tuned.json`, `deep.json`, `refined.json`, `refined-search.json` | December 25 and 26, 2026: the four agents of [ml/DEEP.md](../ml/DEEP.md) against DanZero, `ai2`, `ai3` and `ai7` on the step 6 deals (`deep-preregistration.md`, `refined-preregistration.md`) |
| `seeds-preregistration.md`, `topk-preregistration.md` | Plans for two more seeds of the 10-times run and for five proposed moves instead of two; both stopped before they could be scored |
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
choices of the web game's practice mode (`defaultTributeChoice` and
`defaultReturnChoice` in `rules/competition.mjs`). *Added December 25, 2026:*
the web game's online bots choose better, handing back the card that hurts the
hand's plan least. Every Expert and endgame search result up to that date used
the weakest card, so those agents were somewhat handicapped here;
`expert-planned` and `search:returns=planned` play the online bots' rule.
On 250 of the step 6 deals (planned in
[search2-preregistration.md](search2-preregistration.md), `returns.json`),
planning the return is worth 6.9 points to Expert on `ai2`, `ai3` and `ai7`
(+4.6 to +9.3, 71.5% against 64.6%, 1,500 matches each): 34.4% against 23.0%
on `ai2`, 88.0% against 79.8% on `ai3`, 92.2% against 91.0% on `ai7`, and 7.0%
against 3.4% on DanZero. The tables below keep the weaker Expert, as scored.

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

### DanZero's network in our engine (`agents/danzero.mjs`)

To put search on top of DanZero, its network has to choose moves inside
our engine, where the play-outs run. `agents/danzero.mjs` is a port of
DanZero's client to Node: it builds the same 513 numbers for the state and
54 for each action from a game in our engine, lists the same legal actions
and computes the same network. The weights come from the checkpoint through
`ml/export_danzero.py`, which uses the host's safe loader and writes them as
JSON to `.cache/benchmark/danzero-net.json`. DanZero+'s repository has no
license file, so the export stays in the cache, which git ignores, and is
never committed.

- **The state:** the client's encoding, one for one: the hand, the wild
  cards (`proc_universal`), the unseen cards, the last play and the
  partner's last play, the cards each other player has played, each
  player's remaining cards and the three levels. Its play history is
  kept as the client keeps it, including the `[-1]` it records for a
  player who has finished, so games carry an explicit log of every play
  (`dzEvents`) instead of rebuilding it from the cards played, which is
  ambiguous once a player is out.
- **The actions:** OpenGuanDan lists every choice of cards for a move, so
  the same pattern can appear several times with different suits or wild
  cards. `legalActions` lists them the same way and, where one set of cards
  can be read as two moves, keeps the reading OpenGuanDan lists first.
- **Tribute and the return:** the client's fixed rules (`tributeIndex`,
  `backIndex`, a port of `combine_handcards` and `back_action`), including
  the random draw the client makes in some returns.

`benchmark/dzparity.mjs` checks the port against the client itself.
`bothost.py` writes every message and every decision of the client to a
trace when `BOTHOST_TRACE` names a directory (it plays the same matches
with and without it). Over 6 matches, 24 trace files and all 3,304 of
DanZero's play decisions:

- the state the port builds from the seat's messages equals the client's
  every time;
- the network's values agree to within 0.000006, and the choice is the
  same every time;
- our engine's legal actions hold exactly the platform's card sets at every
  decision, and the network's choice over them is the client's cards;
- all 37 tribute choices agree, and so does every return where the client
  does not draw at random.

`tests/danzero.test.mjs` checks the encoding, the play log, the legal
actions and the tribute and return rules without a trace: on 500 hands
recorded from the client, with its random draw fixed to the first or the
last card (`benchmark/dzback_cases.py`, `fixtures/danzero-back.json`), the
port pays and returns the same cards.

The seat `danzero-port` plays the port from the table's messages. The seat
`dzsearch:<options>` adds the search of `agents/dzsearch.mjs`: at a play
choice with 20 cards or fewer in hand, it takes DanZero's top 2 actions and
passing, plays each to the end of the hand with DanZero's network in all
four seats on 16 deals of the hidden cards guessed by the step 5 model,
and keeps DanZero's pick unless another candidate is ahead by more than
one standard error of the paired difference, as step 5 does. When search
keeps DanZero's cards, the seat sends the index DanZero itself would have
chosen, so that decision is DanZero's move exactly. The search runs the
network for all play-outs of a decision together, in batches, in a
separate numpy process (`dzserver.py`), since the network runs about 40
times faster in numpy than in Node. On 6 deals in our engine played by the
Expert AI, a searched choice took 303 ms on average, 65% of it in the
network; the 20-card limit was set from this timing, before any scored
match, to keep a match inside the run's time limit.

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
  our agent at seats 0 and 2, then at seats 1 and 3. The table draws only
  the shuffles and the first leader from its seed, so with the same seed hand
  n is dealt the same, seat by seat, whatever was played before it; hands
  differ only through the levels and the tribute. So the teams swap cards and
  seats. Every pairing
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
  to all four agents. `ai5` is broken in its published code: `active.py` line
  97 raises an error on every lead with a choice, `action.py` catches it, and
  the bot plays the first move listed (434 of 434 leads watched). Danzero_plus
  ships the same line, so DanZero's paper most likely met the same bug. With
  the line repaired in a scratch copy it won 49 of 157 hands against Hard,
  where it had won 1 of 91, and still lost all 16 matches. The bots are run as
  published. `ai1` and `ai4` give nearly the same results.
- **Search was our strongest agent** at this step, then Expert. Search is the only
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

- **Search beats the network alone against four of the five bots with room to
  gain.** The gain is clear against `ai2`, `ai3`, `ai4` and `ai7`, and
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

- **DanZero is much stronger than our agents of that step** (December 14; the last section has later ones that beat it). It beats the nine bots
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
  up to 100%; and DanZero+'s copies of the bots carry small fixes. The rules
  may differ too: the platform's document says a match is won only by finishing
  first and second at A, sends a side back to 2 after two failures, and calls 50
  resets a draw, where OpenGuanDan also accepts first and third, waits for the
  fourth failure and names a winner. The last hand was won first and third
  in 20% of our DanZero matches against `ai2` and in 11% against `ai1` and
  `ai4`. DanZero's
  own training code accepts that too, so which rule the platform applies is not
  known. Any of
  these could account for the difference.
- **`ai1` and `ai4` are nearly the same program.** They carry the same
  author's header, and their `action.py` files differ mostly in logging and
  comments. In step 6, the network's matches against them came out the same,
  every hand included, on 899 of 1,000 matches (search: 911); no other two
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
result is not a lucky seed. Seeds do differ, though: on `ai2`, `ai3` and
`ai7` pooled the three score 60.1%, 60.1% and 62.6%. All three lose to `ai2`
most of the time.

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
- **The last check of the 1,200 dip was made later.** Whether searching
  early choices on few guessed deals hurts against `ai2` needed a run at
  1,200 that keeps the 600 rule for those choices; the analysis round ran it
  (below): the extra moves alone gave no clear gain.

## The analysis round after step 6

A review of steps 1 to 6 (December 22, 2026) asked what separates our agents
from DanZero and from `ai2`, and ranked the follow-ups below. Every run uses
the step 6 deals (config seed 20261212; 500 deals, each played from both
sides), except that search on DanZero's network played 250 of them against
`ai2` and in its control, so every match pairs with the same deal in step 6
and the DanZero follow-up. Each result was rechecked against its match
files and the code behind it before it was written down. Intervals are 95%
Wilson intervals for a win rate against one opponent and a bootstrap over
deals (20,000 resamples) for pooled win rates and for differences.

[results/benchmark/scorecard.md](../results/benchmark/scorecard.md)
(`python3 ml/scorecard.py`) puts every agent on one table: head to head
against DanZero; the hard bots, `ai2`, `ai3` and `ai7` pooled with equal
weight, the three bots that beat our search and networks most often; each
hard bot
alone; `ai1` and `ai4` together, since they are nearly the same program; and
all nine bots. The last table gives every agent's difference from the step 6
search, paired by deal.

### Expert and the endgame search over Expert

The web game's Expert AI, and the step 2 baseline's search (an endgame
search that plays out guessed deals with Expert, at 12 cards or fewer),
played on OpenGuanDan at full size (`benchmark/expert.json`,
`sh benchmark/run_expert.sh`): Expert against DanZero and all nine bots, the
endgame search against DanZero, `ai2`, `ai3` and `ai7`, 1,000 matches per
pairing, from December 22 to 24, 2026.

| Agent | vs DanZero | Hard bots | `ai2` | `ai3` | `ai7` | All nine bots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Endgame search over Expert | 7.4% | 74.5% | 33.5% | 93.9% | 96.1% | |
| Expert | 3.9% | 65.0% | 23.4% | 80.9% | 90.7% | 86.0% |
| Step 6 search (budget 600) | 4.0% | 68.5% | 21.2% | 92.6% | 91.7% | 88.7% |
| Network alone (step 4) | 2.2% | 60.1% | 14.5% | 78.1% | 87.6% | 85.4% |

- **The endgame search over Expert was the best of our agents that played
  all three hard bots, until "Endgame search 2" (below):** 74.5% (73.5 to 75.5), 6.0 points above the step 6
  search (+4.5 to +7.5) and 9.5 above Expert (+8.0 to +11.1). Against `ai2`
  it wins 33.5%, 12.3 points above the step 6 search (+8.6 to +15.9) and 5.4
  above the budget 2,400 search (+1.5 to +9.2). Against DanZero it wins 7.4%
  (5.9 to 9.2), 3.4 points above the step 6 search (+1.4 to +5.4). The budget
  2,400 search, run only on `ai2` and `ai3`, is behind it on `ai2` and ahead
  on `ai3` (+3.7, +2.1 to +5.4).
- **Expert alone is not stronger than our search.** It scores 2.7 points
  below the step 6 search over all nine bots and level with the network
  alone (+0.5, -0.2 to +1.3). It scores higher than the step 6 search only on
  `ai2` (+2.2, -1.1 to +5.6, no clear difference), is level against DanZero
  (-0.1) and on `ai7`, and is far behind on `ai3` (-11.7).
- **The search adds most on `ai3`, where Expert trails our search most:**
  +13.0 points over Expert there (+10.4 to +15.6), +10.1 on `ai2`, +5.4 on
  `ai7` and +3.5 against DanZero.
- **Against `ai2` and DanZero alike, the endgame search wins about 7 more
  hands in 100 than the step 6 search** (43.6% against 36.7% of hands with
  `ai2`, 30.5% against 23.5% with DanZero); it shows as a smaller gain in matches won
  against DanZero only because so few matches are won there.

What could make these results wrong:

- **Expert against DanZero ran first while trace-only code was in place**
  in the working copy. It was played again on clean code, and all 1,000
  matches came out the same; the file here is the clean run. The first 4
  matches of the endgame search against DanZero could have run with the same
  code; played again, they came out the same.
- **Two runs were resumed** with `--resume` after a stop, keeping every
  saved match (`resumedWith`): the endgame search against `ai2` after a
  machine restart (633 matches) and Expert against `ai1` after a pause (55).
- **Three matches are left out:** the `ai8` bot crashed in them, as in step 6.
- **The config was not yet committed when the runs started;** the match
  files record commit `5d95a24`, and the code they run did not change.

### Search on DanZero's network

DanZero's published network, rebuilt in our engine (`agents/danzero.mjs`,
above), with search on top (`agents/dzsearch.mjs`): 16 guessed deals per
searched choice from the step 5 hand-guessing model, DanZero's top 2 actions
plus passing, z = 1 as in step 5, with 20 cards or fewer in hand; every play-out
seat plays DanZero's network (`benchmark/dzsearch.json`,
`sh benchmark/run_dzsearch.sh`, December 23 to 24, 2026).

| Pairing | Wins | Paired difference, points |
| --- | ---: | ---: |
| Search off (the control) vs DanZero, 250 deals | 247/500 = 49.4% (45.0 to 53.8) | |
| Search vs DanZero, 500 deals | 600/1,000 = 60.0% (56.9 to 63.0) | +10.4 over the control on its 250 deals (+5.6 to +15.2) |
| Search vs `ai2`, 250 deals | 411/500 = 82.2% (78.6 to 85.3) | +5.0 over DanZero alone (+0.8 to +9.2) |

- **Search on DanZero's network beats DanZero** in 60.0% of matches, and
  beats `ai2` more often than DanZero does (not clear once all comparisons are
  counted). Until December 25 it was the strongest agent tested here, though
  only with DanZero's own network under it.
- **Against DanZero its play-outs copy the opponent's policy exactly**
  (DanZero plays its highest-valued action), though not its cards, which are
  guessed. Against `ai2` they do not, so that is the fairer test of the
  search; its gain there is about half the gain against DanZero, and the two
  intervals overlap. Against `ai2` the baseline is OpenGuanDan's DanZero bot,
  standing in for the control, which matched our port on all 3,304 checked
  decisions.
- **The gain comes mostly from bigger swings in levels**, not more hands
  won: 49.6% of hands against DanZero, as for the control (49.7%), but +0.14
  net levels per hand against -0.02; with `ai2`, 61.4% against 60.7% of
  hands (+0.68 against +0.56 net levels per hand).
- **It is slow:** about 0.3 to 0.4 seconds per decision against about 0.01
  for DanZero alone, on a machine shared with other runs; it searches 64% of
  choices.
- **No leak of hidden cards:** a test (`tests/dzsearch.test.mjs`) rebuilds
  positions with other guesses of the hidden hands and finds the same choice
  and the same network inputs every time.
- OpenGuanDan's paper ([arXiv 2602.00676](https://arxiv.org/abs/2602.00676))
  reports about 62% against DanZero for its GS2, a gain
  of comparable size from a different method and setup.

### Training against DanZero and Expert

Can more training against strong opponents close the gap? The step 4
network trained on for 2,807 more PPO iterations under OpenGuanDan's rules,
once with half its matches against DanZero and Expert (Expert standing in
for `ai2`, which cannot run in our engine) and once against itself only, from
code frozen at `26e0e16`, with the scoring fixed before any match was
scored, 11 minutes after the opponent-pool run started
([step6-preregistration.md](step6-preregistration.md);
`benchmark/training-eval.json`, `sh benchmark/run_training_eval.sh`). Each
network is its run's final one.

| Network | DanZero | `ai2` | `ai3` | `ai7` |
| --- | ---: | ---: | ---: | ---: |
| Trained against DanZero and Expert | 2.2% | 16.7% | 73.5% | 87.9% |
| Trained against itself (control) | 3.1% | 16.1% | 79.1% | 88.6% |
| Step 4 network | 2.2% | 14.5% | 78.1% | 87.6% |

- **The opponent pool gets no credit** (and neither run could play a move
  outside the DMC network's two best, a limit found later: ml/MATCHES.md, "The
  two-move limit")**:** on `ai2`, `ai3` and `ai7` pooled it
  scores 1.9 points below the control (-3.7 to -0.1), all of it on `ai3`
  (-5.6). Against DanZero it gained nothing, though it played 5,526 training
  matches against it. Both runs' settings and training logs are in
  `results/training/ppo-dz/` and `results/training/ppo-dz-control/`.
- **Neither run is clearly better than the step 4 network:** the control is
  +1.2 points (-0.5 to +2.9), a comparison confounded by the change of rules
  from official to OpenGuanDan's.
- With one run per arm, and two seeds of the step 4 recipe already about 2.5
  points apart, this says this pool run scored lower, not that a pool must.
  The pool run also learned from about 28% fewer choices, since its
  opponents' choices are not learned from.

### Budget 1,200 with budget 600's choice rule

The budget follow-up above left one question: is budget 1,200's shortfall
against `ai2` from the extra moves, or from searching the early choices of a
hand? `benchmark/budget-gate.json` (`sh benchmark/run_budget_gate.sh`,
December 24, 2026) plays budget 1,200 with budget 600's first-deal rule
(`gate=600`): the network's pick stands where 4 guessed deals would cost more
than 600 moves.

- **It wins 230 of 1,000 against `ai2`, 23.0% (20.5 to 25.7):** +1.8 points
  over budget 600 (-1.5 to +5.0, no clear difference), +3.8 over plain
  1,200 (+0.6 to +7.0, not clear once all comparisons are counted), -5.1 against 2,400 (-8.5 to -1.7) and +8.5 over the
  network alone (+5.4 to +11.6).
- **So the extra moves on the choices budget 600 already searches gave no
  clear gain;** they changed the pick on 10.5% of searched choices, against
  10.8% at 600 and 19.3% at plain 1,200. Plain 1,200's shortfall most likely
  came from also searching early choices with only a few guessed deals each;
  budget 2,400 searches them too, with more deals, and scores best. One run
  against one bot, so this is suggestive, not established.
- The searched choices are close to budget 600's (37.7% stopped by the
  first-deal rule, against 37.9%), though not exactly the same.

### Training 10 times as long

Did the step 4 network stop short of DanZero and the stronger bots because
it trained too briefly? The step 4 PPO recipe behind `ppo2.json`
([ml/MATCHES.md](../ml/MATCHES.md)) ran again for 28,070 iterations, 10
times the step 4 run's 2,807, with seed 70, from code frozen at `f335519`,
with the scoring fixed before the run started
([step8-preregistration.md](step8-preregistration.md)). It ran once, from
December 24 to 25, 2026, for 26.25 hours, with no restart; its settings and
training log are in `results/training/ppo-10x/`. Three of its networks,
fixed in advance with no checkpoint selection, played the step 6 deals: the
final one (`models/match/ppo-10x.json`), iteration 14,030 and iteration
2,000 (`benchmark/step8-eval.json`, `sh benchmark/run_step8_eval.sh`,
1,000 matches per pairing). They are compared with the three step 4
networks of the same recipe: `ppo2.json` and the replicates `ppo12.json`
and `ppo13.json`. `python3 ml/step8_analysis.py` computes every comparison
([results/benchmark/step8-summary.json](../results/benchmark/step8-summary.json)).

| Network | vs DanZero | Hard bots | `ai2` | `ai3` | `ai7` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final (iteration 28,070) | 6.6% | 68.8% | 24.5% | 88.1% | 93.7% |
| Iteration 14,030 | 5.8% | 66.0% | 22.7% | 83.2% | 92.0% |
| Iteration 2,000 | 2.5% | 60.8% | 14.7% | 79.8% | 88.0% |
| `ppo13.json` (step 4 replicate) | 3.9% | 62.6% | 18.5% | 80.0% | 89.4% |
| `ppo12.json` (step 4 replicate) | 2.3% | 60.1% | 14.2% | 79.0% | 87.2% |
| `ppo2.json` (step 4) | 2.2% | 60.1% | 14.5% | 78.1% | 87.6% |

- **Training longer helps, by the rule fixed in advance.** On `ai2`, `ai3`
  and `ai7` pooled, the final network scores 7.8 points above the mean of
  the three step 4 networks, paired by deal (+6.5 to +9.2), over all 1,500
  deals, and above each of the three. Per bot the gain is +8.8 on `ai2`
  (+6.2 to +11.4), +9.1 on `ai3` (+6.7 to +11.4) and +5.6 on `ai7` (+3.8 to
  +7.5). Against DanZero it is +3.8 (+2.3 to +5.4), but the final network
  still loses 93.4% of its matches there.
- **An unusual start does not explain it.** At iteration 2,000, the length of
  `ppo2.json`'s training, the run is level with the step 4 networks (-0.1,
  -1.5 to +1.3), and the final network is 7.9 points above it (+6.3 to
  +9.6). With one long run, how much a different seed would gain is not
  known.
- **It had probably not levelled off.** Iteration 14,030 is 5.1 points above
  iteration 2,000 (+3.5 to +6.8), and the final network 2.8 above iteration
  14,030 (+1.2 to +4.4, a comparison added after the run). Single
  checkpoints of a run can differ by a few points.
- **With no search, it shows no clear difference from the step 6 search**
  (search at budget 600 on `ppo2.json`) on the hard bots pooled (+0.3, -1.4 to
  +1.9), scores higher against DanZero (+2.6, +0.7 to +4.6, not clear once
  all comparisons are counted together, in [claims.md](../results/benchmark/claims.md)) and behind on `ai3` (-4.5, -7.0 to
  -2.0); on `ai2` (+3.3, -0.2 to +6.8) and `ai7` (+2.0, -0.3 to +4.3) there is
  no clear difference. The endgame search over Expert was then still clearly the
  best of our agents on the hard bots (its successor, "Endgame search 2", is
  below), 5.7 points above the final network
  (+4.2 to +7.2), but not clearly ahead of it against DanZero (+0.8, -1.3 to
  +3.0).
- **In our own engine the gain looks larger.** On step 4's 600 test matches
  against Expert (`sh benchmark/run_step8_engine.sh`), the final network
  wins 49.3% (45.3% to 53.3%), against 26.3% for `ppo2.json` and 29.7% and
  29.8% for the replicates, and iteration 2,000 wins 32.2%. Head to head it
  beats `ppo2.json` in 70.3% of matches (66.6% to 73.8%), where the
  replicates won 53.7% and 58.2%. That gain, 20.7 points over the mean of
  the step 4 networks against Expert, is about 2.6 times the 7.8 on
  OpenGuanDan; training and this test share our engine and rules, so it
  overstates the general gain. Part of the ratio is only the
  scale: points shrink near 0% and 100%. In Elo the gains are about 154
  against Expert and 96 to 121 on the three bots.
- **Training made its play more decided:** the policy's entropy fell from
  0.58 at the start to 0.11 at the end. Its self-play matches stayed even,
  as they must with the same network on both sides: 4.0 of each
  iteration's 8 won by the first team, on average.

What could make these results wrong:

- **One long run, and one checkpoint of it.** A second seed would take
  another day or so of the machine.
- **The rules differ between training and test:** the run trains under the
  official rules and is scored under OpenGuanDan's, as the step 4 networks
  were.
- **The comparison is not of equal training:** the final network has 14
  times the training of `ppo2.json` (iteration 2,000 of its run) and 10
  times that of `ppo12.json` and `ppo13.json` (iteration 2,800 of theirs).
  Those three were each the best of their run's checkpoints against Expert,
  a small advantage to them.
- **Iterations 2,000 and 14,030 were scored while the run went on,** not
  after it as `run_step8_eval.sh` lists them. The networks played are byte
  copies of the checkpoints fixed in advance (`networks.sha256`), every match
  file records commit `f335519`, and the run never stopped, so this changed
  nothing.
- **No match ended in an error or without a winner** in any of the 14
  pairings; a handful of plays (at most 2 in 1,000 matches) were read as
  OpenGuanDan's other reading of the same cards, as in earlier runs.

### Endgame search 2

*December 25, 2026.* The endgame search over Expert was still the best agent
here that does not use DanZero's network, and the review found three things
that held it back: it dealt the hidden cards by shuffling, it switched from
Expert's move only at a large lead, and it handed back the weakest tribute card. The new version deals them
with step 5's hand-guessing model, switches at a lead of one standard error and
searches from 20 cards instead of 12. These were tuned against Expert on 400
single hands ([results/tuning/search2/summary.md](../results/tuning/search2/summary.md)).
It also keeps to the tribute fact and plans its tribute return, which single
hands cannot tune, since they have no tribute;
the plan, with the rule that chose the settings, was committed before any
match here ([search2-preregistration.md](search2-preregistration.md)).

500 matches per opponent, on the first 250 step 6 deals, against the published
endgame search on the same deals:

| Opponent | Endgame search 2 | Published search, same deals | Difference, points |
| --- | --- | --- | --- |
| `ai2`, `ai3` and `ai7`, the planned main comparison | 84.4% | 75.5% | +8.9 (+6.9 to +10.9) |
| `ai2` | 286 of 500 = 57.2% (52.8 to 61.5) | 35.8% | +21.4 (+16.0 to +26.8) |
| `ai3` | 489 of 500 = 97.8% (96.1 to 98.8) | 94.6% | +3.2 (+1.0 to +5.4), not clear on its own |
| `ai7` | 491 of 500 = 98.2% (96.6 to 99.1) | 96.2% | +2.0 (0.0 to +4.2), not clear on its own |
| DanZero | 131 of 500 = 26.2% (22.5 to 30.2) | 7.4% | +18.8 (+14.8 to +22.8) |

"Not clear" means that the difference could be chance once all the comparisons
made on these deals are counted together, even if its own interval is above 0
([claims.md](../results/benchmark/claims.md)).

The main comparison is a gain by the rule fixed in advance. It was the first agent
here without DanZero's network to beat `ai2`, the strongest rule-based bot (the next section has much stronger ones). DanZero
itself wins 91.9% on the three bots on these deals, 7.5 points more. Against Expert
with the planned return, the search alone adds 12.9 points (+10.7 to +15.1) on the
three bots and 19.2 on DanZero (+15.0 to +23.4).

What this does not say: which of the changes matters on these opponents. The
tuning run points to the guessed hands, and Expert's own gain from the
planned return is above ("Our agents as seats"). It costs more than the
published search: about 2.5 times the time in the tuning runs. (The
recorded match times do not show this, since the older matches ran on a slower
engine.)

A reviewer who took no part in the work looked for a leak or an unfair setup
and found none: changing the random fill of the hidden hands in the seat
changed no match, DanZero ran from the same files as before without an error,
and replayed matches came out the same. On 36 deals from seeds never used (20262002 to 20263115), the
new search won 19 of 72 matches against DanZero (26.4%, 17.6 to 37.6;
`results/benchmark/search2/fresh-check.jsonl`).

### The agents that beat DanZero

*December 25 and 26, 2026.* Four agents grown from the web game's Expert, none of which uses DanZero's network, games or code; how they work and
were made is in [ml/DEEP.md](../ml/DEEP.md). Each pair was played by a plan committed before its first match
([deep-preregistration.md](deep-preregistration.md), [refined-preregistration.md](refined-preregistration.md)). Win rates on the step 6 deals, both sides:

| Agent | DanZero | `ai2` | `ai3` | `ai7` | Hard bots |
| --- | --- | --- | --- | --- | --- |
| Refined search | 95.2% (93.2 to 97.0) | 99.6% | 100.0% | 100.0% | 99.9% (99.6 to 100.0) |
| Deep search | 87.0% (84.0 to 89.8) | 95.6% | 100.0% | 100.0% | 98.5% (97.6 to 99.3) |
| Refined Expert, no search | 84.2% (82.0 to 86.4) | 95.4% | 99.7% | 100.0% | 98.4% (97.9 to 98.8) |
| Tuned Expert, no search and no network | 61.6% (58.8 to 64.3) | 85.4% | 97.6% | 99.7% | 94.2% (93.4 to 95.0) |
| DanZero | (itself) | 76.2% | 99.3% | 99.4% | 91.6% (90.8 to 92.5) |

The search agents played 500 matches against DanZero and 250 against each bot, the others 1,000 against each. The plans' outcomes:

- **Deep search beats DanZero:** 435 of 500 matches. So does **the tuned Expert:** 616 of 1,000.
- **Deep search is stronger on the hard bots:** +6.5 (+4.7 to +8.4) points, paired by deal.
- **The refined Expert beats DanZero:** 842 of 1,000 matches, and **the network helps:** +22.6 (+19.1 to +26.1) points more than the tuned Expert.
- **Refined search minus deep search against DanZero:** +8.2 (+4.8 to +11.6) points.

The three outcomes in the last two points were tested together, with Holm's correction; those of the first plan were each tested on their own. Intervals
against DanZero are over deals, as planned. [claims.md](../results/benchmark/claims.md) has every comparison.

What this does not say: that they would beat strong people, or a later program than the published DanZero. Thinking time is not equal
either: on these processor cores refined search took 67 seconds a match of its own time against DanZero and deep search 53, the refined and
tuned Experts about one, DanZero 1 to 3.

Two automated reviews, separate from the work itself, each checked a pair of these agents before the results were written up. They found no
way for an agent to see hidden cards (over 145,000 random re-deals of the other hands changed no choice of the refined agents), nothing of
DanZero's in the training, and DanZero running as before. The first also played fresh matches on other deals, whose files were not kept: the
tuned Expert won 55 of 80 against DanZero, deep search 8 of 8.
After the planned matches the refined agents played DanZero on deals no agent had seen ([refined-fresh.md](../results/benchmark/refined-fresh/refined-fresh.md)):
the refined Expert won 351 of 400 (87.8%, 84.2 to 90.6), refined search 56 of 60 (93.3%, 84.1 to 97.4).
