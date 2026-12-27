# Reproducing the results

Requirements: Node 22 or newer, Python 3.12 or newer, and for the OpenGuanDan
benchmark Java 8 or newer. Work in an activated environment, since the scripts
call `python3`:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r ml/requirements-lock.txt   # the versions the tables were last rebuilt with
sh benchmark/fetch.sh                     # OpenGuanDan and the bots, for the benchmark only
python3 ml/export_danzero.py              # DanZero's network as JSON, for search on DanZero only
```

## Recheck from the committed files (minutes)

```bash
npm test                                          # rules, agents, benchmark, and recorded games replayed
python -m unittest discover -s tests/python       # training and statistics code
python ml/check_parity.py && python ml/check_parity2.py   # Node and PyTorch give the same scores
sh ml/rebuild_tables.sh && git diff --exit-code results   # the benchmark tables since step 6, from the match files
python ml/step6_check.py                          # step 6, by a separate script

python ml/analysis_deals.py --hands data/expert_selfplay.csv --out .
python ml/analysis_eval.py --results results --out .
python ml/analysis_phase2.py --results results --out .
for p in 3 4 5 6; do python ml/analysis_phase$p.py report --out .; done
```

Each command writes the committed files again; `git status` stays clean.

## Replay the games (hours to days)

The run scripts keep a result that is already there, so on a clone they play
nothing. Make a copy without the results, replay there, and compare:

```bash
bash ml/fresh_copy.sh ../guandan-replay && cd ../guandan-replay
```

Every game is fixed by its seeds, so replayed games come out exactly as
recorded; only their times differ. Training is different: it stops on time in
Phases 1 to 6, and PyTorch does not promise the same rounding from version to
version, so a new run gives a slightly different network. The copy therefore
keeps the published networks unless you ask for `--no-models`.

| Results | Command | Time on 4 cores |
| --- | --- | --- |
| Game logs (A1 to A4) | `node agents/loggen.mjs --hands 10000 --first 500001 --agent expert --out data/expert_selfplay.csv` | minutes |
| Search settings, Phase 1 | `bash ml/tune_search.sh` | hours |
| Final test, H1 to H3 | `bash ml/run_final_eval.sh` | hours |
| Phases 2 to 4, games on fresh deals | `bash ml/run_phase2_confirm.sh`, `run_phase3_confirm.sh`, `run_phase4_confirm.sh` | hours |
| Step 5, hand guessing and search | `bash ml/run_step5.sh` | 5 hours |
| Time per hand of the search settings | `bash ml/time_search.sh`, on an otherwise idle machine | minutes |
| Step 4, whole matches against Hard, Expert and each other | `node agents/matcheval.mjs`, with the `a`, `b`, `first` and `matches` that each file of `results/match/` records | 1 hour |
| Step 8's networks in our own engine | `sh benchmark/run_step8_engine.sh` | 15 minutes |
| OpenGuanDan baseline | `node benchmark/run.mjs` | 3 hours |
| Step 4 on OpenGuanDan | `node benchmark/run.mjs --config benchmark/step4.json --out results/benchmark/step4.json`; for the pilot (`step4-pilot.json`), the same config with `ppo1.json` in place of `ppo2.json` | 1 hour each |
| Seat check, and the budgets' time per move | `node benchmark/run.mjs --config benchmark/seatcheck.json --out results/benchmark/seatcheck.json`, the same with `benchmark/budget-timing.json` and `results/benchmark/budget/timing.json` | 1 hour |
| Fair test, 9 bots | `sh benchmark/run_step6.sh` | 23 hours |
| DanZero, search budgets, seeds, Expert, search on DanZero | `sh benchmark/run_danzero.sh`, `run_budget.sh`, `run_replicate.sh`, `run_expert.sh`, `run_dzsearch.sh`, `run_budget_gate.sh`, `run_training_eval.sh`, `run_step8_eval.sh` | days in all |
| Endgame search 2: tuning, then the matches | `bash ml/tune_search2.sh`, `python ml/tune_search2.py`, `sh benchmark/run_arms.sh benchmark/search2.json results/benchmark/search2` | 2 hours, then 4 |
| Tuned Expert and deep search: tuning, then the matches | `bash ml/tune_deep.sh`, `sh benchmark/run_arms.sh benchmark/tuned.json results/benchmark/tuned`, `sh benchmark/run_arms.sh benchmark/deep.json results/benchmark/deep` | 2 hours, then 5 |
| Refined Expert and refined search: training, then the matches | `bash ml/refine_deep.sh`, `sh benchmark/run_arms.sh benchmark/refined.json results/benchmark/refined`, `sh benchmark/run_arms.sh benchmark/refined-search.json results/benchmark/refined-search` | 4 hours, then 6.5 |
| Refined agents on new deals | `node benchmark/run.mjs --config benchmark/refined-fresh.json --out results/benchmark/refined-fresh/refined-fresh.json` | 25 minutes |
| Expert with the planned tribute return | `sh benchmark/run_arms.sh benchmark/returns.json results/benchmark/returns`, `bash ml/run_returns.sh` | 3 hours |
| Step 5 with the tribute fact | `bash ml/run_tribute_fact.sh` | 1 hour |
| The two-move limit | `node agents/proposal_limit.mjs --k 2 --out results/proposal-limit/k2.json` (then 5 and 0) | 1 hour |

`node fast/reproduce.mjs` replays the opening deals of every tournament result
without a fresh copy.

## Train again (hours to days)

These need `runs/`, which is not committed. Phase 1, then its learning curve:

```bash
python ml/train_dmc.py --run runs/selfplay-v1 --hours 5 --steps 400
python ml/eval_checkpoints.py --run runs/selfplay-v1 --every 50
cp runs/selfplay-v1/learning_curve.csv runs/selfplay-v1/train_log.csv results/   # what analysis_eval.py plots
```

In a copy without models, each phase also needs the network the phase before
chose, copied into `models/` under the name [models/README.md](models/README.md)
gives it (Phase 1's kept checkpoint is `models/selfplay.json`, for example).
The scripts do not make that choice for you.

Phases 2 to 6 are `bash ml/run_phase2.sh` to `run_phase6.sh` (12, 3, 3, 8 and
6.5 hours), in that order, in a fresh copy made with `--no-models`.

Of the whole-match networks, [ml/MATCHES.md](ml/MATCHES.md) gives the commands
behind `dmc.json` and `ppo2.json`, with every setting, and describes the pilot
`ppo1.json` and the two replicates. The settings of the 10-times-longer run
and of the two runs with and without DanZero are in
`results/training/*/config.json`, one key for each option of
`ml/train_ppo.py`.

## What cannot be rechecked

These were not kept:

- the selection matches behind `ppo2.json`;
- the traces of the study of losses to `ai2` (450 MB, remade by
  `benchmark/trace.mjs`);
- the training positions of the four hand-guessing models and of the refined
  Expert's network;
- the files behind some figures of [ml/DEEP.md](ml/DEEP.md): the tuned Expert's
  numbers at each generation but the last (the published ones are generation
  53's), what the weights of the deals are worth and how many more cards they
  place, the misread passes, the fresh matches of the first review, and the
  loss of step 5's model on the tuned Expert's games;
- a review's own counts: how often sampled hands broke the tribute fact and how
  well the hand guesser does on DanZero's games ([ml/SEARCH.md](ml/SEARCH.md)),
  and `ai5`'s results after its repair ([CORRECTIONS.md](CORRECTIONS.md));
- the command of endgame search 2's 72 matches on new deals
  (`results/benchmark/search2/fresh-check.jsonl` has their seeds).

The tuning of the tuned Expert does not replay exactly: its first two rounds
ran on earlier versions of the code, before all its terms existed
([ml/DEEP.md](ml/DEEP.md)). So did the first two training rounds of the refined
Expert's network, which was smaller then.

Result files made before December 25, 2026 record the commit the benchmark ran
at, but not uncommitted files. Some ran before their config or network was
committed:

| Results | Recorded commit | Committed later |
| --- | --- | --- |
| `danzero/` | `281b812` | the DanZero seat |
| `replicate/` | `281b812`, `c9d989d` | `replicate.json`, `ppo12.json`, `ppo13.json` |
| `expert/` | `5d95a24` | `expert.json` |
| `training/` | `26e0e16` | `training-eval.json`, both networks |
| `step8/` | `f335519` | the networks (their sha256 is in `step8/networks.sha256`) |
| `refined-fresh/` | `bf2d298` | `refined-fresh.json` (the file repeats the config) |

A review replayed 13 matches from these and other folders, and every one came
out the same, hand for hand. Newer files also record uncommitted changes, the
sha256 of every network, and the numpy, Java and processor versions.
