# Guandan Model: Search vs. Self-Play

Can a computer learn to play Guandan (掼蛋) better than a carefully hand-tuned
AI, and what does it cost? This project compares two ways of building a stronger
Guandan player against the four AI levels of the
[Guandan web game](https://github.com/LindenWang1/guandan)
([play it](https://lindenwang1.github.io/guandan/)):

- **Search** thinks ahead in the endgame: once its hand is down to 12 cards, it
  samples possible deals of the cards it cannot see, plays each candidate move
  out to the end of the hand, and switches from Expert's choice only when
  another move does clearly better.
- **Self-play** teaches itself: a neural network plays nearly a million hands
  against copies of itself and learns to predict how each move ends (Deep Monte
  Carlo, the method behind DouZero and DanZero), on a laptop budget.

It also asks how much of a hand is decided by the deal rather than the play.
Every game uses the web game's own rules engine, so the agents follow exactly
the rules people play online.

*SAAS Data Foundations final project · Linden Wang · Fall 2026*

## Results

The results as presented at the SAAS Data Foundations talk on December 8,
2026 are frozen at tag `v1.0-df-final`; see [FROZEN.md](FROZEN.md).

On 500 fresh duplicate deals (1,000 hands per matchup), with the plan
committed before any of these games ([PREREGISTRATION.md](PREREGISTRATION.md)):

| | Matchup | Net levels per hand (95% CI) | Verdict |
| --- | --- | --- | --- |
| H1 | Search vs Expert | +0.37 (+0.29 to +0.45) | Supported |
| H2a | Self-play vs Hard | −1.01 (−1.13 to −0.90) | Not supported |
| H2b | Self-play vs Expert | −2.20 (−2.28 to −2.11) | Supported (does not beat Expert) |
| H3 | Search vs Self-play | +2.39 (+2.31 to +2.47) | Supported |

- **Search beats the game's hand-tuned Expert** by thinking ahead only in the
  endgame, at about 2.5 seconds per hand on one CPU core.
- **Self-play beats Medium but not Hard** after training for 5 hours on
  3 CPU cores (951,300 hands; the kept checkpoint had seen 765,000). It plays
  over a partner who is already winning the trick in 72% of such positions,
  which none of the game's AIs ever does.
- **The deal decides a lot but not most:** the dealt cards alone pick the
  winner 65% of the time (AUC 0.70).

**Phase 2: when should you take over from your partner?** A follow-up,
planned after Phase 1 and exploratory ([PHASE2.md](PHASE2.md)), on 500 more
fresh deals:

- **Taking over pays almost only when it ends your hand.** Played out with
  Expert in 1,720 positions, taking over from a winning partner costs 0.37
  levels per hand on average, but going out at once without a bomb gains 0.43.
- **The self-play network, kept from playing over its partner and trained
  further at a smaller learning rate, gains 0.60 levels per hand against
  Hard** (+0.43 to +0.77, paired by deal), but still loses to Hard (−0.19,
  −0.32 to −0.07). At the original learning rate, more training only made it
  worse, and allowing take-overs near the finish made no difference.
- **Search holds up:** +0.38 against Expert (+0.30 to +0.45). Searching from
  18 cards instead of 12 was not shown to help over 400 tuning deals.

**Phase 3: what made retraining work?** A two-by-two follow-up, also planned
in advance and exploratory ([PHASE3.md](PHASE3.md)), on 500 more fresh deals:

- **The smaller learning rate explains the whole gain:** worth 0.93 levels
  per hand against Hard (+0.85 to +1.01). Training against Hard and Expert
  for 30% of hands did not help (−0.09, −0.16 to −0.02).
- **The best retrained version now plays Hard about evenly:** −0.01 levels
  per hand (−0.14 to +0.11), 0.95 better than the Phase 1 network on the same
  deals, but still −1.53 against Expert. It was chosen in two stages over 800
  deals, and its lead over the Phase 2 version (+0.15, −0.01 to +0.31) is not
  conclusive.
- **Search beats it by 1.78 levels per hand** head to head.

**Phase 4: averaging, step size and precision.** Planned in advance and
exploratory ([PHASE4.md](PHASE4.md)), on 5,000 more fresh deals:

- **Averaging the weights of the gentle run's checkpoints gives a stronger
  version,** 0.15 levels per hand better than the Phase 2 version
  against Hard (+0.10 to +0.20, paired by deal). It still loses narrowly to
  Hard (−0.05, −0.09 to −0.02) and to Expert (−1.54), and search beats it by
  1.93.
- **Every smaller learning rate tried did better.** At 1×10⁻⁵ the network
  beat Hard on the 200 choice deals (+0.37, +0.26 to +0.48), against −0.18
  at 5×10⁻⁵.
- **Its predicted results are calibrated:** regressing how hands ended on
  what it predicted gives a slope of 0.95, where 1 is perfect.

**Phase 5: more seeds, network-guided search and play style.** Planned in
advance and exploratory ([PHASE5.md](PHASE5.md)):

- **The learning-rate effect holds for other training seeds:** +0.90, +0.88
  and +0.91 levels per hand against Hard for seeds 0, 1 and 2, +0.90 over all
  three (+0.83 to +0.96).
- **The network does not make search stronger.** Its proposals changed
  search's move once in about 1,250 decisions and changed nothing measurable
  (−0.00, −0.02 to +0.01); finishing the simulated hands with it instead of
  Expert cost 0.10 levels per hand (−0.17 to −0.04) on 1,000 new deals.
- **Training changed how the network plays, not how much it plays like
  Expert:** on the same 15,271 positions the Phase 4 version passes less and
  bombs more than the Phase 1 network, and agrees with Expert just as often.

**Phase 6: smaller steps, on fresh deals and other seeds.** Planned in advance
and exploratory ([PHASE6.md](PHASE6.md)), on 5,000 more fresh deals:

- **Self-play now beats Hard.** Averaging the weights of the 1×10⁻⁵ run gives
  the strongest version, which beats Hard by 0.43 levels per hand (+0.39 to
  +0.47), 0.51 better than the Phase 4 version on the same deals (+0.46 to
  +0.57). It still loses to Expert (−0.99), and search beats it by 1.26.
- **The gain of 1×10⁻⁵ over 5×10⁻⁵ holds for other training seeds:** +0.56,
  +0.55 and +0.54 levels per hand against Hard for seeds 0, 1 and 2, +0.55
  over all three (+0.48 to +0.62).
- **Smaller still does not help:** halving the rate again, to 5×10⁻⁶, changed
  the score by +0.02 levels per hand over two seeds (−0.06 to +0.10), so the
  gain from smaller steps has levelled off.

**Against the competition's bots.** In whole matches with tribute inside
OpenGuanDan, the open simulator of the national AI Guandan competition,
against the nine rule-based bots that DanZero's code ships, every deal
played from both sides ([benchmark/README.md](benchmark/README.md)):

- **Our agents win most matches:** search 90.6% of 360, Expert 85.4% of
  1,800, the Phase 6 self-play network 79.4% and Hard 77.0% of 1,799 each.
- **One bot, `ai2`, beats all four:** it wins 60% of matches against search
  (95% interval for search's share 26% to 55%) and 77% to 94.5% against the
  others. Three bots lose every match to every agent.

**Step 4: training on whole matches.** An agent trained on whole
competition matches, with tribute and return, by DMC and then PPO as in
DanZero and DanZero+, starting from the Phase 6 network
([ml/MATCHES.md](ml/MATCHES.md)), on 600 fresh matches per pairing:

- **It wins 26.3% of whole matches against Expert** (23.0% to 30.0%),
  16.8 points more than the Phase 6 network on the same deals (+12.3 to
  +21.3), and 92.3% against Hard. Head to head it beats the Phase 6
  network in 77.3% of matches (73.8% to 80.5%).
- **Against the competition's bots it wins 85.7% of 1,799 matches,** against
  79.4% for the Phase 6 network on the same deals, with the largest gains on
  the three hardest bots; `ai2` still beats it (15.0%).
- **Most of the gain came from PPO:** whole-match DMC on its own did not
  improve play against Expert, and three hours of PPO were not clearly
  better than one. All training took 18 core-hours on 4 CPU cores, about
  1/6,000 of DanZero's.

**Step 5: hand guessing and search.** A model that guesses the cards the
other players hold, and a search that plays each candidate move in guessed
deals and finishes the hand with the step 4 network
([ml/SEARCH.md](ml/SEARCH.md)), at about 0.12 seconds per searched move on
one core, on 600 fresh matches per pairing:

- **Search on top beats the network alone in 75.2% of matches** (71.6% to
  78.5%).
- **Against Expert it wins 39.3%** (35.5% to 43.3%), 13.0 points more than
  the network alone on the same deals (+8.2 to +17.7).
- **The learned guesses matter:** guessing the hidden hands uniformly instead
  wins 63.5% against the network, 11.7 points less (+6.8 to +16.7).

**Step 6: the fair test against the competition's bots.** The step 5 search
and the step 4 network alone each played the nine DanZero competition bots
on OpenGuanDan on the same 500 deals per bot, each from both sides (18,000
matches, [benchmark/README.md](benchmark/README.md)):

- **Search wins 88.7% of 8,994 finished matches** (88.3% to 89.1%), the
  network alone 85.4% of 8,992 (85.0% to 85.9%): search adds 3.3 points
  (+2.7 to +3.9), and up to 14.5 points against a single bot (`ai3`).
- **`ai2` is still the strongest bot:** it wins 78.8% of matches against
  search and 85.5% against the network alone. Four bots lose every match,
  or all but one, to both.
- Every number was recomputed from the match files by a separate script,
  and 14 matches that crashed inside the bots' own code (`ai8` and `ai4`)
  count for neither side.

**Follow-ups and the analysis round: how far from DanZero?** On the same
step 6 deals ([benchmark/README.md](benchmark/README.md); every agent on one
table in
[results/benchmark/scorecard.md](results/benchmark/scorecard.md)):

- **DanZero's published network beats our step 6 search in 96.0% of
  matches,** and wins 76.2% against `ai2`, where our search wins 21.2%.
- **Search on top of DanZero's network, rebuilt in our engine, beats DanZero
  in 60.0% of matches,** a test that favours it, since its play-outs use
  DanZero's own policy for the opponents; against `ai2`, where they do not,
  it wins 82.2%, 5.0 points more than DanZero alone on the same deals (+0.8
  to +9.2).
- **Training 10 times as long helps:** in one run of 28,070 iterations, the
  step 4 recipe scores 7.8 points above the mean of the three step 4
  networks on `ai2`, `ai3` and `ai7` pooled (+6.5 to +9.2), judged as
  planned in advance. With no search it now matches the step 6 search there
  (68.8%), and it wins 6.6% against DanZero.
- **Of our agents that played `ai2`, `ai3` and `ai7`, the original endgame
  search over Expert (Search, above) does best,** at 74.5%, and wins 7.4%
  against DanZero. Training on against DanZero and Expert gave no gain. Against
  `ai2`, four times the search budget helped (+6.9 points) but twice the
  budget gave no clear gain.

The full write-up of Phases 1 to 6 is in [REPORT.md](REPORT.md); steps 4
to 6 and the analysis round are in [ml/MATCHES.md](ml/MATCHES.md),
[ml/SEARCH.md](ml/SEARCH.md) and [benchmark/README.md](benchmark/README.md).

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
| `tests/` | Node tests: legal moves only, no peeking at hidden cards, reproducible results, one test per competition rule, our rules checked against OpenGuanDan's recorded play, the fast engine's moves identical to the original's, the whole-match features and training records, hand guessing and search |
| `data/` | Game-log dataset: 10,000 Expert-vs-Expert hands and every play |
| `results/`, `figures/` | Every number and figure in the report |

## Quick Start

Requirements: Node 22 or newer, Python 3.11 or newer.

```bash
npm test                                          # agents play legal moves and never peek
pip install -r ml/requirements.txt
python ml/check_parity.py                         # Node and PyTorch compute the same move scores
node agents/tournament.mjs hard normal --deals 100 # any matchup, with 95% confidence intervals
```

## Reproduce Every Result

Every game is seeded, so each command below gives the same numbers again (the
seed ranges are in [PREREGISTRATION.md](PREREGISTRATION.md)).

```bash
# Deal analyses A1-A4 (data/ already holds the logs; this rebuilds them)
node agents/loggen.mjs --hands 10000 --first 500001 --agent expert --out data/expert_selfplay.csv
python ml/analysis_deals.py --hands data/expert_selfplay.csv --out .

# Search: every setting tried on the tuning deals
bash ml/tune_search.sh

# Self-play: train, then score every 50th checkpoint on the learning-curve deals
python ml/train_dmc.py --run runs/selfplay-v1 --hours 5 --steps 400
python ml/eval_checkpoints.py --run runs/selfplay-v1 --every 50

# Final evaluation, then every table and figure in the report
bash ml/run_final_eval.sh
python ml/analysis_eval.py --results results --out .

# Phase 2: take-over rules, rollouts, retraining and the choice (about 12 hours),
# search timing on an idle machine, then the confirmation on fresh deals
bash ml/run_phase2.sh
bash ml/time_search.sh
bash ml/run_phase2_confirm.sh
python ml/analysis_phase2.py --results results --out .

# Phase 3: the two new retraining runs, the two-by-two and the two-stage choice
# (about 3 hours), then the confirmation on fresh deals
bash ml/run_phase3.sh
bash ml/run_phase3_confirm.sh
python ml/analysis_phase3.py report --out .

# Phase 4: weight averaging and two more learning rates (about 3 hours), then
# the confirmation and calibration on fresh deals
bash ml/run_phase4.sh
bash ml/run_phase4_confirm.sh
python ml/analysis_phase4.py report --out .

# Phase 5: two more seeds, network-guided search and play style (about 8 hours)
bash ml/run_phase5.sh

# Phase 6: the averaged 1e-5 network on fresh deals, then four more runs at
# small learning rates (about 6.5 hours)
bash ml/run_phase6.sh
```

Training speed depends on the machine, so a new run stops at a different
iteration; the trained networks used in the report are `models/selfplay.json`
(Phase 1), `models/selfplay-phase2.json` (Phase 2),
`models/selfplay-phase3.json` (Phase 3), `models/selfplay-phase4.json`
(Phase 4) and `models/selfplay-phase6.json` (Phase 6).

Training on whole matches, from level 2 until a team passes A with the
tribute and the Ace stage as in competition, is described in
[ml/MATCHES.md](ml/MATCHES.md) with the commands to run it. Hand guessing and search on top of it (step 5) are in
[ml/SEARCH.md](ml/SEARCH.md); `bash ml/run_step5.sh` reruns every step 5
result. The fair test against the competition's bots (step 6) is
`sh benchmark/run_step6.sh` (about 23 hours on 4 cores; it carries on where
it stopped), and `python3 ml/step6_check.py` rechecks its table from the
match files.

## License

MIT, like the game. See [LICENSE](LICENSE).
