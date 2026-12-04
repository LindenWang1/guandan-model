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
- **Self-play beats Medium but not Hard** after 951,300 hands in 5 hours on
  3 CPU cores. It plays over a partner who is already winning the trick in 72%
  of such positions, which none of the game's AIs ever does.
- **The deal decides a lot but not most:** the dealt cards alone pick the
  winner 65% of the time (AUC 0.70).

The full write-up, with every setting tried and every figure, is in
[REPORT.md](REPORT.md).

## Layout

| Folder | Contents |
| --- | --- |
| `game/` | Pinned, hash-checked copy of the web game's rules engine and built-in AI (v3.5.1) |
| `agents/` | The search agent, the self-play agent, the tournament and the data generators (Node) |
| `ml/` | Training, analysis and figure scripts (Python) |
| `tests/` | Node tests: legal moves only, no peeking at hidden cards, reproducible results |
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
```

Training speed depends on the machine, so a new run stops at a different
iteration; the trained network used in the report is `models/selfplay.json`.

## License

MIT, like the game. See [LICENSE](LICENSE).
