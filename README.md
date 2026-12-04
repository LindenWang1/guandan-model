# Guandan Model: Search vs. Self-Play

Can a computer learn to play Guandan (掼蛋) better than a carefully hand-tuned
AI, and what does it cost? This project compares two ways of building a stronger
Guandan player against the four AI levels of the
[Guandan web game](https://github.com/LindenWang1/guandan)
([play it](https://lindenwang1.github.io/guandan/)):

- **Search** thinks ahead at every move: it samples possible deals of the cards
  it cannot see, plays each candidate move out to the end of the hand, and keeps
  the move that does best on average.
- **Self-play** teaches itself: a neural network plays hundreds of thousands of
  hands against copies of itself and learns to predict how each move ends (Deep
  Monte Carlo, the method behind DouZero and DanZero), on a laptop budget.

It also asks how much of a hand is decided by the deal rather than the play.
Every game uses the web game's own rules engine, so the agents follow exactly
the rules people play online.

*SAAS Data Foundations final project · Linden Wang · Fall 2026*

## Status

Work in progress. The evaluation plan was committed before any final test game
was played: [PREREGISTRATION.md](PREREGISTRATION.md).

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

## License

MIT, like the game. See [LICENSE](LICENSE).
