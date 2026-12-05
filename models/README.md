# Trained Models

Each file is one self-play network, saved as JSON so that the game's own
JavaScript engine can run it (`agents/neural.mjs`) with no Python. All four
share one design and differ only in how they were trained and chosen. The full
account is in [REPORT.md](../REPORT.md), Section 6.

## The Network

| | |
| --- | --- |
| Task | Score every legal move, passing included, and play the highest score |
| Output | Q(state, move): the hand's expected final result for the acting team, in levels divided by 3 |
| Inputs | 376 numbers for the position and 141 for the move (517 in all) |
| Layers | 517 → 256 → 128 → 64 → 1, ReLU between layers, 174k weights |
| Method | Deep Monte Carlo (as in DouZero and DanZero): every decision is labelled with how its hand ended, mean squared error, Adam |
| Size | About 0.9 MB each |
| Check | The JavaScript and PyTorch versions agree to within 3×10⁻⁸ (`ml/check_parity.py`) |

## The Four Versions

| File | Phase | How it was made | Play it as |
| --- | --- | --- | --- |
| `selfplay.json` | 1 | 5 hours of self-play from scratch, learning rate 3×10⁻⁴; iteration 850 (765,000 hands), chosen on the learning-curve deals | `neural:models/selfplay.json` |
| `selfplay-phase2.json` | 2 | Continued from Phase 1 at 5×10⁻⁵, 30% of hands against Hard and Expert, near-finish rule (run v2d); iteration 100 (60,000 more hands), the best of 32 checkpoints on 200 choice deals | `neural-finish:3:models/selfplay-phase2.json` |
| `selfplay-phase3.json` | 3 | Continued from Phase 1 at 5×10⁻⁵, self-play only, always passing to a winning partner (run v3a); iteration 300 (180,000 more hands), chosen in two stages over 800 deals | `neural-pass:models/selfplay-phase3.json` |
| `selfplay-phase4.json` | 4 | The mean of the weights of every v3a checkpoint from iteration 50 to its last, 572 (stochastic weight averaging) | `neural-pass:models/selfplay-phase4.json` |

The rule in the last column is the one each version was trained with and is
part of the agent: `neural` may play over a partner who is winning the trick,
`neural-finish:3` does so only with a play that leaves it three plays or fewer
from the finish, and `neural-pass` always lets the partner keep the trick, as
the game's built-in AIs do. The training seed was 0 for every version.

## How Strong Each One Is

Net levels per hand at level 2 on duplicate deals the version was never chosen
on, with 95% intervals. Phases 2 to 4 played the same 5,000 deals (50001–55000,
10,000 hands per matchup) in Phase 4; the Phase 1 network played the 500 deals
of the pre-registered final test (10001–10500, 1,000 hands per matchup).

| Version | vs Medium | vs Hard | vs Expert |
| --- | --- | --- | --- |
| Phase 1 | +0.29 (+0.16 to +0.43) | −1.01 (−1.13 to −0.90) | −2.20 (−2.28 to −2.11) |
| Phase 2 | +0.99 (+0.95 to +1.03) | −0.21 (−0.25 to −0.17) | −1.71 (−1.74 to −1.68) |
| Phase 3 | +1.08 (+1.04 to +1.12) | −0.11 (−0.14 to −0.07) | −1.60 (−1.63 to −1.56) |
| Phase 4 | +1.12 (+1.08 to +1.16) | −0.05 (−0.09 to −0.02) | −1.54 (−1.57 to −1.50) |

The Phase 4 version is the strongest confirmed: it beats the Phase 2 version
head to head by +0.17 (+0.13 to +0.20), its predicted results are calibrated
(slope 0.95 over 209,317 choices), and the endgame search agent still beats it
by +1.93 (+1.83 to +2.03). Sources:
[`results/final_table.md`](../results/final_table.md) and
[`results/phase4/tables.md`](../results/phase4/tables.md).

## Use

```bash
node agents/tournament.mjs neural-pass:models/selfplay-phase4.json hard --deals 100
```

Limits: each version was trained with one seed on one laptop's budget, and was
scored against the game's own AIs, not people. Like the built-in AIs, it sees
only what a real player knows: its own cards, public card counts and the cards
already played.
