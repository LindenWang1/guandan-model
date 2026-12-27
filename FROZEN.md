# Frozen Results: December 8, 2026

This file records the project exactly as it stood when it was presented at the
SAAS Data Foundations final talk on December 8, 2026. The annotated tag
`v1.0-df-final` points at the commit that adds this file. Every model, dataset,
result and figure at that tag is unchanged from commit `a7e64ea` (Report: Write
Up Phase 6); this file and a pointer to it in the README are the only
additions.

*Note, December 25, 2026:* a review found no wrong number below, but three of
the conclusions say more than their numbers show (the learning rate, what the
deal decides, and calibration, which holds overall but not early in a hand).
[CORRECTIONS.md](CORRECTIONS.md) has them. The tag was never pushed to GitHub;
the commit it names is `1c27b90`, so use `git checkout 1c27b90` below.

*Note, December 26, 2026:* the tag is on GitHub now, so the commands below work
as written.

Work after the talk builds on this tag and goes in later commits. It does not
change any number below. To return to this state:

```bash
git checkout v1.0-df-final
npm test                       # 11 tests pass
sha256sum -c <(sed -n '/^```sha256$/,/^```$/p' FROZEN.md | sed '1d;$d')
```

## Research Question

Can a computer learn to play Guandan better than the web game's hand-tuned AI,
and how do endgame search and self-play compare? All games use the web game's
own rules engine (v3.5.1, pinned and hash-checked in `game/`), on duplicate
deals with seats swapped, scored in net levels per hand with 95% confidence
intervals.

## Headline Results

### Pre-registered final test (Phase 1)

500 fresh duplicate deals (10001 to 10500), 1,000 hands per matchup, plan
committed in [PREREGISTRATION.md](PREREGISTRATION.md) before any of these games.

| | Matchup | Net levels per hand (95% CI) | Verdict |
| --- | --- | --- | --- |
| H1 | Search vs Expert | +0.37 (+0.29 to +0.45) | Supported |
| H2a | Self-play vs Hard | −1.01 (−1.13 to −0.90) | Not supported |
| H2b | Self-play vs Expert | −2.20 (−2.28 to −2.11) | Supported (does not beat Expert) |
| H3 | Search vs Self-play | +2.39 (+2.31 to +2.47) | Supported |

### Strongest self-play network (Phase 6, exploratory)

5,000 fresh duplicate deals (55001 to 60000), 10,000 hands per matchup; search
matchup on the first 500 of them (1,000 hands).

| Matchup | Win rate (95% CI) | Net levels per hand (95% CI) |
| --- | --- | --- |
| Self-play (Phase 6) vs Medium | 78.8% (78.1% to 79.6%) | +1.57 (+1.53 to +1.60) |
| Self-play (Phase 6) vs Hard | 57.2% (56.3% to 58.0%) | +0.43 (+0.39 to +0.47) |
| Self-play (Phase 6) vs Expert | 31.2% (30.4% to 32.1%) | −0.99 (−1.03 to −0.95) |
| Self-play (Phase 6) vs Self-play (Phase 4) | 60.6% (59.7% to 61.5%) | +0.59 (+0.55 to +0.63) |
| Search vs Self-play (Phase 6) | 72.8% (70.3% to 75.3%) | +1.26 (+1.15 to +1.37) |

### Other findings presented

- **The deal decides a lot but not most:** the dealt cards alone pick the
  winning team 65% of the time (AUC 0.70, 10,000 Expert-vs-Expert hands).
- **Play or Pass:** taking over a trick from a winning partner costs 0.37
  levels per hand on average over 1,720 positions played out with Expert, but
  going out at once without a bomb gains 0.43.
- **Learning rate drives the self-play gains:** the step from 5×10⁻⁵ to 1×10⁻⁵
  is worth +0.55 levels per hand against Hard over three training seeds (+0.48
  to +0.62); halving it again adds +0.02 (−0.06 to +0.10).
- **The network does not strengthen search:** network proposals changed
  nothing measurable (−0.00, −0.02 to +0.01), and finishing simulated hands
  with the network instead of Expert cost 0.10 levels per hand.
- **Predictions are calibrated:** slope 0.95 over 209,317 choices (Phase 4
  network).

The full account, phase by phase, is in [REPORT.md](REPORT.md); per-phase plans
are in PHASE2.md to PHASE6.md.

## Agents at This Tag

| Agent | How it plays | Run it as |
| --- | --- | --- |
| Search | Expert's moves until 12 cards remain, then samples hidden hands and plays each candidate out with Expert, switching only when another move is clearly better; about 2.5 s per hand on one CPU core | `search` (see `agents/`) |
| Self-play, Phase 6 | Deep Monte Carlo network, 517 → 256 → 128 → 64 → 1, mean of the weights of run v4a's checkpoints 50 to 666 (learning rate 1×10⁻⁵, from the Phase 1 network), always passing to a winning partner | `neural-pass:models/selfplay-phase6.json` |

The Phase 6 network is also the Neural practice level in the web game from
version 3.6 on.

## Checksums

Models, datasets and result summaries at this tag:

```sha256
91a2d57bf7f84bc59b3df01b84825428088b1f8d88dc04933e70c1774ad1c9f9  models/selfplay.json
96ec39f66a6472ff0c7a9116569a151346234b0b57090ae4fad4ae7a507c2e70  models/selfplay-phase2.json
0877754d36f35bc026a5ea7241dbbb8cc0411b5d3c9abadc2bc55a23d0a4d143  models/selfplay-phase3.json
e1649f7484e2d06b939f8a14054b52a7c6d3add8926339985e6d70de14619b1f  models/selfplay-phase4.json
37855b34c1de0047fed260463a2aae0c4cae73a2858a411bc0ca8678d713412e  models/selfplay-phase6.json
fadc1cbb606c9514229921f941d8cfcfc4ffd85593dd977a4e9f01df5529a974  data/expert_selfplay.csv
dc5329ed5e80654083102703cecc95d5f8bfc9dae79e6727746bbdb41904e3b5  data/expert_selfplay.moves.csv.gz
eff205f037598b4d0becfbb0b6f32ad7fac2552b96fdc38ad87b81493e2e07ff  results/final_summary.json
ed72cb47e323b5808d6cc2a6dcf15d825aacc7cda5de94e09dc4e5054c70056f  results/phase3/summary.json
8a7bca890c411202fc2baf41568e63d64fcd7cb7ae59793fff63a597435a5179  results/phase4/summary.json
01431af4e91374b97fb82f06229d19426ade684cf57f0f5983521e1b9e39eced  results/phase5/summary.json
5c9f3d0df373b5d9b47e9e5197e4291087db62ea3a77774f8438a930bdce8865  results/phase6/summary.json
```

## Known Limits at This Tag

- The self-play network still loses to Expert (−0.99), and search beats it by
  1.26 levels per hand.
- Search relies on Expert for its rollouts and is evaluated with Expert
  partners and opponents.
- Training used a laptop budget: about 5 hours on 3 CPU cores for the first
  run, then continued runs of a few hours each.
- Every opponent is one of the web game's own AIs; there is no comparison yet
  with published Guandan agents or with human players.

## Talk Materials

The slides and the three companion documents (project explanation, speaker
notes and Q&A reference) are kept in the author's Google Drive, with frozen
copies dated December 8, 2026.
