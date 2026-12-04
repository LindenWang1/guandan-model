# Pre-Registered Evaluation Plan

Written and committed **before** any final-evaluation game was played. The git
history shows this file's commit coming before the commit that adds
`results/final/`. Everything below was decided without looking at the
final-evaluation deals.

## Agents

| Name | What it is |
| --- | --- |
| Beginner, Medium, Hard, Expert | The game's four built-in AI levels (`game/dist/engine.js`, `game/dist/expert-ai.js`), unchanged |
| Search | Determinized Monte Carlo search (`agents/search.mjs`) on top of Expert's candidate moves |
| Self-play | The neural network trained only by playing itself (`agents/neural.mjs`, `ml/train_dmc.py`) |

**Search settings** are chosen on tuning deals only (deals 300001 and up). Every
setting tried is listed in the report, not just the one kept.

**Self-play checkpoint**: the checkpoint with the highest net levels per hand
against Expert on the learning-curve deals (200001–200200). Ties go to the later
checkpoint. The final-evaluation deals play no part in the choice.

## Deals (Seeds)

| Use | Deals |
| --- | --- |
| Training (self-play actors) | 10,000,000 and up |
| Learning curve, checkpoint choice | 200001–200200 |
| Search tuning | 300001 and up |
| Game-log dataset for the deal analyses | 500001–510000 |
| **Final evaluation, level 2** | **10001–10500** |
| Final evaluation, random level 2–A (robustness) | 20001–20500 |

Every deal is played twice with the teams swapped (duplicate format), so both
sides hold the same cards. That is 1,000 hands per matchup at 500 deals.

## Metrics

- **Primary: net levels per hand** for the first-named agent: +levels when its
  team wins a hand (+3 for a 1–2 finish, +2 for 1–3, +1 for 1–4), minus the
  levels the opponents gain when they win. This is what decides real matches.
- Secondary: share of hands won.
- Unit of analysis: the deal (the average of its two mirrored hands), so the
  500 units are independent. 95% confidence interval: Student t over deals.

## Hypotheses and Decision Rules

| | Hypothesis | Supported if |
| --- | --- | --- |
| H1 | Search beats Expert | 95% CI of Search's net levels/hand vs Expert lies entirely above 0 |
| H2a | Self-play beats Hard | 95% CI vs Hard lies entirely above 0 |
| H2b | Self-play does **not** yet beat Expert with its training budget (about 5 hours on 3 CPU cores) | 95% CI vs Expert includes or lies below 0 |
| H3 | Search beats Self-play | 95% CI of Search vs Self-play lies entirely above 0 |

H1 and H3 are the primary tests. As a robustness check, the report also states
whether each conclusion survives a Bonferroni correction for the four tests
(98.75% intervals). An interval that straddles 0 is reported as "no detectable
difference", never as "equal".

## Secondary Analyses (Not Pre-Registered as Tests)

- The same matchups at random levels 2–A (deals 20001–20500).
- Self-play against Beginner and Medium; Search against Hard.
- The learning curve over training.
- Deal analyses on the game-log dataset (outcomes, combinations, first-lead
  advantage, how much the dealt cards alone predict the winner). The deal
  analysis code was first run on a 400-hand pilot (deals 900001–900400), which
  is reported as exploratory.

## What Would Change the Plan

Only a bug that makes a game illegal or crashes a run. If that happens, the fix
and the reason are recorded in the report and the affected matchups are rerun in
full on the same deals.
