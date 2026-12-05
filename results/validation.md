Duplicate dealing: the final evaluation's 500 deals per matchup, each played twice with the seats swapped.

| Matchup | Level | Correlation of a deal's two hands | 95% CI half-width, duplicate | Same hands on independent deals | Hands saved |
| --- | --- | --- | --- | --- | --- |
| Beginner vs Expert | 2 | -0.01 | ±0.07 | ±0.07 | 1.0x |
| Hard vs Expert | 2 | -0.18 | ±0.12 | ±0.14 | 1.2x |
| Medium vs Expert | 2 | +0.01 | ±0.10 | ±0.10 | 1.0x |
| Search vs Expert | 2 | -0.68 | ±0.08 | ±0.15 | 3.1x |
| Search vs Expert | random | -0.72 | ±0.08 | ±0.15 | 3.6x |
| Search vs Hard | 2 | -0.17 | ±0.11 | ±0.12 | 1.2x |
| Search vs Self-play | 2 | -0.08 | ±0.08 | ±0.08 | 1.1x |
| Search vs Self-play | random | -0.12 | ±0.08 | ±0.08 | 1.1x |
| Self-play vs Beginner | 2 | -0.13 | ±0.12 | ±0.13 | 1.2x |
| Self-play vs Expert | 2 | -0.14 | ±0.08 | ±0.09 | 1.2x |
| Self-play vs Expert | random | -0.14 | ±0.09 | ±0.10 | 1.2x |
| Self-play vs Hard | 2 | -0.18 | ±0.12 | ±0.13 | 1.2x |
| Self-play vs Hard | random | -0.21 | ±0.12 | ±0.13 | 1.3x |
| Self-play vs Medium | 2 | -0.08 | ±0.13 | ±0.14 | 1.1x |

The deal model: 10,000 Expert-vs-Expert hands, the features of analysis A4, 5-fold cross-validation.

| Model | AUC (sd over folds) | Accuracy | Brier score | Log loss | Largest calibration gap |
| --- | --- | --- | --- | --- | --- |
| Logistic regression (A4) | 0.702 (0.012) | 64.9% | 0.2191 | 0.6280 | 0.028 |
| Gradient-boosted trees | 0.690 (0.017) | 63.7% | 0.2226 | 0.6357 | 0.037 |

AUC gain of the trees over logistic regression, fold by fold: -0.024, -0.008, -0.013, -0.010, -0.005.
