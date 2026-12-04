| Setting | Search options | Net levels/hand vs Expert (95% CI) | Paired difference from t1 (95% CI) | Time relative to t1 |
| --- | --- | --- | --- | --- |
| t0 | rollout=hard, worlds=16, candidates=6, margin=0.15, z=0, maxCards=27 | -0.51 (-0.82 to -0.20) | -0.81 (-1.19 to -0.42) | 1.4x |
| t1 | rollout=expert, worlds=16, candidates=4, margin=0.15, z=2, maxCards=12 | +0.29 (+0.11 to +0.48) | (chosen) | 1.0x |
| t2 | rollout=expert, worlds=16, candidates=4, margin=0.15, z=2, maxCards=27 | +0.45 (+0.21 to +0.68) | +0.15 (-0.13 to +0.43) | 11.2x |
| t3 | rollout=expert, worlds=32, candidates=6, margin=0.15, z=2, maxCards=12 | +0.25 (+0.06 to +0.44) | -0.04 (-0.22 to +0.13) | 2.4x |
| t4 | rollout=expert, worlds=16, candidates=4, margin=0.15, z=2, maxCards=18 | +0.43 (+0.22 to +0.64) | +0.14 (-0.11 to +0.38) | 3.4x |
| t5 | rollout=expert, worlds=16, candidates=4, margin=0.15, z=2, maxCards=12, keepPartner=1 | +0.29 (+0.12 to +0.46) | -0.01 (-0.11 to +0.10) | 0.9x |

100 tuning deals (300001 to 300100), level 2, each played twice with the seats swapped. Times are from 10 of these deals replayed with one worker on an otherwise idle machine.

Second look (400 tuning deals: the 100 above and 300101 to 300400):

| Setting | Net levels/hand vs Expert (95% CI) | Paired difference from t1 (95% CI) |
| --- | --- | --- |
| t1 | +0.32 (+0.23 to +0.41) | (chosen) |
| t4 | +0.43 (+0.33 to +0.53) | +0.11 (-0.01 to +0.23) |
