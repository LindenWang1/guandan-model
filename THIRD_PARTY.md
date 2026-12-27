# Outside code this project builds on

This repository is MIT-licensed ([LICENSE](LICENSE)), except for one file that
translates outside code.

**`agents/danzero.mjs`** is a translation to JavaScript, with changes, of
functions from [guandan_mcc](https://github.com/AltmanD/guandan_mcc) at commit
`e816ca3af431678903d051365d7c19a6dd4ebdb8`, licensed under the Apache License
2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)):

| Here | There |
| --- | --- |
| `Tracker`, `stateFeatures`, `actionFeatures`, `procUniversal`, `tributeIndex`, `backIndex` | `rl-frame/actor_ppo/game.py` (`_get_one_hot_array`, `_process_action_seq`, `proc_universal`, `tribute`, `back_action`) and `rl-frame/wintest/my/client1.py` (`prepare`, `received_message`) |
| `cardNum`, `card2array`, `combineHandcards` | `rl-frame/actor_ppo/utils/utils.py` |

Changes: it reads positions from this project's engine as well as the
platform's messages, it computes the state's part of the first layer once per
decision, and its random draws come from a seeded stream. The same functions
appear in [Danzero_plus](https://github.com/submit-paper/Danzero_plus), the
code of the DanZero+ paper, which has no license file.

**Used but not included.** `benchmark/fetch.sh` downloads OpenGuanDan,
guandan_mcc and Danzero_plus at fixed commits into a folder git ignores. The
first and last have no license file, so nothing of theirs is copied here:
neither their code nor DanZero's trained weights. `benchmark/fixtures/` holds
recordings of what these programs output, not their code.

## Papers

- Y. Lu, J. Zhao, Y. Zhao, W. Zhou, H. Li. *DanZero: Mastering GuanDan Game
  with Reinforcement Learning.* arXiv [2210.17087](https://arxiv.org/abs/2210.17087), 2022.
- Y. Zhao, Y. Lu, J. Zhao, W. Zhou, H. Li. *DanZero+: Dominating the GuanDan
  Game through Reinforcement Learning.* arXiv [2312.02561](https://arxiv.org/abs/2312.02561), 2023.
- Y. Yanggong, H. Pan, L. Wang. *Mastering the Game of Guandan with Deep
  Reinforcement Learning and Behavior Regulating* (GuanZero). arXiv
  [2402.13582](https://arxiv.org/abs/2402.13582), 2024.
- C. Li, S. Yang, C. Zhan, Z. Ge, Y. Hu, B. Bao, X. Chen, Y. Gao.
  *OpenGuanDan: A Large-Scale Imperfect Information Game Benchmark.* arXiv
  [2602.00676](https://arxiv.org/abs/2602.00676), 2026.
- D. Zha et al. *DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement
  Learning.* ICML 2021, arXiv [2106.06135](https://arxiv.org/abs/2106.06135).
- R. Ros, N. Hansen. *A Simple Modification in CMA-ES Achieving Linear Time
  and Space Complexity.* PPSN X, 2008 (the separable CMA-ES of
  `agents/tune_expert.mjs`).
- Z. Karnin, T. Koren, O. Somekh. *Almost Optimal Exploration in Multi-Armed
  Bandits.* ICML 2013 (the sequential halving of `agents/deepsearch.mjs`).
- M. Buro, J. Long, T. Furtak, N. Sturtevant. *Improving State Evaluation,
  Inference, and Search in Trick-Based Card Games.* IJCAI 2009.
- C. Solinas, D. Rebstock, M. Buro. *Improving Search with Supervised Learning
  in Trick-Based Card Games.* AAAI 2019, arXiv
  [1903.09604](https://arxiv.org/abs/1903.09604).
- D. Rebstock, C. Solinas, M. Buro, N. Sturtevant. *Policy Based Inference in
  Trick-Taking Card Games.* IEEE Conference on Games 2019, arXiv
  [1905.10911](https://arxiv.org/abs/1905.10911).
