# Can a Computer Learn Guandan? Search vs. Self-Play Against a Hand-Tuned AI

*Linden Wang · SAAS Data Foundations Final Project · Fall 2026*

**In short.** Two ways of building a stronger Guandan player were compared
against the four AI levels of the Guandan web game, with the evaluation plan
committed before the final games:

- **Search beats the game's hand-tuned Expert** by 0.37 levels per hand
  (+0.29 to +0.45), thinking ahead only once its hand is down to 12 cards, at
  about 2.5 seconds per hand on one CPU core.
- **Self-play, trained for 5 hours on 3 CPU cores, beats Medium but loses to
  Hard** (−1.01, −1.13 to −0.90). It plays over a partner who is already
  winning the trick in 72% of such positions; none of the game's AIs does.
- **Phase 2 (exploratory) found when taking over pays:** almost only when it
  ends your hand. Trained further at a smaller learning rate and kept from
  taking over except near the finish, the network gained 0.60 levels per
  hand against Hard (+0.43 to +0.77) on fresh deals, but still loses to Hard
  (−0.19, −0.32 to −0.07). Always letting the partner keep the trick did as
  well as that exception.
- **Phase 3 (exploratory) found why:** the smaller learning rate alone was
  worth 0.93 levels per hand (+0.85 to +1.01); training against Hard and
  Expert did not help. The best version from the retraining runs, chosen in
  two stages, plays Hard about evenly on fresh deals (−0.01, −0.14 to +0.11),
  0.95 levels per hand better than the Phase 1 network, but still loses to
  Expert (−1.53).
- **Phase 4 (exploratory) made it sharper:** averaging the weights of the
  gentle run's checkpoints gave a version 0.15 levels per hand better than
  the Phase 2 version against Hard (+0.10 to +0.20) on 5,000 fresh deals,
  though it still loses narrowly to Hard (−0.05, −0.09 to −0.02) and to
  Expert (−1.54). Every smaller learning rate tried did better; at 1×10⁻⁵
  the network beat Hard on the choice deals (+0.37, +0.26 to +0.48). Its
  predicted results are calibrated (slope 0.95, where 1 is perfect).
- **Phase 5 (exploratory) checked and extended this:** the smaller learning
  rate's gain held for two more training seeds (+0.90 levels per hand over
  three seeds, +0.83 to +0.96, varying by 0.02 between seeds). Letting the
  network propose moves to search added nothing, and letting it finish
  search's simulated hands made search worse (−0.10, −0.17 to −0.04). On
  15,271 of Expert's positions, every network bombs far more often than
  Expert.
- **Phase 6 (exploratory) made self-play beat Hard:** averaging the weights
  of the 1×10⁻⁵ run gave a version that beats Hard on 5,000 fresh deals
  (+0.43, +0.39 to +0.47), 0.51 levels per hand better than the Phase 4
  version on the same deals, and loses to Expert by less (−0.99). The gain
  over 5×10⁻⁵ held for two more seeds (+0.55 over three seeds, +0.48 to
  +0.62). Halving the rate again, to 5×10⁻⁶, changed little (+0.02, −0.06 to
  +0.10), so the gain has levelled off. Search still beats the new version by
  1.26.
- **The deal decides a lot but not most:** the dealt cards alone pick the
  winner 65% of the time (AUC 0.70).

*Note, December 27, 2026:* the numbers above stand, but three of these
conclusions say more than the numbers show: that the smaller learning rate
explains the whole gain of Phase 3, that Phase 6's gain has levelled off, and
that the deal decides "not most". [CORRECTIONS.md](CORRECTIONS.md) has them,
and [ml/DEEP.md](ml/DEEP.md) the agents built since, which are far stronger.

---

## 1. Interests and Background

Guandan (掼蛋) is a four-player partnership card game played with two decks:
partners sit opposite each other, race to empty their hands, and climb levels
from 2 to Ace. This fall I built a complete version of it
([LindenWang1/guandan](https://github.com/LindenWang1/guandan),
[play it here](https://lindenwang1.github.io/guandan/)), including four
computer opponents I wrote by hand. The strongest, **Expert**, plans its whole
hand, tracks every card played and saves bombs, and it wins about 70% of hands
against the next level down (Section 6.4).

Writing those players raised the question this project asks: hand-tuned rules
only go as far as their author's understanding of the game. Can a program that
**thinks ahead** (search) or that **teaches itself** (self-play reinforcement
learning) do better, and what does that cost in computing time?

## 2. How Data Science and ML Are Used in Card Games

- **Search.** Programs for imperfect-information card games often sample
  possible deals of the hidden cards and search each one as if the cards were
  visible ("determinized" or perfect-information Monte Carlo search). This is
  the core of strong bridge and Skat programs. It needs no training, only a
  rules engine and computing time at every move.
- **Self-play reinforcement learning.** DouZero (Zha et al., ICML 2021) learned
  DouDizhu, a related Chinese climbing game, from scratch with Deep Monte Carlo
  (DMC): play millions of games against yourself and train a network to predict
  how each move ends. DanZero (Lu et al., 2022) applied the same method to
  Guandan and beat rule-based bots, but trained for 30 days on 160 CPUs and a
  GPU. DanZero+ (Zhao et al., 2023) added policy-gradient fine-tuning on top.
  OpenGuanDan (Li et al., 2026) is a public Guandan simulator and benchmark with
  learning-based and rule-based agents.

**Open questions this project can answer.** The published Guandan agents need
weeks of cluster time, which most players and students do not have. How far do
these methods get on a laptop in an afternoon? Does search, which needs no
training, already beat careful hand-written rules? And how much of a Guandan
hand is decided by the cards you are dealt rather than how you play them?

## 3. Hypotheses

The agent hypotheses were written down and committed before any test game was
played ([PREREGISTRATION.md](PREREGISTRATION.md)).

| | Hypothesis |
| --- | --- |
| H1 | Search beats Expert. |
| H2a | A self-play agent trained for about 5 hours on 3 CPU cores beats Hard. |
| H2b | That agent does not yet beat Expert. |
| H3 | Search beats the self-play agent. |
| H4 (exploratory) | The dealt cards alone predict which team wins well, but far from perfectly: the shape of the hand (how many plays it needs) and bombs matter most. |

## 4. Data Sources

| Source | What it is | Used for |
| --- | --- | --- |
| **Self-generated game logs** (this repo, `agents/loggen.mjs`) | 10,000 complete Expert-vs-Expert hands at random levels: what each team was dealt, every play (309,711 rows), and the result | Deal analyses A1 to A4 |
| **Self-play training data** (`agents/selfplay.mjs`) | Every decision from the agent's own games: position, move chosen, final result | Training the network |
| **Tournament results** (`agents/tournament.mjs`) | Per-deal results of every matchup, 1,000 hands each | The agent comparisons |
| [DouZero](https://github.com/kwai/DouZero) ([paper](https://arxiv.org/abs/2106.06135)) | Open-source DMC code and agents for DouDizhu | Method and network design |
| [DanZero](https://arxiv.org/abs/2210.17087), [DanZero+](https://arxiv.org/abs/2312.02561) | Guandan reinforcement-learning papers | Method, compute comparison |
| [OpenGuanDan](https://github.com/GameAI-NJUPT/OpenGuanDan) ([paper](https://arxiv.org/abs/2602.00676)) | Public Guandan simulator with published agents | Possible external benchmark (future work) |

Every game is played by the real game's own rules engine (`game/`, an exact copy
of the website's v3.5.1 rules, checked by hash), so the data and agents follow
exactly the rules people play online.

## 5. Preliminary Analyses of the Game Logs

The game-log dataset is 10,000 hands of Expert playing itself (deals
500001–510000, levels 2 to Ace in equal shares). Each row records what both
teams were dealt, how the hand went, and the result; a second file records all
309,711 plays. Code: `ml/analysis_deals.py`; every number below is in
[`results/deals.json`](results/deals.json).

**A1. How hands end.** The winning team's partner finishes 2nd (worth +3
levels) in 49.3% of hands, 3rd (+2) in 17.2% and last (+1) in 33.5%, so a won
hand is worth 2.16 levels on average. A hand lasts a median of 14 tricks and
72 turns (a turn is a play or a pass). Because a 1–2 finish is worth three times a 1–4 finish, the right
measure of strength is **levels won**, not hands won, and that is the primary
metric for every agent comparison below.

![How hands end](figures/a1_outcomes.png)

**A2. Which combinations are played.** Singles (36%) and full houses (25%) are
the most common plays. Straights and tubes make up a larger share of leads
(16% and 9%) than of all plays (12% and 6%). Bombs of every kind (four or more
of a kind, straight flushes and the four jokers) make up 9.2% of all plays,
2.86 per hand, but only 1.0% of leads: Expert keeps them to take control late,
with a median of 5 cards left in the bomber's hand. The team that played more bombs won 68.2% of the hands
where the two teams differed.

![Combinations played](figures/a2_combinations.png)

**A3. First-lead advantage.** The team that leads the first trick wins 53.2% of
hands (95% Wilson interval 52.2% to 54.1%, binomial test p = 3×10⁻¹⁰ against
50%). Leading first is a small but real edge, so every agent comparison is
played in duplicate: each deal is played twice with the seats swapped, which
cancels this and every other advantage of the deal.

**A4. How much does the deal decide?** A logistic regression predicts the
winner from the dealt cards alone, with each feature taken as the difference
between the teams and scaled to one standard deviation. The strongest signals
are the number of plays a team's two hands need when Expert's hand planner
splits them into as few combinations as it can (odds ratio 0.41 per SD: a hand
with fewer plays goes out sooner)
and bombs (2.08 per SD), then jokers (1.39 big, 1.22 small) and leading first
(1.16). Once bombs are counted, bombs of six or more cards add no detectable
signal (p = 0.06). Out of sample (5-fold cross-validation) the model ranks the winner
correctly with an AUC of 0.70 ± 0.01 and picks the winner in 65% of hands
(McFadden pseudo-R² 0.10).

*Note, December 25, 2026:* the 65% is a lower bound on what the deal decides,
not a measure of it; see [CORRECTIONS.md](CORRECTIONS.md), 3.

So the deal matters (a team whose two hands need 7 or more fewer plays than
the opponents' wins 70% to 80% of the time) but leaves most of the outcome to
the play. That is why the agent comparisons need hundreds of duplicate deals:
the luck of the deal is large compared with the differences between good
players.

![Luck of the deal](figures/a4_luck_of_the_deal.png)

## 6. Modeling: Two Ways to Build a Stronger Player

Both agents play through the game's own rules engine and see only what a real
player sees: their own hand, the cards already played and how many cards each
seat holds. A test hides the other players' cards and checks that each agent
still makes exactly the same choices (`tests/`).

### 6.1 Search (no training)

At each real choice, the search agent:

1. lists a few **candidate moves**: Expert's own pick, the moves that leave the
   hand needing the fewest plays, and passing;
2. samples **possible deals** of the cards it cannot see, consistent with how
   many cards each seat holds;
3. plays every candidate in every sampled deal and lets **Expert finish the
   hand** for all four seats;
4. compares each candidate with Expert's pick **on the same sampled deals**, so
   the luck of each sampled deal cancels out of the comparison.

It leaves Expert's pick only when another candidate is ahead by more than a
margin *and* by more than z standard errors of the paired difference. In the
setting finally used (Section 6.3) it searches only once its own hand is down
to 12 cards, with 16 sampled deals, 4 moves besides Expert's pick and passing,
a margin of 0.15 levels and z = 2; before that it plays Expert's move.

Getting this right took three lessons, all learned on tuning deals that are
never used in the final test (every setting tried is in Section 6.3):

- **Finish with the player you want to beat.** The first version finished each
  sampled hand with the faster Hard AI. It lost to Expert by 0.51 levels per
  hand: a move that works well when Hard plays the rest of the hand is not the
  move that works best for Expert's team. Search only guarantees an improvement
  over the policy it rolls out with.
- **Beware the winner's curse.** With Expert finishing the hands, but switching
  whenever another move looked 0.15 levels better on 8 sampled deals, it
  abandoned Expert's pick in 11 of 15 searched decisions in a test hand and
  lost badly. The best of several noisy averages beats the baseline by luck
  alone. The z-standard-error gate fixes this.
- **Spend the computing time where it pays.** Searching every move from the
  first (t2 below) scored better on the tuning deals than searching only once
  the hand is down to 12 cards (t1), +0.45 against +0.29 levels per hand, but
  took 11 times as long, and on the same deals the gap could be luck. Sampling
  twice as many deals and examining more moves (t3) took 2.4 times as long and
  did no better. A likely reason: early in a hand most cards are unseen, so
  sampled deals say little about the real one; near the end they say a lot.

### 6.2 Self-Play (Deep Monte Carlo)

The learned agent scores every legal move, including passing, with a neural
network Q(state, move) that predicts the hand's final result for its team, and
plays the highest-scoring move. This is the Deep Monte Carlo method of DouZero
and DanZero, scaled down to a laptop:

| | This project | Published agents |
| --- | --- | --- |
| Inputs | 376 numbers for the position, 141 for the move (card counts as "at least k" bits) | similar card-count encodings |
| Network | 3 hidden layers (256, 128, 64), 174k weights | DouZero: an LSTM over past moves and 6 layers of 512 |
| Training | 951,300 self-play hands in 5 hours on 3 CPU cores (the kept checkpoint: 765,000) | DanZero: 30 days on 160 CPU cores and a GPU |

- **Targets.** Every decision in a hand is labelled with that hand's final
  result for the acting team (+1, +2 or +3 levels if it wins, the negative if
  it loses, divided by 3). The network learns by mean squared error.
- **Actors and learner.** Three actor processes play 300 hands each per
  iteration with the current network in all four seats, while the learner
  trains on a replay buffer of the latest 400,000 decisions (400 Adam steps of
  1,024 samples, learning rate 3×10⁻⁴).
- **Exploration.** Actors play a random legal move 10% of the time at first,
  falling to 2% over 150 iterations.
- **Levels.** Each training hand is played at a random level 2 to Ace, because
  the level changes which cards are wild and which rank is high.
- **Speed.** The network runs in JavaScript inside the game's engine (it could
  run in the browser), and it gives the same scores as PyTorch to within 3×10⁻⁸
  (`ml/check_parity.py`).

### 6.3 Choosing the Search Setting

Every search setting tried is listed below, scored against Expert on 100 tuning
deals that are never used in the final test. The rule for choosing, written
down after t0 and t1 and before the results of t2 and t3: take the best
setting, unless a cheaper one does as well within the noise, meaning the
costlier setting's advantage on the same deals has a 95% interval that
includes 0. That rule keeps **t1**, which searches the endgame only, with
Expert finishing each sampled hand.

| Setting | Search options | Net levels/hand vs Expert (95% CI) | Paired difference from t1 (95% CI) | Time relative to t1 |
| --- | --- | --- | --- | --- |
| t0 | rollout=hard, worlds=16, candidates=6, margin=0.15, z=0, maxCards=27 | -0.51 (-0.82 to -0.20) | -0.81 (-1.19 to -0.42) | 1.4x |
| t1 | rollout=expert, worlds=16, candidates=4, margin=0.15, z=2, maxCards=12 | +0.29 (+0.11 to +0.48) | (chosen) | 1.0x |
| t2 | rollout=expert, worlds=16, candidates=4, margin=0.15, z=2, maxCards=27 | +0.45 (+0.21 to +0.68) | +0.15 (-0.13 to +0.43) | 11.2x |
| t3 | rollout=expert, worlds=32, candidates=6, margin=0.15, z=2, maxCards=12 | +0.25 (+0.06 to +0.44) | -0.04 (-0.22 to +0.13) | 2.4x |
| t4 | rollout=expert, worlds=16, candidates=4, margin=0.15, z=2, maxCards=18 | +0.43 (+0.22 to +0.64) | +0.14 (-0.11 to +0.38) | 3.4x |
| t5 | rollout=expert, worlds=16, candidates=4, margin=0.15, z=2, maxCards=12, keepPartner=1 | +0.29 (+0.12 to +0.46) | -0.01 (-0.11 to +0.10) | 0.9x |

100 tuning deals (300001 to 300100), level 2, each played twice with the seats swapped. Times are from 10 of these deals replayed with one worker on an otherwise idle machine.

The first design, t0, loses to Expert by half a level per hand; the chosen
setting, t1, beats it on these deals. Settings t4 and t5 were added in Phase 2
(Section 6.6). The times come from 10 of the tuning deals replayed with one
worker on an otherwise idle machine ([`ml/time_search.sh`](ml/time_search.sh)),
because the tuning games ran while training shared the machine; t1 takes about
2.5 seconds per hand there. The final evaluation measures t1 again on
fresh deals, because the best of several settings on the same 100 deals looks
better than it really is.

### 6.4 Results

The final evaluation followed the pre-registered plan exactly: every matchup
played the same 500 fresh duplicate deals (10001 to 10500) at level 2, 1,000
hands each, with the deal as the unit of analysis. The robustness matchups
played deals 20001 to 20500 at a random level from 2 to Ace. Every row is in
[`results/final_table.md`](results/final_table.md) and the per-deal results are
in [`results/final/`](results/final/).

| Test | Matchup | Level | Hands | First agent wins (95% CI) | Net levels/hand (95% CI) | 98.75% CI | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | Search vs Expert | 2 | 1000 | 54.8% (52.9 to 56.7) | +0.37 (+0.29 to +0.45) | +0.26 to +0.48 | 4.2e-17 |
| H2a | Self-play vs Hard | 2 | 1000 | 31.0% (28.2 to 33.8) | -1.01 (-1.13 to -0.90) | -1.16 to -0.86 | 5.2e-51 |
| H2b | Self-play vs Expert | 2 | 1000 | 10.0% (8.2 to 11.8) | -2.20 (-2.28 to -2.11) | -2.31 to -2.09 | 3.7e-200 |
| H3 | Search vs Self-play | 2 | 1000 | 91.9% (90.2 to 93.6) | +2.39 (+2.31 to +2.47) | +2.29 to +2.49 | 2.3e-229 |
|  | Hard vs Expert | 2 | 1000 | 30.2% (27.5 to 32.9) | -1.10 (-1.23 to -0.98) |  | 5e-54 |
|  | Medium vs Expert | 2 | 1000 | 10.9% (8.9 to 12.9) | -2.17 (-2.27 to -2.07) |  | 8.8e-170 |
|  | Beginner vs Expert | 2 | 1000 | 5.2% (3.8 to 6.6) | -2.59 (-2.65 to -2.52) |  | 1.9e-273 |
|  | Self-play vs Medium | 2 | 1000 | 56.1% (53.1 to 59.1) | +0.29 (+0.16 to +0.43) |  | 2.2e-05 |
|  | Self-play vs Beginner | 2 | 1000 | 70.1% (67.5 to 72.7) | +1.18 (+1.06 to +1.30) |  | 2.9e-63 |
|  | Search vs Hard | 2 | 1000 | 76.7% (74.2 to 79.2) | +1.53 (+1.42 to +1.64) |  | 5.3e-97 |
|  | Search vs Expert | random | 1000 | 54.6% (52.8 to 56.4) | +0.38 (+0.30 to +0.46) |  | 2.5e-20 |
|  | Self-play vs Hard | random | 1000 | 35.0% (32.4 to 37.6) | -0.83 (-0.95 to -0.71) |  | 4.5e-36 |
|  | Self-play vs Expert | random | 1000 | 9.9% (8.1 to 11.7) | -2.19 (-2.28 to -2.10) |  | 2e-190 |
|  | Search vs Self-play | random | 1000 | 91.9% (90.3 to 93.5) | +2.36 (+2.28 to +2.44) |  | 2.1e-229 |

![Every agent against Expert](figures/e1_vs_expert.png)

- **H1 supported: search beats Expert,** by 0.37 levels per hand (95% CI
  +0.29 to +0.45) and 54.8% of hands. The same setting scored +0.29 on the
  tuning deals, so the gain held up on fresh deals. Against Hard it wins by
  1.53 levels per hand (+1.42 to +1.64), more than Expert's 1.10.
- **H2a not supported: self-play loses to Hard,** by 1.01 levels per hand
  (−1.13 to −0.90). It does beat Medium (+0.29) and Beginner (+1.18).
- **H2b supported: self-play does not beat Expert** (−2.20, −2.28 to −2.11).
- **H3 supported: search beats self-play,** by 2.39 levels per hand, winning
  91.9% of hands.

All four conclusions are the same with the Bonferroni-corrected 98.75%
intervals, and the same at a random level from 2 to Ace, where the four test
matchups were played again on deals 20001 to 20500: search beats Expert (+0.38)
and self-play (+2.36), and self-play loses to Hard (−0.83) and to Expert
(−2.19).

**What the search costs.** Search takes about 2.5 seconds per hand on one CPU
core of an idle machine (Section 6.3); the built-in AIs play a whole hand in a
few hundredths of a second. It searches only once its hand is down to 12 cards,
and Expert plays every earlier move.

**Strength is not a single ladder.** Self-play beats Medium head to head
(+0.29), yet does no better than Medium against Expert (−2.20 against −2.17).
Each agent's result depends on whom it plays, which is why the plan names
each comparison rather than ranking the agents on one scale.

**The learning curve.** Most of the self-play agent's progress came in its
first 100,000 hands (against Hard, from −2.83 to −1.28 levels per hand on the
learning-curve deals); after that it improved slowly and unevenly. The kept
checkpoint, after 765,000 hands, was the best against Expert by the
pre-registered rule (−2.11); the last, after 951,300 hands, scored −2.26.

![Learning curve](figures/e2_learning_curve.png)

The training loss fell for the first 100,000 hands and then rose while play
kept improving. The loss measures how well the network predicts the results
of its own games, and those games change as it learns, so it is not a measure
of strength; the learning curve is. One simple explanation does not hold: the
spread of hand results in the agent's games stayed about the same (a mean
squared target of 0.59, 0.52 and 0.54 after 50, 100 and 850 iterations).

![Training loss](figures/e3_training_loss.png)

### 6.5 Why Self-Play Falls Short: It Plays Over Its Partner

To see how the agents differ, Expert played all four seats of 100
learning-curve deals (200001 to 200100), and at each of its 5,050 real choices
every agent was asked what it would play
([`results/behavior.json`](results/behavior.json)):

| Agent | Same choice as Expert | Plays over a partner who is winning the trick | Passes when following | Leads a bomb |
| --- | --- | --- | --- | --- |
| Expert | 100% | 0% | 57% | 0.1% |
| Hard | 48% | 0% | 23% | 0.3% |
| Medium | 42% | 0% | 23% | 0.0% |
| Beginner | 35% | 0% | 23% | 3.3% |
| Self-play | 30% | 72% | 21% | 3.3% |
| Self-play, never over its partner (exploratory) | 43% | 0% | 38% | 3.3% |

None of the game's AIs ever plays over a partner who is winning the trick; the
self-play agent does so 72% of the time, spending cards its team did not need
to spend. A likely cause is how Deep Monte Carlo assigns credit: every
decision in a hand is scored by the hand's final result, so a wasteful play
over a partner is punished only through the hands it happens to lose. This was
not tested.

**Exploratory test (not pre-registered).** The same network with one rule
added, pass whenever the partner is winning the trick, played the final deals
without any retraining
([`results/exploratory/`](results/exploratory/)). Paired with the plain
network on the same deals, the rule gains about 0.2 levels per hand against
every opponent:

| Opponent | Network with the rule | Gain from the rule (95% CI) |
| --- | --- | --- |
| Hard | -0.81 | +0.20 (+0.09 to +0.32) |
| Medium | +0.50 | +0.21 (+0.09 to +0.33) |
| Expert | -2.01 | +0.19 (+0.08 to +0.29) |

That closes about a fifth of the gap to Hard but no more, so the partner
problem is real but not the whole story. The rule is not in the pre-registered
plan and was designed after seeing how the network played, so it is reported
as a lead, not as a test; Phase 2 (Section 6.6) follows it up.

### 6.6 Phase 2: When Should You Take Over From Your Partner?

Guandan players learn to let a partner who is winning the trick keep it, but
also that it sometimes pays to take over and play your own cards first.
Phase 2 tried to find that exception. It was planned and committed after
Phase 1 and before any of its games ([PHASE2.md](PHASE2.md)), used only deals
that Phase 1 never touched, and is exploratory throughout.

**Two simple rules on the network.** The first rule lets the network decide:
take over only when its own estimate says taking over gains more than a
threshold. The second takes over only near the finish: when the partner is
winning the trick, the network may choose only among passing and the plays
that leave its hand able to finish in k more plays or fewer (counted by
Expert's hand planner). Both were tuned on 200 deals (600001 to 600200),
paired with "always pass" on the same deals
([`results/phase2/takeover/`](results/phase2/takeover/)):

| Rule | vs Hard: gain over always passing (95% CI) | vs Expert |
| --- | --- | --- |
| Network decides, threshold 0 levels | −0.11 (−0.30 to +0.07) | −0.27 (−0.44 to −0.10) |
| Network decides, threshold 0.5 levels | +0.04 (−0.12 to +0.20) | −0.19 (−0.35 to −0.03) |
| Near the finish, k = 2 | +0.07 (−0.01 to +0.15) | +0.08 (+0.03 to +0.13) |
| Near the finish, k = 3 | +0.05 (−0.05 to +0.14) | +0.16 (+0.06 to +0.26) |
| Near the finish, k = 4 | +0.02 (−0.09 to +0.14) | +0.14 (+0.02 to +0.26) |

Every threshold from 0 to 1 level did worse against Expert than always
passing, so the network's own estimate of when taking over pays cannot be
trusted. The near-finish rule did better, and k = 3 was best summed over
both opponents. A variant that never takes over with a bomb unless the bomb
ends the hand made no difference at k = 3: it changed the result of only 3
or 4 of the 200 deals, because the network rarely chooses a bomb there.

**Measuring the exception without the network.** To check the rule with a
method that does not depend on the network, Expert played all four seats of
200 new deals (700001 to 700200). At each of 1,720 positions where the partner
was winning the trick and the player could beat it, passing and one take-over
play fixed in advance (the play that leaves the fewest plays to finish) were
each played out in the same 32 sampled deals of the unseen cards, with Expert
finishing every seat ([`agents/takeover.mjs`](agents/takeover.mjs),
[`results/phase2/takeover_summary.json`](results/phase2/takeover_summary.json)).
Intervals resample whole deals.

![When taking over pays](figures/p1_takeover.png)

- Taking over costs 0.37 levels per hand on average (−0.40 to −0.34), and
  beats passing in only a quarter of positions.
- The play that finishes fastest is a bomb in 65% of positions, and taking
  over with a bomb costs about half a level.
- Without a bomb, taking over to go out at once gains 0.43 levels (+0.12 to
  +0.73); one to five plays from the finish it breaks even; six or more plays
  away it costs 0.24.
- Four or more plays from the finish, taking over costs most when the
  partner is down to five cards or fewer (−0.72, −0.94 to −0.52): it stops a
  partner who is about to go out.

So the players' rule is right almost everywhere: let a winning partner keep
the trick, and take over only when it ends your hand. The game's Expert
already plays this way: it goes out whenever one play empties its hand, and
otherwise passes to a winning partner.

The measurement suggested one refinement. In the 27 positions where the play
that ended the hand was a bomb, passing did better by 0.18 levels. That rested
on only 19 deals, so it was tested directly: Expert that never goes out with a
bomb over a winning partner played Expert on 2,000 new duplicate deals
(610001 to 612000). The two differed in only 47 deals, and the change made no
detectable difference (−0.003 levels per hand, −0.010 to +0.003;
[`results/phase2/expert-nobombout_vs_expert.json`](results/phase2/expert-nobombout_vs_expert.json)).
If anything it was slightly worse in the deals it changed, so going out
whenever you can stays the rule.

**Training the way it plays.** A rule on top of the network leaves its value
estimates unchanged, and those were learned in games where partners took over
all the time. So the Phase 1 network was trained further with each rule in
its self-play games, with 30% of the hands against Hard or Expert. Every
50th checkpoint and the last of each run played the 200 choice deals (600201
to 600400) against Hard with the rule it was trained with
([`results/phase2/choice/`](results/phase2/choice/)).

![Retraining the self-play network](figures/p2_retraining.png)

- At the Phase 1 learning rate (3×10⁻⁴), both runs got worse at once and
  never recovered: the near-finish run fell from −0.85 to between −1.10 and
  −1.37, the always-pass run from −0.92 to between −0.97 and −1.39.
- With the learning rate cut to 5×10⁻⁵ (idea 9, added to the plan before it
  ran), the near-finish run improved at once: every later checkpoint scored
  between −0.51 and −0.08, against −0.85 at the start.
- A control run (idea 10, added after the confirmation and explanatory
  only) repeated the always-pass run at the smaller learning rate. It
  improved just as much: from −0.92 to between −0.38 and −0.16. At the ten
  iterations both runs reached, the two averaged −0.26 and −0.25 levels per
  hand on the same deals ([`results/phase2/choice_summary.json`](results/phase2/choice_summary.json)).
  So once the network stops playing over its partner, the gain comes from
  the gentler continued training, with 30% of hands against Hard and Expert;
  whether it may take over near the finish makes no difference. Phase 3
  (Section 6.7) shows that the smaller learning rate alone explains it.

The pre-registered choice kept the best of the 32 versions it scored (the
control did not join it): iteration 100 of the gentle near-finish run, −0.08 levels per hand on the choice deals
(−0.28 to +0.11), saved as [`models/selfplay-phase2.json`](models/). It still
takes over from a winning partner in 30% of positions where it could, but
only with plays that leave it three plays or fewer from the finish
([`results/phase2/behavior.json`](results/phase2/behavior.json)).

**Deeper search, or search that never takes over.** Searching from 18 cards
instead of 12 (t4) led t1 by +0.14 on the 100 tuning deals, too close to
call, and removing take-over plays from the search (t5) changed nothing
(−0.01). t1 and t4 therefore played 300 more tuning deals, as PHASE2.md
required before they ran ([`results/tuning_table.md`](results/tuning_table.md)):

| Setting | Net levels/hand vs Expert, 400 tuning deals (95% CI) | Paired difference from t1 (95% CI) | Time relative to t1 |
| --- | --- | --- | --- |
| t1 (12 cards) | +0.32 (+0.23 to +0.41) | (chosen) | 1.0x |
| t4 (18 cards) | +0.43 (+0.33 to +0.53) | +0.11 (−0.01 to +0.23) | 3.4x |

The interval includes 0, so t1 stays: searching from 18 cards may help a
little, but at 3.4 times the cost it was not shown to.

**Confirmation on fresh deals.** The chosen versions then played 500 new
duplicate deals (30001 to 30500) at level 2, once, as PHASE2.md specified
([`results/phase2/confirm_table.md`](results/phase2/confirm_table.md)):

| Matchup | Hands | First agent wins (95% CI) | Net levels/hand (95% CI) |
| --- | --- | --- | --- |
| Self-play, Phase 2 vs Hard | 1000 | 45.8% (42.9 to 48.7) | −0.19 (−0.32 to −0.07) |
| Self-play, Phase 1 vs Hard | 1000 | 36.2% (33.3 to 39.1) | −0.79 (−0.92 to −0.67) |
| Self-play, Phase 2 vs Medium | 1000 | 68.6% (65.8 to 71.4) | +0.96 (+0.84 to +1.09) |
| Self-play, Phase 2 vs Expert | 1000 | 17.8% (15.6 to 20.0) | −1.75 (−1.85 to −1.64) |
| Search (t1) vs Expert | 1000 | 55.2% (53.3 to 57.1) | +0.38 (+0.30 to +0.45) |

- **Self-play improved a lot, but still loses to Hard.** Paired deal by deal,
  the Phase 2 version gains 0.60 levels per hand over the Phase 1 network
  against Hard (+0.43 to +0.77). It closes three quarters of the gap to Hard
  on these deals, but its interval stays below 0.
- **The choice was optimistic, as expected.** The kept checkpoint scored
  −0.08 on the 200 choice deals and −0.19 on fresh ones: the best of 32 noisy
  scores looks better than it is, which is why the confirmation used new deals.
- **It also does better against Medium and Expert** than the Phase 1 network
  did in the final evaluation (+0.96 against +0.29, and −1.75 against −2.20),
  though those comparisons are across different deals.
- **Search holds up:** +0.38 against Expert on these deals, as in Phase 1
  (+0.37).

Phase 2 was designed after seeing the Phase 1 results, so these results are
exploratory; they do not replace the pre-registered tests in Section 6.4.

### 6.7 Phase 3: What Made Retraining Work?

*Note, December 25, 2026:* the smaller learning rate is not the whole gain; see
[CORRECTIONS.md](CORRECTIONS.md), 2.

The gentle Phase 2 runs changed two things from Phase 1 training at once:
the smaller learning rate and 30% of hands against Hard or Expert. Phase 3
separated them with two new runs, planned and committed before they trained
([PHASE3.md](PHASE3.md)). It is exploratory, like Phase 2.

**Two by two.** Both new runs continued the Phase 1 network for three hours
with self-play only, one at each learning rate, and were scored exactly as the
Phase 2 runs were: every 50th checkpoint and the last, on the 200 choice deals
(600201 to 600400) against Hard, always passing to a winning partner. Each
run's score on a deal is averaged over iterations 50 to 400, and the runs are
compared deal by deal
([`results/phase3/tables.md`](results/phase3/tables.md)):

| Learning rate | 30% of hands against Hard or Expert | Self-play only |
| --- | --- | --- |
| 3×10⁻⁴ | −1.21 (−1.29 to −1.12), v2b | −1.08 (−1.16 to −1.00), v3b |
| 5×10⁻⁵ | −0.24 (−0.35 to −0.13), v2e | −0.18 (−0.28 to −0.09), v3a |

Net levels per hand against Hard (95% CI). The Phase 1 network itself scores
−0.92 (−1.10 to −0.73) on these deals with the same rule.

![What made retraining work](figures/p3_two_by_two.png)

- **The learning rate explains the whole gain.** Cutting it from 3×10⁻⁴ to
  5×10⁻⁵ is worth 0.93 levels per hand (+0.85 to +1.01), about the same with
  the extra opponents (+0.97) as without them (+0.90).
- **Training against Hard and Expert did not help.** The 30% of hands against
  them cost 0.09 levels per hand against Hard (−0.16 to −0.02), and the
  interaction is near zero (+0.07, −0.05 to +0.19).
- At 3×10⁻⁴, the network got worse whatever it played against: the
  self-play-only run held near its start for 100 iterations (−0.85 and
  −0.86), then fell to between −1.05 and −1.24 and never came back.

So continuing to train the Phase 1 network helped only when each update was
small. A likely reading is that larger steps undid what the network had
already learned faster than the new games could replace it; these runs show
that the step size matters, not why.

**A two-stage choice.** Phase 2 kept the best of 32 checkpoints on 200 deals,
and that score was optimistic (−0.08 there, −0.19 on fresh deals). Phase 3
chose in two stages instead: every scored checkpoint from iteration 50 on of
all six retraining runs (v2b to v2e, v3a and v3b, each with the rule it was
trained with) was ranked on the 200 choice deals, and the best five played 600
more (600401 to 601000):

| Version | Rule | 200 deals | 600 more deals | All 800 deals (95% CI) |
| --- | --- | --- | --- | --- |
| v3a iteration 300 | always pass | +0.08 | −0.08 | −0.04 (−0.14 to +0.06) |
| v3a iteration 50 | always pass | −0.09 | −0.14 | −0.13 (−0.23 to −0.03) |
| v3a iteration 100 | always pass | −0.09 | −0.17 | −0.15 (−0.25 to −0.05) |
| v2d iteration 503 | near-finish, k = 3 | −0.11 | −0.22 | −0.19 (−0.29 to −0.09) |
| v2d iteration 100 (Phase 2) | near-finish, k = 3 | −0.08 | −0.27 | −0.22 (−0.32 to −0.13) |

Every shortlisted version scored worse on the 600 new deals than on the 200
it was picked on, as expected. Iteration 300 of v3a, which had trained on
180,000 more hands than the Phase 1 network, was best over all 800 and is
saved as [`models/selfplay-phase3.json`](models/), played with the always-pass
rule.

**Confirmation on fresh deals.** The chosen version, the Phase 2 version and
the Phase 1 network then played 500 new duplicate deals (40001 to 40500) at
level 2, once, as PHASE3.md specified:

| Matchup | Hands | First agent wins (95% CI) | Net levels/hand (95% CI) |
| --- | --- | --- | --- |
| Self-play, Phase 3 vs Hard | 1000 | 50.4% (47.7 to 53.1) | −0.01 (−0.14 to +0.11) |
| Self-play, Phase 3 vs Medium | 1000 | 70.1% (67.5 to 72.7) | +1.10 (+0.98 to +1.23) |
| Self-play, Phase 3 vs Expert | 1000 | 21.3% (19.0 to 23.6) | −1.53 (−1.65 to −1.42) |
| Self-play, Phase 2 vs Hard | 1000 | 48.0% (45.1 to 50.9) | −0.17 (−0.29 to −0.04) |
| Self-play, Phase 2 vs Medium | 1000 | 69.6% (66.9 to 72.3) | +1.00 (+0.87 to +1.12) |
| Self-play, Phase 2 vs Expert | 1000 | 19.4% (17.1 to 21.7) | −1.65 (−1.76 to −1.55) |
| Self-play, Phase 1 vs Hard | 1000 | 31.9% (29.2 to 34.6) | −0.96 (−1.08 to −0.84) |
| Search (t1) vs Self-play, Phase 3 | 1000 | 81.3% (79.0 to 83.6) | +1.78 (+1.67 to +1.89) |

- **Self-play now plays Hard about evenly:** −0.01 levels per hand, with an
  interval from −0.14 to +0.11. Paired deal by deal, it gains 0.95 over the
  Phase 1 network (+0.78 to +1.11).
- **It is not clearly better than the Phase 2 version.** Paired on the same
  deals, it leads by 0.15 against Hard (−0.01 to +0.31), 0.11 against Medium
  (−0.05 to +0.27) and 0.12 against Expert (−0.02 to +0.26). All three point
  the same way, but each interval includes 0.
- **The Phase 2 result held up** on these new deals: −0.17 against Hard
  (−0.19 in Phase 2), and +0.79 over the Phase 1 network (+0.63 to +0.96).
- **Search still wins easily:** +1.78 levels per hand against the best
  self-play version, which still loses to Expert by 1.53.

Phase 3 was designed after seeing the Phase 2 results, so it is exploratory;
it does not replace the pre-registered tests in Section 6.4.

### 6.8 Phase 4: Averaging, Step Size and Precision

Phase 3 left three loose ends: the chosen checkpoint's score wobbled from one
checkpoint to the next, the learning rate had been tried at only two values,
and the lead over the Phase 2 version was too small to settle on 500 deals.
Phase 4 took them up, planned and committed before it trained
([PHASE4.md](PHASE4.md)). It is exploratory, like Phases 2 and 3.

**Averaging the weights.** A run that continues from one network with small
steps keeps its checkpoints close together, so their weights can be averaged
into one network of the same size and speed ("stochastic weight averaging",
Izmailov et al., 2018). Two averages and the Phase 3 version each played 2,000
new deals (620001 to 622000) against Hard, always passing to a winning
partner ([`results/phase4/tables.md`](results/phase4/tables.md)):

| Version | Net levels/hand vs Hard (95% CI) | Paired gain over the Phase 3 version |
| --- | --- | --- |
| A1: every v3a checkpoint from iteration 50 to the last (572) | −0.06 (−0.13 to +0.00) | +0.11 (+0.03 to +0.19) |
| A2: the same for v3a and v2e together | −0.10 (−0.16 to −0.04) | +0.07 (−0.01 to +0.15) |
| Phase 3 version (v3a iteration 300) | −0.17 (−0.23 to −0.11) | – |

A1 was best and is kept as [`models/selfplay-phase4.json`](models/), played
with the always-pass rule. Averaging needs no more training and no more time
at play.

**Step size.** Two new self-play-only runs, v4a at 1×10⁻⁵ and v4b at
1×10⁻⁴, repeated v3a and v3b in every other setting and were scored the same
way: every 50th checkpoint and the last on the 200 choice deals (600201 to
600400) against Hard, each deal's score averaged over iterations 50 to 400.

| Learning rate | Run | Net levels/hand vs Hard (95% CI) |
| --- | --- | --- |
| 1×10⁻⁵ | v4a | +0.37 (+0.26 to +0.48) |
| 5×10⁻⁵ | v3a | −0.18 (−0.28 to −0.09) |
| 1×10⁻⁴ | v4b | −0.54 (−0.64 to −0.45) |
| 3×10⁻⁴ | v3b | −1.08 (−1.16 to −1.00) |
| – | Phase 1 network, before retraining | −0.92 (−1.10 to −0.73) |

![How small a step continued training needs](figures/p4_step_size.png)

- **Every step down helped.** Paired by deal, 1×10⁻⁵ beat 5×10⁻⁵ by 0.56
  (+0.45 to +0.66), 5×10⁻⁵ beat 1×10⁻⁴ by 0.36 (+0.26 to +0.46), and
  1×10⁻⁴ beat 3×10⁻⁴ by 0.54 (+0.44 to +0.63).
- **At 1×10⁻⁵ the network beat Hard on these deals at every scored
  checkpoint** from iteration 50 to its last, 666 (+0.12 to +0.76), and was
  still rising when training stopped.
- **The trend has not levelled off:** the smallest rate tried was the best,
  so the best rate may be smaller still.

This fits the reading in Section 6.7 that large steps undo what the Phase 1
network knew. But v4a was not a candidate for the kept version, as PHASE4.md
fixed before it trained, and like every run so far it used seed 0 and was
scored on 200 deals that Phases 2 to 4 used for every such comparison. A
version from v4a has not yet played fresh deals.

**Precision.** The kept version, the Phase 3 version and the Phase 2 version
each played the same 5,000 new deals (50001 to 55000) at level 2 against
Hard, Medium and Expert, so every difference between them is paired deal by
deal. With ten times Phase 3's deals, the intervals are about three times
narrower:

| Matchup | Hands | First agent wins (95% CI) | Net levels/hand (95% CI) |
| --- | --- | --- | --- |
| Self-play, Phase 4 vs Hard | 10,000 | 48.7% (47.8 to 49.6) | −0.05 (−0.09 to −0.02) |
| Self-play, Phase 4 vs Medium | 10,000 | 70.5% (69.7 to 71.4) | +1.12 (+1.08 to +1.16) |
| Self-play, Phase 4 vs Expert | 10,000 | 22.2% (21.4 to 22.9) | −1.54 (−1.57 to −1.50) |
| Self-play, Phase 3 vs Hard | 10,000 | 48.3% (47.4 to 49.2) | −0.11 (−0.14 to −0.07) |
| Self-play, Phase 2 vs Hard | 10,000 | 46.5% (45.6 to 47.4) | −0.21 (−0.25 to −0.17) |
| Self-play, Phase 4 vs Self-play, Phase 2 | 10,000 | 52.5% (51.6 to 53.4) | +0.17 (+0.13 to +0.20) |
| Search (t1) vs Self-play, Phase 4 | 1,000 | 84.0% (81.9 to 86.1) | +1.93 (+1.83 to +2.03) |

| Paired gain, same deals | vs Hard | vs Medium | vs Expert |
| --- | --- | --- | --- |
| Phase 4 over Phase 2 | +0.15 (+0.10 to +0.20) | +0.13 (+0.07 to +0.18) | +0.17 (+0.13 to +0.22) |
| Phase 4 over Phase 3 | +0.05 (−0.00 to +0.10) | +0.04 (−0.01 to +0.09) | +0.06 (+0.01 to +0.11) |
| Phase 3 over Phase 2 | +0.10 (+0.05 to +0.15) | +0.09 (+0.04 to +0.14) | +0.11 (+0.07 to +0.16) |

- **The kept version is better than the Phase 2 version,** by 0.15 levels
  per hand against Hard (+0.10 to +0.20), the main comparison PHASE4.md
  named, by similar margins against Medium and Expert, and by 0.17 head to
  head (+0.13 to +0.20).
- **Phase 3's lead over Phase 2 was real.** On 500 deals it was +0.15
  (−0.01 to +0.31); on these 5,000 it is +0.10 (+0.05 to +0.15).
- **Averaging added a little:** 0.05 against Hard (−0.00 to +0.10) and 0.06
  against Expert (+0.01 to +0.11), about half its lead on the 2,000 deals it
  was chosen on (+0.11).
- **Self-play still loses narrowly to Hard,** by 0.05 levels per hand
  (−0.09 to −0.02). The Phase 3 version scores −0.11 here, so its −0.01 on
  500 deals was a little lucky.
- **Search still wins easily:** +1.93 levels per hand against the kept
  version on the first 500 of these deals (50001 to 50500).

**Calibration.** At each of its 209,317 real choices in the 5,000 deals
against Hard, the kept version's predicted result for the move it chose was
logged and compared with how the hand ended for its team. Intervals resample
deals.

![Does the network know how the hand will end?](figures/p4_calibration.png)

- **The predictions are calibrated.** Across the tenths of all predictions,
  the actual results lie close to the diagonal; regressing the result on the
  prediction gives a slope of 0.95 (+0.93 to +0.96), where 1 is perfect, and
  the mean prediction (−0.06) is close to the mean result (+0.02, −0.03 to
  +0.06). Both means weight hands by their number of choices, so they differ
  from the −0.05 per hand above.
- **They sharpen as the hand goes on.** The correlation of prediction and
  result rises from 0.25 with 21 to 27 cards in hand to 0.72 with 1 to 6, and
  the slope from 0.79 to 0.99: early in the hand the network is a little
  overconfident, near the end it is not.

So the network's move scores can be read as expected levels per hand, which
would let a training partner in the web game say how much a move costs, not
only which move it prefers.

**Two checks on the method.** These use data already collected and test
nothing ([`results/validation.md`](results/validation.md)):

- **Playing every deal twice with the seats swapped paid off most where it
  mattered most.** In search against Expert, a deal's two hands are strongly
  anticorrelated (−0.68), so the 500 duplicate deals gave an interval of
  ±0.08 levels per hand where 1,000 independent hands would give ±0.15: the
  precision of 3.1 times as many hands (3.6 at random levels). In the other
  matchups the saving was 1.0 to 1.3 times.
- **A tree model sees no more in the deal than the logistic regression of
  A4.** With the same features and folds, gradient-boosted trees scored an
  AUC of 0.690 against 0.702 and were worse in all five folds, so the deal's
  signal in these features is close to additive.

Phase 4 was designed after seeing the Phase 3 results, so it is exploratory;
it does not replace the pre-registered tests in Section 6.4.

### 6.9 Phase 5: More Seeds, Network-Guided Search and Play Style

After Phase 4, the main training finding still rested on one seed, the two
agents had only been studied apart, and only the Phase 1 network's play style
had been measured. Phase 5 took these up, planned and committed before it
trained or played ([PHASE5.md](PHASE5.md)). It is exploratory, like Phases 2
to 4.

**Seeds.** Phase 3's finding, that continuing to train the Phase 1 network at
learning rate 5×10⁻⁵ instead of 3×10⁻⁴ is worth about 0.9 levels per hand
against Hard, rested on one run per setting. Four new runs repeated v3a and
v3b exactly except for the seed, which sets the training deals, the
exploration moves and the order in which the learner samples its buffer. Each
was scored as v3a and v3b were: every 50th checkpoint and the last on the 200
choice deals (600201 to 600400) against Hard, each deal's score averaged over
iterations 50 to 400 ([`results/phase5/tables.md`](results/phase5/tables.md)):

| Seed | 5×10⁻⁵ | 3×10⁻⁴ | 5×10⁻⁵ minus 3×10⁻⁴, paired (95% CI) |
| --- | --- | --- | --- |
| 0 (v3a, v3b) | −0.18 (−0.28 to −0.09) | −1.08 (−1.16 to −1.00) | +0.90 (+0.80 to +1.00) |
| 1 (v5a, v5b) | −0.19 (−0.28 to −0.09) | −1.07 (−1.16 to −0.98) | +0.88 (+0.78 to +0.98) |
| 2 (v5c, v5d) | −0.19 (−0.29 to −0.10) | −1.11 (−1.19 to −1.02) | +0.91 (+0.81 to +1.01) |
| All three | – | – | +0.90 (+0.83 to +0.96) |

![Does the learning-rate effect hold for other training seeds?](figures/p5_seed.png)

- **The finding replicates for each new seed:** every interval lies well
  above 0, and the three effects, +0.90, +0.88 and +0.91, lie within 0.04
  of one another. Averaged over the three seeds, the smaller rate is worth
  +0.90 levels per hand (+0.83 to +0.96).
- **Seeds barely matter here.** The effect's standard deviation across the
  three seeds is 0.02 levels per hand, a fifth of the ±0.10 that the 200
  scoring deals allow, so Phase 3's interval, which covered only the deals,
  did not miss much by ignoring the luck of training. All three seeds were
  scored on the same deals, so this spread is the luck of training alone.
- **Single checkpoints still wobble.** Within a run, scores on these deals
  jump by up to half a level per hand from one checkpoint to the next
  (left panel), which is why each run is scored over iterations 50 to 400 and why Phase 4 averaged
  weights rather than picking one checkpoint.

**Network-guided search.** Two variants of the search agent t1 each changed
one thing, using the Phase 4 network: in S1 the network's two highest-scoring
moves join the candidates search compares, and in S2 the network, always
passing to a winning partner, finishes every simulated hand instead of
Expert. Each played Expert on 1,000 new duplicate deals (60001 to 61000),
from the same sampled deals:

| Agent | Net levels/hand vs Expert (95% CI) | Paired gain over t1 | Left Expert's pick | Seconds per hand |
| --- | --- | --- | --- | --- |
| Search t1 | +0.36 (+0.30 to +0.41) | – | 1,506 times | 5.05 |
| S1: the network proposes two candidates | +0.35 (+0.30 to +0.41) | −0.00 (−0.02 to +0.01) | 1,534, of which 58 for a network move | 5.10 |
| S2: the network finishes the simulated hands | +0.25 (+0.20 to +0.31) | −0.10 (−0.17 to −0.04) | 1,787 | 4.40 |

- **Search beats Expert again,** by 0.36 levels per hand on new deals, as in
  Phase 1 (+0.37) and Phase 2 (+0.38).
- **The network's proposals add nothing.** In 2,000 hands search took a move
  that only the network had proposed 58 times, once in every 1,250
  decisions, and the result is the same as t1's to within 0.02.
- **Network rollouts make search worse,** by 0.10 levels per hand (−0.17 to
  −0.04), as PHASE5.md expected: a network that loses to Expert by 1.5
  levels per hand is a worse model of how a hand plays out, and with it
  search leaves Expert's pick more often (1,787 times against 1,506) and
  less wisely. With two variants tested, this interval clearly excludes 0;
  S1's does not.
- **Times are comparable only with each other.** The three ran one after
  another with four games at once on a four-core machine, about twice the
  2.5 seconds per hand measured on an idle machine in Section 6.3. Network
  rollouts were 13% faster than Expert's.

So the network and search do not combine on a laptop budget: what search
needs from a rollout policy is accuracy, and Expert is the more accurate
player.

**Play style.** As in Section 6.5, Expert played all four seats of 300 deals
(200001 to 200300), and at each of its 15,271 real choices every agent said
what it would play. Intervals come from a bootstrap over deals:

| Agent | Same choice as Expert | Plays over a winning partner | Passes when following | Bombs when following | Leads a bomb |
| --- | --- | --- | --- | --- | --- |
| Expert | 100% | 0.0% | 58.1% (56.9 to 59.2) | 5.9% (5.5 to 6.2) | 0.1% (0.0 to 0.2) |
| Hard | 48.2% (47.4 to 49.1) | 0.0% | 23.7% (23.2 to 24.2) | 28.5% (27.5 to 29.6) | 0.3% (0.1 to 0.5) |
| Search (t1) | 96.4% (96.0 to 96.8) | 2.4% (1.8 to 3.1) | 57.6% (56.4 to 58.6) | 6.2% (5.9 to 6.6) | 0.8% (0.5 to 1.2) |
| Phase 1 network, as trained | 30.4% (29.4 to 31.3) | 71.4% (69.5 to 73.2) | 21.3% (20.4 to 22.3) | 43.2% (41.6 to 44.8) | 3.9% (3.1 to 4.8) |
| Phase 1 network, always pass | 43.2% (42.4 to 44.0) | 0.0% | 38.3% (37.4 to 39.2) | 32.8% (31.5 to 34.0) | 3.9% (3.1 to 4.8) |
| Phase 2 version (near-finish rule) | 36.9% (36.0 to 37.9) | 29.9% (27.7 to 32.0) | 26.7% (25.7 to 27.6) | 41.2% (39.6 to 42.6) | 5.1% (4.2 to 6.0) |
| Phase 3 version (always pass) | 43.1% (42.3 to 43.9) | 0.0% | 33.4% (32.6 to 34.2) | 35.9% (34.7 to 37.1) | 4.2% (3.4 to 5.1) |
| Phase 4 version (always pass) | 43.3% (42.6 to 44.1) | 0.0% | 33.3% (32.6 to 34.1) | 35.2% (34.0 to 36.4) | 3.6% (2.8 to 4.4) |

![How each agent plays at Expert's positions](figures/p5_play_style.png)

- **Section 6.5's finding holds on three times the positions:** the Phase 1
  network plays over a winning partner 71% of the time (69.5% to 73.2%).
- **Continued training made the network stronger without making it more like
  Expert.** Against the Phase 1 network with the same always-pass rule, on the
  same positions, the Phase 4 version agrees with Expert just as often (+0.1
  points, −0.6 to +0.7), passes less when following (−5.0 points, −5.7 to
  −4.2) and bombs more (+2.4 points, +1.6 to +3.2). Yet against Hard it
  scores −0.05 on fresh deals, where the Phase 1 network with the same rule
  scored −0.92 on the choice deals. Agreement with Expert is not a measure of
  strength: Hard agrees with Expert more often than any network and still
  loses to it by 1.10 levels per hand (Section 6.4).
- **Every network bombs far more than Expert.** When following, the networks
  bomb at 33% to 43% of positions against Expert's 6% and Hard's 29%, and
  they lead a bomb 30 to 50 times as often as Expert. Search, which keeps
  Expert's pick unless a rollout shows clearly better, plays almost exactly
  like Expert (96% agreement).

Phase 5 was designed after seeing the Phase 4 results, so it is exploratory;
it does not replace the pre-registered tests in Section 6.4.

### 6.10 Phase 6: Smaller Steps, on Fresh Deals and Other Seeds

Phase 4 found that every smaller learning rate did better, with the smallest,
1×10⁻⁵, beating Hard on the choice deals; but no version of that run had
played fresh deals, and like every step-size run it used one seed. Phase 6
took these up, planned and committed before it trained or played
([PHASE6.md](PHASE6.md)). It is exploratory, like Phases 2 to 5.

**The average of v4a on fresh deals.** A3 is the mean of the weights of every
saved v4a checkpoint from iteration 50 to its last (63 networks, 50 to 666),
built exactly as the Phase 4 version was built from v3a and played with the
always-pass rule. It was the only candidate, so nothing was chosen on these
deals, and it is kept as [`models/selfplay-phase6.json`](models/) whatever
the result. A3 and the Phase 4 version each played the same 5,000 new deals
(55001 to 60000) at level 2 against Hard, Medium and Expert, so every
difference is paired deal by deal
([`results/phase6/tables.md`](results/phase6/tables.md)):

| Matchup | Hands | First agent wins (95% CI) | Net levels/hand (95% CI) |
| --- | --- | --- | --- |
| Self-play, Phase 6 (A3) vs Hard | 10,000 | 57.2% (56.3 to 58.0) | +0.43 (+0.39 to +0.47) |
| Self-play, Phase 6 (A3) vs Medium | 10,000 | 78.8% (78.1 to 79.6) | +1.57 (+1.53 to +1.60) |
| Self-play, Phase 6 (A3) vs Expert | 10,000 | 31.2% (30.4 to 32.1) | −0.99 (−1.03 to −0.95) |
| Self-play, Phase 4 vs Hard | 10,000 | 48.2% (47.3 to 49.1) | −0.08 (−0.12 to −0.05) |
| Self-play, Phase 4 vs Medium | 10,000 | 70.3% (69.5 to 71.2) | +1.11 (+1.07 to +1.14) |
| Self-play, Phase 4 vs Expert | 10,000 | 22.1% (21.3 to 22.8) | −1.54 (−1.58 to −1.50) |
| Self-play, Phase 6 (A3) vs Self-play, Phase 4 | 10,000 | 60.6% (59.7 to 61.5) | +0.59 (+0.55 to +0.63) |
| Search (t1) vs Self-play, Phase 6 (A3) | 1,000 | 72.8% (70.3 to 75.3) | +1.26 (+1.15 to +1.37) |

| A3 minus the Phase 4 version, same deals | Levels/hand (95% CI) |
| --- | --- |
| vs Hard | +0.51 (+0.46 to +0.57) |
| vs Medium | +0.46 (+0.41 to +0.51) |
| vs Expert | +0.55 (+0.50 to +0.60) |

- **A3 is stronger than the Phase 4 version,** by 0.51 levels per hand
  against Hard (+0.46 to +0.57), the main comparison PHASE6.md named, by
  similar margins against Medium and Expert, and by 0.59 head to head (+0.55
  to +0.63). The smaller learning rate's lead on the choice deals (+0.56 for
  v4a over v3a) carried over to fresh deals almost whole.
- **Self-play now beats Hard:** A3 scores +0.43 levels per hand against it
  (+0.39 to +0.47) and wins 57% of hands. The Phase 4 version scores −0.08
  here, close to its −0.05 on deals 50001 to 55000.
- **It still loses to Expert,** by 0.99 levels per hand (−1.03 to −0.95),
  though that is 0.55 less than the Phase 4 version and 1.21 less than the
  Phase 1 network (−2.20 on the pre-registered deals).
- **Search still wins easily,** by 1.26 levels per hand against A3 on the
  first 500 of these deals (55001 to 55500), against 1.93 over the Phase 4
  version on other deals in Section 6.8.

**Seeds.** Two new runs at 1×10⁻⁵, v6a and v6b, repeated v4a with seeds 1
and 2, so each pairs with the Phase 5 run at 5×10⁻⁵ that shares its seed and
training deals (v5a and v5c). All were scored as before: every 50th
checkpoint and the last on the 200 choice deals (600201 to 600400) against
Hard, each deal's score averaged over iterations 50 to 400:

| Seed | 1×10⁻⁵ | 5×10⁻⁵ | 1×10⁻⁵ minus 5×10⁻⁵, paired (95% CI) |
| --- | --- | --- | --- |
| 0 (v4a, v3a) | +0.37 (+0.26 to +0.48) | −0.18 (−0.28 to −0.09) | +0.56 (+0.45 to +0.66) |
| 1 (v6a, v5a) | +0.36 (+0.25 to +0.47) | −0.19 (−0.28 to −0.09) | +0.55 (+0.44 to +0.66) |
| 2 (v6b, v5c) | +0.35 (+0.24 to +0.45) | −0.19 (−0.29 to −0.10) | +0.54 (+0.43 to +0.65) |
| All three | – | – | +0.55 (+0.48 to +0.62) |

- **The Phase 4 finding replicates for both new seeds:** each interval lies
  well above 0, and every run at 1×10⁻⁵ beats Hard on these deals.
- **Seeds barely matter here either.** The effect's standard deviation across
  the three seeds is 0.01 levels per hand, against 0.02 for 5×10⁻⁵ against
  3×10⁻⁴ in Phase 5, and at each of the two rates the three runs land within
  0.03 of one another.

**Smaller still.** Two more runs halved the rate again, to 5×10⁻⁶: v6c with
seed 0 and v6d with seed 1, each paired with the run at 1×10⁻⁵ that shares its
seed and training deals (v4a and v6a), and scored the same way:

| Seed | 5×10⁻⁶ | 1×10⁻⁵ | 5×10⁻⁶ minus 1×10⁻⁵, paired (95% CI) |
| --- | --- | --- | --- |
| 0 (v6c, v4a) | +0.37 (+0.26 to +0.47) | +0.37 (+0.26 to +0.48) | −0.01 (−0.11 to +0.10) |
| 1 (v6d, v6a) | +0.41 (+0.30 to +0.52) | +0.36 (+0.25 to +0.47) | +0.05 (−0.06 to +0.16) |
| Both | – | – | +0.02 (−0.06 to +0.10) |

![How small should the learning rate be?](figures/p6_learning_rate.png)

*Note, December 25, 2026:* later in training the slower rate was ahead, so this
is open; see [CORRECTIONS.md](CORRECTIONS.md), 1.

- **The gain from smaller steps has levelled off.** Halving the rate again
  changed the score by +0.02 levels per hand over the two seeds, and that
  interval covers 0, as does each seed's; in the terms PHASE6.md set, the
  trend has levelled off within what 200 deals can show. The interval allows
  a further gain of at most about 0.1 levels per hand, against 0.55 for the
  step from 5×10⁻⁵ to 1×10⁻⁵ (right panel).
- **Both runs at 5×10⁻⁶ beat Hard on these deals,** like every run at
  1×10⁻⁵, and the two lie 0.04 apart, so seeds matter as little here. Over
  the five rates tried, the score rises steadily as the rate falls from
  3×10⁻⁴ to 1×10⁻⁵ and then flattens (left panel). No network at 5×10⁻⁶ was
  averaged or played on fresh deals, so A3 stays the kept version.

Phase 6 was designed after seeing the Phase 4 results, so it is exploratory;
it does not replace the pre-registered tests in Section 6.4.

## 7. Narrowed Research Questions

1. **On a laptop budget, which buys more playing strength over a hand-tuned
   Guandan AI: search at play time or self-play training?** Measured as net
   levels per hand against Expert, and head to head, on 500 duplicate deals.
2. **How much of a Guandan hand does the deal decide?** Measured by how well the
   dealt cards alone predict the winner out of sample (AUC), and by which
   features of the deal carry that signal.

## 8. Deliverables

- **Code and data:** this repository,
  [LindenWang1/guandan-model](https://github.com/LindenWang1/guandan-model).
  Every result is reproducible from a seed with the commands in the
  [README](README.md), and the tests run on every push.
- **Report:** this document, with the evaluation plan committed before the
  final games ([PREREGISTRATION.md](PREREGISTRATION.md)) and every number
  traceable to a file in [`results/`](results/).
- **Presentation:** a short talk built on Figures E1, E2 and A4, the two
  Phase 2 figures, the Phase 3 figure, the two Phase 4 figures, the two
  Phase 5 figures and the Phase 6 figure: the question, the two methods, the
  head-to-head results, when to take over from a partner, what made
  retraining work, how small its steps need to be, whether that holds for
  other seeds, how the network plays, and what the deal analysis says about
  luck.
- **Trained models:** [`models/selfplay.json`](models/) (Phase 1),
  [`models/selfplay-phase2.json`](models/) (Phase 2, played with the
  near-finish rule), [`models/selfplay-phase3.json`](models/) (Phase 3),
  [`models/selfplay-phase4.json`](models/) (Phase 4) and
  [`models/selfplay-phase6.json`](models/) (Phase 6, the strongest version
  and the only one that beats Hard), the last three played with the
  always-pass rule, about 0.9 MB each. All five run in the same JavaScript
  engine as the website and could become playable opponents there.

## Limitations

*Added December 25, 2026:* this report covers the talk's results and is kept as
it was, with notes where a later review corrected a conclusion
([CORRECTIONS.md](CORRECTIONS.md)). The whole-match work since is in
[ml/MATCHES.md](ml/MATCHES.md), [ml/SEARCH.md](ml/SEARCH.md) and
[benchmark/README.md](benchmark/README.md).

- **Small training budget.** The self-play agent trained for 5 hours on 3 CPU
  cores (15 core-hours), against roughly 115,000 core-hours plus a GPU for
  DanZero, and the Phase 2, 3, 4 and 6 versions add only 60,000, 180,000,
  343,200 and 399,600 more hands. Its results say what Deep Monte Carlo
  achieves on a laptop, not what the method can reach.
- **One family of opponents.** Every opponent is one of the game's own AIs, and
  the search agent uses Expert inside its simulations. Beating Expert shows an
  improvement over Expert, not strength against people or against other
  programs. No human games were played.
- **Search assumes nothing about hidden cards.** Each sampled deal is drawn
  uniformly from the unseen cards; the agent does not infer what an opponent
  holds from how they have played. Determinized search also assumes it would
  know every hand when choosing later moves, a known weakness of the method.
- **Single hands, not matches.** Each hand is the first hand of a fresh match
  at a fixed level, so there is no tribute and no match strategy. Net levels
  per hand is a proxy for match wins, not a measurement of them.
- **Few tuning and choice deals.** Search settings were compared on 100
  tuning deals (400 for the second look at t4), and Phase 2 chose among 32
  self-play versions on 200 deals, so close choices are noisy and the kept
  version looks better on those deals than it is (−0.08 there, −0.19 on fresh
  deals). Phase 3's two-stage choice shrank that gap but did not remove it
  (+0.08 on the first 200 deals, −0.04 over all 800, −0.01 on 500 fresh
  deals and −0.11 on 5,000), and Phase 4's averaging kept about half its
  lead on fresh deals (+0.11 on its 2,000 choice deals, +0.05 on 5,000 fresh
  ones). The evaluations on fresh deals measure the chosen versions without that
  selection bias.
- **Some of why retraining helped rests on one seed per run.** Phase 5
  repeated 5×10⁻⁵ against 3×10⁻⁴ with two more training seeds, and Phase 6
  repeated 1×10⁻⁵ against 5×10⁻⁵, and both held. The other runs were each
  trained once, from the same network, and every run was scored only
  against Hard on the same 200 deals; training against Hard and Expert might
  still help against Expert. Phases 2 to 6 were each designed after seeing
  the results before them.
- **The deal analysis describes Expert's play.** The game logs are Expert
  playing itself, so A1 to A4 describe how Expert plays, and the deal's share
  of the outcome could differ between stronger or weaker players.
