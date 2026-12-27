# Beating DanZero without its network

*December 25 and 26, 2026.* Four agents, all built on the web game's hand-tuned Expert and none on DanZero's network, games or code:

- the **tuned Expert** keeps Expert's way of choosing a move and changes the numbers in it. It has no network and does not think
  ahead;
- **deep search** thinks ahead over the tuned Expert, from the first card, with compiled play-outs and better guesses of the hidden hands;
- the **refined Expert** is the tuned Expert with a small network that adjusts its score for each move, trained by self-play. It does not
  think ahead either;
- **refined search** is deep search with the refined Expert in place of the tuned one.

In whole matches on OpenGuanDan, by plans committed before the first match ([deep-preregistration.md](../benchmark/deep-preregistration.md),
[refined-preregistration.md](../benchmark/refined-preregistration.md)):

| Agent | Thinks ahead | Network | Against DanZero | Hard bots |
| --- | --- | --- | --- | --- |
| Refined search | yes | small, and one to guess hands | 95.2% (93.2 to 97.0) | 99.9% (99.6 to 100.0) |
| Deep search | yes | one to guess hands | 87.0% (84.0 to 89.8) | 98.5% (97.6 to 99.3) |
| Refined Expert | no | small | 84.2% (82.0 to 86.4) | 98.4% (97.9 to 98.8) |
| Tuned Expert | no | none | 61.6% (58.8 to 64.3) | 94.2% (93.4 to 95.0) |
| DanZero | no | 1.3 million numbers | (itself) | 91.6% (90.8 to 92.5) |
| Expert with its planned tribute return, before all this | no | none | 7.0% (5.1 to 9.6) | 71.5% (69.7 to 73.3) |

Win rates with 95% intervals. The search agents played 500 matches against DanZero and 250 against each of the bots `ai2`, `ai3` and `ai7`, the others 1,000 against
each opponent, Expert 500. The plans' outcomes and every opponent apart are in [benchmark/README.md](../benchmark/README.md). In short:

- All four beat DanZero.
- The network is worth +22.6 (+19.1 to +26.1) points against DanZero over the tuned Expert, on the same deals.
- Refined search wins +8.2 (+4.8 to +11.6) points more than deep search. The two differ in the network, in the hand-guessing model trained on its games and in the moves
  they try, and these were not tested apart.
- Search still adds to it: +12.0 (+8.4 to +15.8) points against DanZero over the refined Expert alone.

## 1. A compiled Expert

The search spends nearly all its time playing hands out with Expert. `agents/kernel/rollout.c` is that Expert over card counts instead of
card objects, compiled to WebAssembly. It plays the engine's Expert move for move: `tests/rollout.test.mjs` compares whole hands and
single choices, card for card. A hand takes about 0.1 ms, 20 to 70 times less than in JavaScript, depending on how busy the machine is. That changed what was affordable: 128 dealt hands
instead of 16, from the first card instead of the last 20, and thousands of whole hands per second for tuning.

## 2. The tuned Expert

Expert scores a move by a plan for the cards left (how many plays, which bombs and high cards) and by the state of the table. The 19
numbers in it were set by hand. `agents/tune_expert.mjs` sets them by evolution (separable CMA-ES, which keeps a mean and a spread for every number): each generation draws 24 or 32
variants, plays them all on the same 2,080 fresh deals from both sides, against Expert and against up to two earlier versions of itself,
and moves toward the better half. DanZero takes no part in this. It did serve to judge the versions: when to stop and which one to
keep were decided on practice hands against it.

Expert's form was also too narrow, so 46 terms were added, each switched off at 0. What changed most, measured in plays (what one more
play needed to empty the hand costs):

- **A bomb kept back is worth 4.4 plays,** up from 0.9. Following with one gets cheap once an opponent has 16 cards or fewer, where Expert waits for 6.
- **Letting an opponent with 6 cards or fewer win the trick** costs nearly twice as much, 5.7 plays instead of 3.0 (less for each card it holds).
- **Passing when the partner has already passed** costs 2 plays: nobody else on the side can take the trick. Expert ignored this.
- **It may take a trick from its partner** when the partner's play is low, which Expert never does except to go out.
- **Loose single cards of 10 or lower** cost half a play extra, since they are hard to get rid of.
- **With one play left after this one,** a play nobody can beat is worth 1.4 plays when leading and 1 when following.

It took three rounds, each starting from the last and with more terms: 39, 56 and 55 generations, 30 minutes on 4 cores in all. In the
tuner's own games the tuned Expert beats Expert by about 1.1 levels per hand. A round's gain over its own earlier versions was still
growing when it was stopped, but its gain against DanZero had levelled off (+0.03 levels per hand for the third round, standard error
0.04; [practice.md](../results/tuning/deep/practice.md)). The published numbers (`models/deep/weights.json`) are the mean at generation 53 of the third round, the
version played on the practice hands; the record goes on to 55. In tribute it returns the card that hurts Expert's own plan least, like "Expert with the planned return".

The records are in `results/tuning/deep/evolution-1` to `-3`. They do not replay exactly: the first two rounds ran on earlier versions of
the code, before all the terms existed.

## 3. Deep search

At each choice (`agents/deepsearch.mjs`):

1. **Candidates:** the tuned Expert's pick and 20 more: passing, when there is a trick to beat, and the moves that leave the best plans.
2. **Deals:** 1,024 deals of the hidden cards from a hand-guessing model like step 5's ([SEARCH.md](SEARCH.md)), trained on 1.8 million positions of the
   tuned Expert's games. Its loss on held-out games (how surprised it is by the true hands, lower is better) is 1.043, against 1.071 for step 5's model and 1.290 for even dealing.
3. **Reading the plays:** each deal is weighed by how likely the tuned Expert, in each other seat, was to play and pass as that seat
   did. The search draws its 128 deals by these weights.
4. **Play-outs:** every candidate in the first 32 deals, then the better half in 64, and so on.
5. **The choice:** the best candidate, if it beats the tuned Expert's pick by two standard errors, counted as if the 128 deals were
   independent. They are not quite, since a deal can be drawn twice and the weights are uneven, so the real bar is lower, about 1.4 to 2. A result counts by the chance of winning
   the match it leaves (`agents/matchvalue.mjs`): at A, first place with the partner last wins nothing.

What the practice hands showed ([results/tuning/deep/practice.md](../results/tuning/deep/practice.md); a few hundred hands per version, so small differences there mean little):

- **Reading the plays seems to help, against DanZero too,** although DanZero does not play like the tuned Expert: 0.17 levels per hand, standard error 0.10, and 0.20 (0.09) in
  the earlier runs that settled the choice (`ml/practice_table.py` says how they differ). The weighed deals put about
  3 more of every 100 hidden cards in the right hand (1 more early in a hand, 5 more in the last cards), in a reviewer's count over 375 positions.
- **It must not be trusted fully.** The hand-guessing model has already seen the same plays, so they count twice, and the tuned Expert is only a stand-in for
  the other players. Taken as they come, the weights are typically worth about 9 deals, and in one position of seven 2 or fewer. The search then plays as if it saw the cards, and lost 1.5 levels per hand. The
  weights are therefore evened out until they are worth at least 128 deals.
- **Leaving the base pick for any higher mean loses 0.4 levels** against asking for a standard error. This is the winner's curse, which the first search was already
  guarded against: the best of many noisy estimates is mostly the luckiest.
- **More deals than 128 added nothing visible.** What is left is not noise but the method: each simulated player acts on one
  dealt hand at a time, and the play-outs are Expert's.

## 4. The refined Expert

The tuned Expert's score has one form for every situation. A small network now adds to it: 86 numbers about the table and 36 about each move, 64
and 16 hidden numbers, 8,929 weights in all, against DanZero's 1.3 million. It sees only the moves Expert rates best (up to 24, and passing), and never anything hidden.
It is small so that it can run inside the play-outs, where a hand takes 0.25 to 0.4 ms with it.

It learns from self-play (`agents/harvest.mjs`, `ml/train_refiner.py`). At 40% of the choices in a self-play hand, *every* move considered is played
out once from the real position by the current policy, and the levels each one won are recorded. For training, the scores are turned into chances of playing
each move, the higher the score the likelier (a softmax), and the network is changed so that the levels won on average by those chances go up. One play-out says little, but its noise does not depend on the network, so over 4 million choices it
averages out, and comparing the moves of one position on the same hidden cards takes most of the luck of the deal away. A round makes 4 million such choices with the last
network and trains on them (from the fourth round on, with the round before); there were five rounds, about 40 minutes each on 4 cores.

| Round | Against the round before | Against the tuned Expert | Against DanZero |
|---:|---|---|---|
| 1 | | | +0.49 (0.04) |
| 2 | +0.13 (0.01) | +0.47 (0.01) | +0.61 (0.04) |
| 3 | +0.10 (0.01) | +0.50 (0.01) | +0.71 (0.04) |
| 4 | +0.08 (0.01) | +0.57 (0.01) | +0.80 (0.04) |
| 5 | +0.03 (0.01) | +0.62 (0.01) | +0.80 (0.04) |

Levels per hand (standard error); the tuned Expert scores +0.27 against DanZero on the same practice hands. The first round was not played against the tuned Expert.
Neither the training hands nor these have tribute, which the scored matches do. In the third round the network got twice the hidden numbers and
more inputs: what every seat has passed on, and the hidden cards rank by rank. Training stopped after the fifth, which gained little against the round before and nothing against DanZero. So a policy that
does not think ahead comes level with deep search on practice hands (0.02 lower, standard error 0.08, on the 400 deals both played), at a thousandth of the computation there.

The records are in `results/tuning/deep/refiner`; `ml/refine_deep.sh` holds the steps.

## 5. Refined search

The refined Expert takes the tuned Expert's place in deep search, in three ways: it plays all four seats in the play-outs, it judges how likely each
play and pass so far was, and the candidates are its pick and its next eight moves (eight was set without a test, to spend the play-outs on fewer moves). The hand-guessing model is trained anew on 2.9 million positions of its games
(held-out loss 1.009, against 1.025 for deep search's model on the same games).

On the practice hands it scores +1.24 (0.08) against DanZero over 240 deals, 0.39 (0.10) more than deep search on the same deals and 0.51 (0.10) more than the
refined Expert without search. With 256 deals per choice instead of 128 it scored no more (+1.10, 0.08), as before. A trial on the third round's network, with
deep search's hand-guessing model, had scored +1.11 (0.11) over 120. No other version was played.

## 6. What could make these results wrong

- **Chosen on DanZero.** The versions were compared on practice hands against DanZero, so the agent was selected against it. The scored matches use other deals, and the
  plans were committed first ([deep-preregistration.md](../benchmark/deep-preregistration.md), [refined-preregistration.md](../benchmark/refined-preregistration.md)).
- **Unequal thinking time.** The two search agents use far more computation per move than DanZero. The tuned and refined Experts use less than DanZero, which runs a network 150 times the size over every legal move.
- **DanZero played wrongly.** It runs from its authors' own files and client. Its win rates against the bots agree with its paper only in part: within 7 points on six bots, but 10 to 12 points higher here on `ai1`
  and `ai4`. Our own port of its client gives the same values and choices ([benchmark/README.md](../benchmark/README.md)).
- **Seeing hidden cards.** A test changes the real hidden hands and checks that the choice stays the same. In the benchmark the agent only ever receives its own seat's messages.
- **Which part does it.** The match values were taken from the rules and never tested against plain levels, and the scored matches test the whole agent only.
- **A misread pass.** The engine keeps the plays of a hand but not the passes, and one case is unclear: a player goes out and the partner plays next. The agents take
  that as everyone passing and the partner leading. The tuned and refined Experts sometimes play over their partner's last play instead, in about 6% of hands,
  and then the refined agents and both hand-guessing models see a pass that never happened. A reviewer found 1,634 such decisions in 4,000 hands of the refined Expert, and
  the true history would have changed 4 of them. For the search the effect was not measured. The agents were scored as they are.
- **One opponent.** Beating DanZero here says nothing sure about people or about later, stronger programs, which were not available to play.
