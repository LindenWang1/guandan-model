# Beating DanZero without its network

*December 25 and 26, 2026.* Four agents, all built on the web game's hand-tuned Expert and none on DanZero's network, games or code:

- the **tuned Expert** keeps Expert's way of choosing a move and changes the numbers in it. It has no network and does not think
  ahead;
- **deep search** thinks ahead over the tuned Expert, from the first card, with compiled play-outs and better guesses of the hidden hands;
- the **refined Expert** is the tuned Expert with a small network that adjusts its score for each move, trained by self-play. It does not
  think ahead either;
- **refined search** is deep search with the refined Expert in place of the tuned one.

RESULTS_HERE

## 1. A compiled Expert

The search spends nearly all its time playing hands out with Expert. `agents/kernel/rollout.c` is that Expert over card counts instead of
card objects, compiled to WebAssembly. It plays the engine's Expert move for move: `tests/rollout.test.mjs` compares whole hands and
single choices, card for card. A hand takes about 0.1 ms, 20 to 50 times less than in JavaScript. That changed what was affordable: 128 dealt hands
instead of 16, from the first card instead of the last 20, and thousands of whole hands per second for tuning.

## 2. The tuned Expert

Expert scores a move by a plan for the cards left (how many plays, which bombs and high cards) and by the state of the table. The 19
numbers in it were set by hand. `agents/tune_expert.mjs` sets them by evolution (separable CMA-ES): each generation draws 24 or 32
variants, plays them all on the same 2,080 fresh deals from both sides, against Expert and against up to two earlier versions of itself,
and moves toward the better half. DanZero takes no part in this. It did serve to judge the versions: when to stop and which one to
keep were decided on practice hands against it.

Expert's form was also too narrow, so 46 terms were added, each switched off at 0. What changed most, measured in plays (what one more
play needed to empty the hand costs):

- **A bomb kept back is worth 4.4 plays,** up from 0.9. Playing one gets cheap once an opponent has 16 cards or fewer, where Expert waits for 6.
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

1. **Candidates:** the tuned Expert's pick, the 20 moves that leave the best plans, and passing.
2. **Deals:** 1,024 deals of the hidden cards from a hand-guessing model like step 5's ([SEARCH.md](SEARCH.md)), trained on 1.8 million positions of the
   tuned Expert's games. Its loss on held-out games is 1.043, against 1.071 for step 5's model and 1.290 for even dealing.
3. **Reading the plays:** each deal is weighed by how likely the tuned Expert, in each other seat, was to play and pass as that seat
   did. The search draws its 128 deals by these weights.
4. **Play-outs:** every candidate in the first 32 deals, then the better half in 64, and so on.
5. **The choice:** the best candidate, if it beats the tuned Expert's pick by two standard errors, counted as if the 128 deals were
   independent. They are not quite, since a deal can be drawn twice and the weights are uneven, so the real bar is lower, about 1.4 to 2. A result counts by the chance of winning
   the match it leaves (`agents/matchvalue.mjs`): at A, first place with the partner last wins nothing.

What the practice hands showed ([results/tuning/deep/practice.md](../results/tuning/deep/practice.md); a few hundred hands per version, so small differences there mean little):

- **Reading the plays helps, against DanZero too,** although DanZero does not play like the tuned Expert: about 0.2 levels per hand. The weighed deals put about
  3 more of every 100 hidden cards in the right hand (1 more early in a hand, 5 more in the last cards), in a reviewer's count over 375 positions.
- **It must not be trusted fully.** The hand-guessing model has already seen the same plays, so they count twice, and the tuned Expert is only a stand-in for
  the other players. Taken as they come, the weights are typically worth about 9 deals, and in one position of seven 2 or fewer. The search then plays as if it saw the cards, and lost 1.5 levels per hand. The
  weights are therefore evened out until they are worth at least 128 deals.
- **Leaving the base pick for any higher mean loses 0.4 levels** against asking for a standard error. This is the winner's curse the first search was
  already guarded against.
- **More deals than 128 added nothing visible.** What is left is not noise but the method: each simulated player acts on one
  dealt hand at a time, and the play-outs are Expert's.

## 4. The refined Expert

The tuned Expert's score has one form for every situation. A small network now adds to it: 86 numbers about the table and 36 about each move, 64
and 16 hidden numbers, 8,929 weights in all, against DanZero's 1.3 million. It sees only the moves Expert rates best (up to 24, and passing), and never anything hidden.
It is small so that it can run inside the play-outs, where it takes about 0.25 ms a hand.

It learns from self-play (`agents/harvest.mjs`, `ml/train_refiner.py`). At 40% of the choices in a self-play hand, *every* move considered is played
out once from the real position by the current policy, and the levels each one won are recorded. The scores make a softmax policy, and training raises
that policy's expected levels directly. One play-out says little, but its noise does not depend on the network, so over 4 million choices it
averages out, and comparing the moves of one position on the same hidden cards takes most of the luck of the deal away. A round makes 4 million such choices with the last
network and trains on them (from the fourth round on, with the round before); there were five rounds, about 40 minutes each on 4 cores.

| Round | Against the round before | Against the tuned Expert | Against DanZero |
|---:|---|---|---|
| 1 | | | +0.49 (0.04) |
| 2 | +0.13 (0.01) | +0.47 (0.01) | +0.62 (0.04) |
| 3 | +0.10 (0.01) | +0.50 (0.01) | +0.71 (0.04) |
| 4 | +0.08 (0.01) | +0.57 (0.01) | +0.80 (0.04) |
| 5 | +0.03 (0.01) | +0.62 (0.01) | +0.80 (0.04) |

Levels per hand (standard error); the tuned Expert scores +0.27 against DanZero on the same practice hands. In the third round the network got twice the hidden numbers and
more inputs: what every seat has passed on, and the hidden cards rank by rank. Training stopped after the fifth, which gained little against the round before and nothing against DanZero. So a policy that
does not think ahead ends up level, on practice hands, with deep search's +0.78, at a thousandth of the computation.

The records are in `results/tuning/deep/refiner`; `ml/refine_deep.sh` holds the steps.

## 5. Refined search

The refined Expert takes the tuned Expert's place in deep search, in three ways: it plays all four seats in the play-outs, it judges how likely each
play and pass so far was, and its eight best moves are the candidates. The hand-guessing model is trained anew on 2.9 million positions of its games
(held-out loss 1.009, against 1.025 for deep search's model on the same games).

On the practice hands it scores +1.24 (0.08) against DanZero over 240 deals, 0.38 (0.11) more than deep search on the same deals and 0.52 (0.10) more than the
refined Expert without search. With 256 deals per choice instead of 128 it scored no more (+1.10, 0.08), as before. Those two versions are all that were compared.

## 6. What could make these results wrong

- **Chosen on DanZero.** The versions were compared on practice hands against DanZero, so the agent was selected against it. The scored matches use other deals, and the
  plans were committed first ([deep-preregistration.md](../benchmark/deep-preregistration.md), [refined-preregistration.md](../benchmark/refined-preregistration.md)).
- **Unequal thinking time.** Deep search uses far more computation per move than DanZero. The tuned Expert uses less than DanZero, which runs a network over every legal move.
- **DanZero played wrongly.** It runs from its authors' own files and client. Its win rates against the bots agree with its paper only in part: within 7 points on six bots, but 10 to 12 points higher here on `ai1`
  and `ai4`. Our own port of its client gives the same values and choices ([benchmark/README.md](../benchmark/README.md)).
- **Seeing hidden cards.** A test changes the real hidden hands and checks that the choice stays the same. In the benchmark the agent only ever receives its own seat's messages.
- **Which part does it.** The match values were taken from the rules and never tested against plain levels, and the scored matches test the whole agent only.
- **One opponent.** Beating DanZero here says nothing sure about people or about later, stronger programs, which were not available to play.
