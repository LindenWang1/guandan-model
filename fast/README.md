# Fast Engine

`fast/dist/` is a copy of the game's rules engine and built-in AI
(`game/dist/`) in which one function, `moves()`, is replaced by a faster one
that returns exactly the same list. Every agent, the tournament, the rulesets
and the benchmark import it, so everything plays as before, only faster.

| File | What it is |
| --- | --- |
| `build.mjs` | Writes `fast/dist/` from `game/dist/`; `--check` fails if it is out of date |
| `dist/` | The generated copy (committed, so nothing needs building) |
| `verify.mjs` | Checks the two engines agree: random positions, real positions, whole matches |
| `reproduce.mjs` | Replays the opening deals of every committed tournament result with the current agents |
| `bench.mjs` | Measures the speed-up |

## Why moves() Was Slow

`moves(hand, level, previous)` lists every legal play. The original tries all
of its roughly 400 combination templates (every single, pair, triple, full
house, bomb, straight, tube, plate and straight flush) against the hand, and
for each one scans the hand twice to separate wild cards from natural ones and
then once per card to find a match. Almost every template is impossible for a
given hand. The Expert AI calls `moves()` many times per decision, including on
the up to 81 cards it cannot see, to judge whether a play can be beaten, so
`moves()` took most of the time in every game.

## What the Fast Version Does

1. It splits the hand into wild and natural cards once per call and files the
   natural cards in lists by rank (and, only when a straight flush needs them,
   by suit and rank), keeping hand order.
2. For each template, in the original order, it applies the original length
   and `beats()` checks, then compares the cards the template needs with the
   counts in those lists. The original fills each rank with a natural card if
   it can and with a wild card otherwise (never a joker), so if the counts fall
   short it would fail; the template is skipped.
3. Every template that is still possible is filled as the original does it:
   the original takes, for each rank, the first unused natural card of that
   rank in hand order, which is the next card of that rank's list, or else the
   first unused wild card, which is the next card of the wild list. The single,
   pair and straight rules and the returned object are the original code.

So the list is the same list: the same plays, in the same order, with the same
cards, wild-card readings and keys.

On December 25, 2026 it became faster again. Which templates can beat a play
depends only on the level and the play, so that list is kept and reused. And
the Expert AI's `isBoss()`, which only asks whether any unseen play that is
not a bomb beats a move, now stops at the first one instead of listing them
all; its `unseenCards()` keeps one deck instead of building it each time. Those
two lines are the only changes to `expert-ai.js`; `build.mjs` copies
the rest of the engine and the Expert AI byte for byte, and the test checks it.

## How It Is Checked

- `tests/fast.test.mjs` (part of `npm test`): the copy is up to date and
  identical outside `moves()`; 1,500 random positions; hand-picked hard cases
  (wilds, jokers, a flush beside a mixed straight, the ace-low straight, bombs
  filled with wilds); whole hands at every AI level.
- `node fast/verify.mjs`: one million random positions with hands of 1 to 81
  cards, every pairing of the four built-in levels playing whole matches of up
  to 30 deals with tribute under both engines (every play, log line, result and
  scorebook compared), and every position met in those matches. Results:
  [results/fast/verify.json](../results/fast/verify.json).
- `node fast/reproduce.mjs`: the opening deals of every committed tournament
  result whose networks are in `models/`, replayed with the current agents and
  compared with the recorded rows. Results:
  [results/fast/reproduce.json](../results/fast/reproduce.json).
- `node fast/bench.mjs --old <checkout>`: the speed-up, on an idle machine.
  Results: [results/fast/bench.json](../results/fast/bench.json).

## Results

`verify.mjs` was run again on the December 25 version, with other seeds:
400,000 random positions, 96 matches between all pairings of the four levels
and the 139,396 positions met in them, with no disagreement
([results/fast/verify-december25.json](../results/fast/verify-december25.json)).
On those random positions `moves()` is 4.2 times as fast as the original, and
the matches run 7.2 times as fast. The table below is the first version's.

| Check | Result |
| --- | --- |
| Random positions (`verify.mjs`) | 1,000,000, 0 disagreements |
| Whole matches, all pairings of the four levels | 400 matches and 561,882 positions met in them, 0 disagreements |
| Committed tournament results replayed (`reproduce.mjs`) | 102 files, 1,720 opening deals, 0 rows differ |
| `moves()` alone | 0.157 to 0.057 ms a call, 2.78 times faster |
| Expert AI on all four seats | 80.4 to 31.8 ms a hand, 2.53 times faster |
| Hard AI on all four seats | 5.39 to 3.77 ms a hand, 1.43 times faster |
| Search against Expert | 6.64 to 3.59 s a deal, 1.85 times faster, same rows |
| Self-play network against Expert | 114 to 71 ms a deal, 1.60 times faster, same rows |

Speeds are medians of three alternating runs on an idle 4-core Intel Xeon
at 2.30 GHz with Node 22, December 12, 2026.

## Updating the Game Version

Copy the new files into `game/` as `game/README.md` describes, then run
`node fast/build.mjs`. If the new `moves()` differs from the one `build.mjs`
expects, the build stops with an error rather than guessing; the fast version
then has to be brought up to date by hand and checked again with
`fast/verify.mjs`.
