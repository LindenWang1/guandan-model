# Competition Rules: Specification and Differences

This is step 1 of the plan to build a Guandan AI that can be measured against
the published models: make our game follow the official competition rules,
and know exactly where the OpenGuanDan benchmark and our web game differ from
them.

- **Code:** [competition.mjs](competition.mjs) adds three rulesets to the
  pinned web-game engine without changing it (the engine is hash-checked so
  the frozen results stay reproducible; see [FROZEN.md](../FROZEN.md)).
- **Tests:** [tests/rules.test.mjs](../tests/rules.test.mjs), one or more
  tests per rule, named by the rule's id below.
- **Measurement:** [measure.mjs](measure.mjs) counts how often the
  return-tribute differences come up in play.

Run everything with one command: `npm test`. All randomness in the tests
comes from fixed seeds, so every run plays the same games.

## Sources

| Source | What it is | Used for |
| --- | --- | --- |
| **竞技掼蛋竞赛规则（试行）** | National competition rules, finalized September 2022, final interpretation by the 国家体育总局棋牌运动管理中心. Text: [sohu.com/a/621481154_121124679](https://www.sohu.com/a/621481154_121124679) (published 2022-12-27). | The specification ("official"). Article numbers below refer to it. |
| **OpenGuanDan** | Benchmark from NJUPT: [GameAI-NJUPT/OpenGuanDan](https://github.com/GameAI-NJUPT/OpenGuanDan), snapshot commit `c3e89f9` (2026-10-28), paper [arXiv 2602.00676](https://arxiv.org/abs/2602.00676). | The ruleset our AI will be tested under in step 2. Read from its Python table (`guandan-java/engine/table.py`, `types.py`) and, statically, from its Java action jar. |
| **扑克牌（掼蛋）比赛规则（两副牌）** | A university tournament rule sheet (Southeast University), undated. | Second opinion where the national rules are brief (D3, D4). |
| **Web game v3.5.1** | Our own engine, pinned in `game/dist/engine.js` (commit `630b460`). | The baseline every earlier result used. |

Where sources disagree, the national rules win, and both readings are
recorded in the difference list.

## The three rulesets

`new CompetitionGame({ ruleset })` from `rules/competition.mjs`:

- **`official`** (default): the national rules.
- **`openguandan`**: the OpenGuanDan simulator, so step 2 can play its
  benchmark bots under their own rules.
- **`webgame`**: the web game exactly. A test plays 105 whole matches side by
  side with the pinned engine and checks that every hand, tribute, move,
  result and level is identical.

Card play (combinations, wild cards, bombs, beating, leading, going out, end
of hand, level-ups) is the same in all three and comes straight from the
pinned engine. The rulesets differ only in tribute, return tribute and the
Ace stage.

## Specification

Each rule has at least one passing test named by its id.

### Cards

| Id | Rule | Official | OpenGuanDan | Our engine |
| --- | --- | --- | --- | --- |
| R-C1 | Two full decks, 108 cards; each player is dealt 27. | Yes | Yes | Yes |
| R-C2 | Order, high to low: Big Joker, Small Joker, level card, A, K … 2. Suits never rank. | Art. 4 | Yes | Yes |
| R-C3 | The first hand is played at 2; later hands at the level of the side that won the last hand. | Art. 2 | Yes | Yes |
| R-C4 | The two hearts of the current level are wild: each can stand for any card except a joker. | Art. 5 | Yes | Yes |
| R-C5 | A wild played alone or as a pair of wilds counts as the level card. | Art. 5 | Yes | Yes |

### Combinations (Art. 3)

| Id | Rule | Test checks |
| --- | --- | --- |
| R-K1 | Single: any one card. | jokers and level cards included |
| R-K2 | Pair: two of one rank; two Small Jokers or two Big Jokers pair, a Small with a Big does not. | |
| R-K3 | Triple: three of one rank. | |
| R-K4 | Full house (三带二): a triple with a pair, compared by the triple only. | joker pair allowed; triple with two singles refused |
| R-K5 | Straight: exactly five consecutive ranks; A may be high (10-J-Q-K-A) or low (A-2-3-4-5); no wrap; no jokers; the level card sits at its own rank. | |
| R-K6 | Tube (三连对): exactly three consecutive pairs; A high or low. | two pairs and four pairs refused |
| R-K7 | Plate (钢板): exactly two consecutive triples; A high or low. | |
| R-K8 | Bomb: four to ten cards of one rank (the most is eight natural plus two wilds). | 4 to 8 natural, 10 with two wilds |
| R-K9 | Straight flush: five consecutive ranks of one suit. | A-2-3-4-5 lowest, 10 to A highest |
| R-K10 | Four jokers (天王炸): both Small and both Big Jokers. | three jokers refused |
| R-K11 | Nothing else is a play. | triple with a single, four pairs, two singles, bomb with a pair |

### Beating (Art. 4)

| Id | Rule |
| --- | --- |
| R-B1 | A play is beaten only by a higher play of the same type and the same number of cards (or by a bomb). Suits never decide. |
| R-B2 | Straights, tubes and plates compare by their top card; a level card inside a run counts at its own rank. |
| R-B3 | Bombs: four jokers beat everything; then bombs of six or more cards; then straight flushes; then five-card bombs; then four-card bombs. Bombs of the same size compare by rank (level rank highest); straight flushes by their top card. |
| R-B4 | Any bomb beats any non-bomb. |

### Play

| Id | Rule | Official |
| --- | --- | --- |
| R-P1 | The leader plays any combination; each next player beats it or passes; the leader cannot pass. | Art. 8 |
| R-P2 | When the other three pass, the last player to play leads again. | Art. 8 |
| R-P3 | If that player has already gone out, their partner leads (接风). | Art. 9 |
| R-P4 | A hand ends when both players of one side are out, or when the third player goes out. | Yes |
| R-P5 | The first leader of a match is chosen at random (officially by cutting the deck, Art. 7; our engine draws uniformly, which has the same effect). | Art. 7 |

Play goes counterclockwise (Art. 8). Our seats are numbered in playing order,
so seat p+1 always plays next; this matters only for the tribute tie rule
(R-T3).

### Levels (Art. 2)

| Id | Rule |
| --- | --- |
| R-L1, R-L2 | Only the side of first place climbs: 3 levels if the partner is second, 2 if third, 1 if last. |
| R-L3 | No side climbs past A. |
| R-L4 | The next hand is played at the level of the side that won. |

### The Ace stage (Art. 2)

| Id | Rule |
| --- | --- |
| R-A1 | A side at A wins the match by winning a hand played at its own A with one player first and the partner not last ("打A级的一方一家为上游，其搭档不是下游"). |
| R-A2 | First place with the partner last, or a win on the other side's level, does not pass A; the side stays at A ("A级必打"). |

The national rules have **no** limit on failed attempts at A; see D1.

### Tribute (Art. 10)

| Id | Rule |
| --- | --- |
| R-T1 | From the second hand on, last place pays one card to first place. If one side took first and second, both of the other side pay (double tribute). |
| R-T2 | The tribute is the payer's highest card, not counting a wild. A level card that is not wild counts as high. |
| R-T3 | Double tribute: the bigger card goes to first place, the smaller to first place's partner. If the two cards are equal, each payer pays clockwise ("按顺时针方向进贡"): to the winner who plays just before them. |
| R-T4 | No tribute if the paying side holds both Big Jokers, in one hand or split (抗贡). First place then leads. |
| R-T5 | Each receiver hands back one card of face value 10 or lower ("任意一张牌点不超过10的牌"), or the smallest card if every card is above 10. Every hand is back to 27 cards. |
| R-T6 | After a single tribute, the payer leads. After a double tribute, the player who paid first place leads ("进贡给上游者"). |
| R-T7 | Tribute and return cards are shown to all ("两位进贡者同时亮牌"). Our game logs them publicly. |

### Match

| Id | Rule |
| --- | --- |
| R-M1 | Passing A (R-A1) ends the match at once. |
| R-M2 | When a match is limited by hands, deals or time, the side with the higher level wins. `matchResult()` returns `{ winner: null }` for equal levels; the national rules then play one extra deal in knockout rounds, which the caller does. |

## Differences and how each is resolved

Reading the sources, card play matched in all three; every difference was in
tribute, the Ace stage, or how moves are listed. Running OpenGuanDan in
step 2 found two rare card-play differences more (D15, D16). D1 to D8 are
rule differences, now selectable by ruleset and each tested under all three.
D9 to D16 are closed or justified as stated.

| # | Difference | Official | OpenGuanDan | Web game | Resolution |
| --- | --- | --- | --- | --- | --- |
| D1 | Failed attempts at A | No limit, no reset | Counts only first place with partner last at the side's own A; resets to 2 on the 4th such failure (`stuck_times > 3` in the code; the paper says three) | Counts any hand at its own A that does not pass; resets to 2 on the 3rd | Ruleset option; tested. OpenGuanDan follows its code, not its paper. The platform's document (离线平台使用说明.pdf) says a side returns to 2 after two hands at A without winning, and that only first and second at A wins; which rule its program applies is not known. |
| D2 | Opponent goes out first on Aces while a side is at A | Nothing special | Nothing special | The A side drops to 2 at once | Off in `official` and `openguandan`; tested. |
| D3 | Who receives which double tribute | Bigger card to first place; equal cards clockwise | By seat always (each loser pays the winner seated before it), whatever the cards. The paper says the highest card goes to first place, so the paper and code disagree. | Same as official | Ruleset option; tested with hands where size and seat disagree. Confirmed by running OpenGuanDan in step 2: 145 recorded double tributes with unequal cards, 65 of them where the official rule would hand the bigger card to someone else, all replay exactly under `openguandan`. |
| D4 | Who leads after equal double tributes | The player who paid first place | Fourth place | Same as official | Ruleset option; tested. The SEU sheet agrees with the national rules. |
| D5 | May a level card of 10 or lower be returned? | Yes (the rule says face value) | Never | Yes | Ruleset option; tested. Under the official rules this applies to **53.3%** of tributes paid (1,441 of 2,706 in 200 seeded matches, `node rules/measure.mjs`), so it matters. |
| D6 | May the card just received be returned? | Yes (nothing forbids it) | Yes, unless it is a level card | No | Ruleset option; tested. Under the official rules the received card is returnable in **16.3%** of tributes (441 of 2,706). We follow the literal text; if a referee ruling says otherwise, `webgame` already has that rule. |
| D7 | Receiver holds no card of 10 or lower | Smallest card | Offers nothing (would stall) | Any card | Official and web game tested. OpenGuanDan's dead end needs all 27 dealt cards above 10 or of the level: odds C(44,27)/C(108,27) ≈ 3.3 × 10⁻¹⁴, so `openguandan` falls back to the official rule. Officially, C(36,27)/C(108,27) ≈ 4.5 × 10⁻¹⁸; it never happened in the measured matches. |
| D8 | Which of several equal top cards to pay, and which card to return | Payer's and receiver's choice | Choice (its action list offers each suit) | Automatic (first in hand, weakest returnable) | `tributeChoice` and `returnChoice` callbacks; both checked against the ruleset and refused if illegal; tested. Defaults reproduce the web game's practice mode. Its online bots plan the return instead (`server/rooms.js`, `chooseTributeReturn`); `expert-planned` plays that. |
| D9 | Card choices for a play | Any cards that form it | Every concrete card choice | One card choice per combination (the first fitting cards) | Added `legalPlays()`, which lists every distinct card choice. Checked against brute force over every sub-hand of 300 random hands (with and without a play to beat), and every choice is accepted by the game. The engine's own list covers every combination with one rare exception found on December 25, 2026: a plain straight made by putting the wild heart into a natural straight flush, when no card of another suit could take its place (5♦ to 10♦ with 7♥ at level 7: no plain straight to 10 is listed). It came up in 6 of 4,609 hands picked to be dense, OpenGuanDan does not allow it (D15), and it breaks up a stronger play, so no result depends on it. `legalPlays()` lists it. |
| D10 | Five cards of one suit in sequence played as a plain straight | Not addressed | Not allowed (Java `getStraight` skips them) | Not allowed | Kept as is: two of three sources forbid it, the national rules are silent, and it would only ever weaken a play. Tested. |
| D11 | Card counts | Players announce when they hold 10 or fewer (Art. 11) | Counts visible | Counts always visible | No change: every player starts at 27 after tribute and every play is public, so counts can always be worked out. Tested on whole hands. |
| D12 | Our experiment harness plays single hands at level 2, without tribute or whole matches | n/a | Whole matches with tribute | n/a | Not a rule of the game. Whole matches under every ruleset are tested here; since step 2 the benchmark plays whole OpenGuanDan matches, tribute and the climb to A included (benchmark/README.md). |
| D13 | Web game: a quirk where the human seat's return is done by hand | n/a | n/a | UI only | Not reproduced; every seat is treated the same. |
| D14 | OpenGuanDan ends a match after 50 Ace resets, by levels | n/a | Safety valve | n/a | Not implemented: with no reset in the official rules it cannot arise; in `openguandan` it needs 200 failed Ace hands. |
| D15 | Cards that make a straight flush with a wild heart, played as a plain straight (for example the wild A♥ with 5♥ 7♥ 8♥ 9♥ at level A) | Not addressed | Not allowed: offered only as a straight flush | Allowed (our engine lets the wild stand in any suit) | Found by running OpenGuanDan: 6 of 5,971 recorded play positions, 29 straights in all. Kept: the national rules are silent, D10 already forbids the natural case, and splitting a straight flush only weakens a play. When one of our agents picks such a straight in OpenGuanDan, the benchmark plays the same cards as OpenGuanDan's straight flush and counts it. |
| D16 | Three natural level cards and two wild hearts as a full house (wilds as the pair) | Allowed | Not allowed: only a five-card bomb | Allowed | Found by running OpenGuanDan: 1 of 5,971 recorded positions, where our engine reads the cards as 36 full houses (any pair rank, three card choices). OpenGuanDan does allow two wild hearts as the pair of other full houses. Kept, as for D15; the benchmark plays the same cards as OpenGuanDan's bomb and counts it. |

### Checked live against OpenGuanDan (step 2)

Step 1 read OpenGuanDan's rules from its source without running it. Step 2
ran its own table and Java move generator, unchanged, and recorded what it
does (`benchmark/capture.py`; recordings in `benchmark/fixtures/`), then
compared our engine and the `openguandan` ruleset with it
(`benchmark/compare.mjs`, run by `tests/benchmark.test.mjs`):

- **Legal plays**, 5,971 recorded play positions: every play OpenGuanDan
  offers is legal for us. The plays only we allow are all D15 (29
  straights in 6 positions) or D16 (36 readings in 1 position).
- **Tribute and return**, 242 tribute and 242 return decisions: the cards
  OpenGuanDan offers equal our `openguandan` candidates every time (D5 to D8).
- **Whole matches**, 40 matches and 551 hands, replayed hand by hand: the
  same levels, declarer, level played and Ace failure counts; the same
  resists (72 hands), tribute pairs and cards (275 single and 164 double
  tributes, 19 of them equal), returns, first leader, every turn and every
  finishing order; the same end and winner, including one reset from A to 2
  (D1, D3, D4). Zero differences under `openguandan`; the same recordings
  give 2,735 differences under `official` and 2,749 under `webgame`, so the
  replay does detect rule changes.

## Checks run in step 1

- `npm test`: the 11 earlier tests and the 53 new tests pass.
- The `webgame` ruleset matches the pinned engine move for move over 105
  seeded matches (100 with the Hard AI, 5 with Expert).
- 60 seeded whole matches under each ruleset: 108 cards and 27 per player
  after every tribute, levels stay in 2 to A, the level played is always the
  declarer's, every match ends; double tributes and resists both occur; no
  Ace reset ever happens under `official`.
- `node rules/measure.mjs 200 1` prints the D5 to D7 counts above; the same
  arguments print the same numbers.
