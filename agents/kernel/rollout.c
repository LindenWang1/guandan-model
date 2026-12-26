// The rollouts of the search, compiled: sampled deals of the hidden cards and
// whole hands played to the end by Expert in all four seats.
//
// This is a port of the moves(), chooseExpert() and Game turn order of
// fast/dist, over card counts instead of card objects. Given the same hands
// it plays the same moves card for card (tests/rollout.test.mjs). Two cards of
// the same rank and suit are interchangeable, and a hand is taken to be in
// sorted order, as every dealt hand is.
//
// Cards: kind = (rank - 2) * 4 + suit for ranks 2 to 14 (suits in the order
// spade, heart, club, diamond), 52 and 53 for the jokers. The heart of the
// level is wild; it is counted in `wild` and never in `k`, `rc` or `sm`.

#include <stdint.h>
#define EXPORT(name) __attribute__((export_name(#name))) name
#ifndef CNT
#define CNT(x)
#endif
#define MAXW 4096
#define MAXC 64

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

enum { SINGLE, PAIR, TRIPLE, FULL, BOMB, STRAIGHT, FLUSH, TUBE, PLATE, JOKERS, NONE = 255 };

typedef struct { u8 k[54], rc[17], wild, n; u32 m1, sm[4]; u64 key; } Hand;
typedef struct { u8 type, value, bomb, len, r, p, suit, wilds; u64 d; } Move; // d: ranks used, packed as Hand.key
typedef struct {
  double play, bombKeep, control, spareWild, leadHeight, leadBomb, leadBombDanger, leadLength, leadBoss, feedPartner,
      feedOpponent, passBase, passDanger, passCritical, followHeight, followBomb, followBombDanger, followBombClose, followBoss;
  // Terms Expert does not have. Their defaults (EXTRA_WEIGHTS in rollout.mjs) switch them off.
  double lowSingle,  // the plan: each loose single of 10 or lower
      dangerAt,      // an opponent is close to finishing with this many cards or fewer
      leadBossEarly, // leading a combination nobody can beat, before the end
      passLast,      // giving up the trick when the partner has already passed on it
      passCards,     // ... for each card still held
      passPartner,   // ... when the partner holds 1 or 2 cards
      followHigh,    // following with an ace, level card or joker that can be beaten
      followBombRest, // bombing an ordinary trick, for each card left after it
      overPartner,   // taking the trick from the partner
      overPartnerHeight, // ... for each step of its value
      overPartnerBomb,   // ... with a bomb
      lowPair, lowTriple,      // the plan: each loose pair or triple of 10 or lower
      bombSize,                // ... each card of a bomb above four
      ctrlLevel, ctrlSmall, ctrlBig, // ... more for a level card, a Small Joker, a Big Joker
      runStraight, runTube, runPlate, // ... more for each run
      leadType[7],             // leading a single, pair, triple, full house, straight, tube or plate
      leadHeightLate,          // leading high, as the hand runs out (times 1 - cards / 27)
      followHeightLate,        // the same for following
      bombLength,              // playing a bomb, for each card above four
      bombHeight,              // ... for its rank
      bombTrick,               // bombing an ordinary trick, for its value
      bombPlan,                // ... for the plan of the cards left
      passHeight,              // giving up the trick, for its value
      passNear,                // ... for each card the nearest opponent is below ten
      passPartnerNear;         // ... for each card the partner is below ten
  double ctrlTop,        // the plan: each rank held, short of a bomb, that no more than two hidden cards top
      leadLast, leadLastBoss, leadTwoBoss, // leading when one play is left after it; ... with a sure winner; ... two plays left
      followLast, followLastBoss, followTwoBoss, // the same for following
      passLastPlay,      // giving up the trick with one play left in the hand
      leadNear,          // leading low when the next opponent holds five cards or fewer, for the value
      followNear;        // the same for following
  double plain2; // 1: the terms from leadLast to followTwoBoss are all 0 (set by init)
} Weights;
typedef struct {
  Hand h[4];
  u8 type, value, bomb, leader; // the trick; type NONE on a lead
  u8 turn, passes, norder, order[4], over;
  // What each seat has passed on while an opponent held the trick, by form of
  // play (form(): single to plate): 20 less the lowest value, 0 for none.
  u8 weak[4][8];
} State;

static int level;
static inline int form(int type) { return type <= FULL ? type : type == STRAIGHT ? 4 : type == TUBE ? 5 : type == PLATE ? 6 : -1; }
static Weights W[2]; // by team
static State root;
static u8 candCards[MAXC][54], candInfo[MAXC][4]; // cards by kind (wild included); type, value, bomb, length
static int8_t results[MAXC][MAXW];
static double probs[54][6];
static u8 hidden[54], forced[54][3], allowed[54][3], room[3], rel[3], given[4][54];
static u8 trace[1024 * 4];
static int ntrace, tracing;

int8_t *EXPORT(p_results)(void) { return &results[0][0]; }
double *EXPORT(p_probs)(void) { return &probs[0][0]; }
double *EXPORT(p_weights)(void) { return (double *)W; }
u8 *EXPORT(p_hidden)(void) { return hidden; }
u8 *EXPORT(p_forced)(void) { return &forced[0][0]; }
u8 *EXPORT(p_allowed)(void) { return &allowed[0][0]; }
u8 *EXPORT(p_room)(void) { return room; }
u8 *EXPORT(p_rel)(void) { return rel; }
u8 *EXPORT(p_cand)(void) { return &candCards[0][0]; }
u8 *EXPORT(p_info)(void) { return &candInfo[0][0]; }
u8 *EXPORT(p_given)(void) { return &given[0][0]; }
u8 *EXPORT(p_trace)(void) { return trace; }

static inline int strength(int r) { return r >= 15 ? r + 2 : r == level ? 16 : r; }
static inline int rankOf(int k) { return k < 52 ? 2 + (k >> 2) : k - 37; }
static inline u64 unit(int r) { return 1ull << (r <= 14 ? (r - 2) * 4 : 52 + (r - 15) * 2); }
#define WILDUNIT (1ull << 56)
#define RUNR(i) ((i) == 1 ? 14 : (i))

// ---- random numbers (splitmix64) ----
static u64 rs;
static inline u64 rnd(void) {
  u64 z = (rs += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static inline double unif(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }

// ---- hands ----
static void setHand(Hand *h, const u8 *kinds) {
  const int wk = (level - 2) * 4 + 1;
  __builtin_memset(h, 0, sizeof *h);
  for (int k = 0; k < 54; k++) {
    int c = kinds[k];
    if (!c) continue;
    h->n += c;
    if (k == wk) { h->wild = c; h->key += c * WILDUNIT; continue; }
    int r = rankOf(k);
    h->k[k] = c;
    h->rc[r] += c;
    h->m1 |= 1u << r;
    if (k < 52) h->sm[k & 3] |= 1u << r;
    h->key += c * unit(r);
  }
}
static inline void take(Hand *h, int k, int c) {
  int r = rankOf(k);
  h->k[k] -= c;
  h->rc[r] -= c;
  h->n -= c;
  h->key -= c * unit(r);
  if (!h->k[k] && k < 52) h->sm[k & 3] &= ~(1u << r);
  if (!h->rc[r]) h->m1 &= ~(1u << r);
}

// ---- moves, in the order of templates() ----
#define EMIT(T, V, B, L, R, P, S, WU, D) \
  do { Move *m_ = &out[n++]; m_->type = T; m_->value = V; m_->bomb = B; m_->len = L; m_->r = R; m_->p = P; m_->suit = S; m_->wilds = WU; m_->d = (D) + (WU) * WILDUNIT; } while (0)

// A straight of one suit only is not a plain straight. Without a wild card it
// needs a second card of another suit on one of its ranks.
static int plainStraight(const Hand *h, u32 mask) {
  for (int s = 0; s < 4; s++)
    if ((h->sm[s] & mask) == mask) {
      // the first card taken on each rank is the lowest suit; all equal s?
      for (int t = 0; t < s; t++) if (h->sm[t] & mask) return 1;
      for (int t = s + 1; t < 4; t++) if (h->sm[t] & mask) return 1;
      return 0;
    }
  return 1;
}
static u32 straightMask[11];

static int genMoves(const Hand *h, int pt, int pv, int pb, Move *out) {
  int n = 0;
  const int w = h->wild, lead = pt == NONE;
  const u8 *rc = h->rc;
  const int single = lead || pt == SINGLE, pair = lead || pt == PAIR, triple = lead || pt == TRIPLE, full = lead || pt == FULL;
  const int v0 = lead ? -1 : pv;
  for (int r = 2; r <= 16; r++) {
    const int st = strength(r), c = rc[r];
    const u64 u = unit(r);
    if (single && st > v0) {
      if (c) EMIT(SINGLE, st, 0, 1, r, 0, 0, 0, u);
      else if (r == level && w) EMIT(SINGLE, st, 0, 1, r, 0, 0, 1, 0);
    }
    if (pair && st > v0) {
      if (c >= 2) EMIT(PAIR, st, 0, 2, r, 0, 0, 0, 2 * u);
      else if (r <= 14) {
        if (c == 1 && w) EMIT(PAIR, st, 0, 2, r, 0, 0, 1, u);
        else if (!c && w == 2 && r == level) EMIT(PAIR, st, 0, 2, r, 0, 0, 2, 0);
      }
    }
    if (r > 14) continue;
    if (c + w >= 3) {
      const int have = c < 3 ? c : 3, sh = 3 - have;
      if (triple && st > v0) EMIT(TRIPLE, st, 0, 3, r, 0, 0, sh, have * u);
      if (full && st > v0) {
        for (int p = 2; p <= 16; p++) {
          if (p == r) continue;
          const int hp = rc[p] < 2 ? rc[p] : 2, sp = 2 - hp;
          if (sh + sp > w || (sp && p >= 15)) continue;
          EMIT(FULL, st, 0, 5, r, p, 0, sh + sp, have * u + hp * unit(p));
        }
      }
      for (int x = 4; x <= 10 && x <= c + w; x++) {
        const int b = x < 6 ? x : x + 1;
        if (b < pb || (b == pb && st <= pv)) continue;
        const int hx = c < x ? c : x;
        EMIT(BOMB, st, b, x, r, 0, 0, x - hx, hx * u);
      }
    }
  }
  const int straight = lead || pt == STRAIGHT, flush = pb <= 6;
  if (straight || flush)
    for (int s0 = 1; s0 <= 10; s0++) {
      const u32 mask = straightMask[s0];
      const int top = s0 + 4;
      if (straight && top > v0) {
        const u32 have = h->m1 & mask;
        const int sh = 5 - __builtin_popcount(have);
        if (sh <= w && (sh || plainStraight(h, mask))) {
          u64 d = 0;
          for (u32 x = have; x; x &= x - 1) d += unit(__builtin_ctz(x));
          EMIT(STRAIGHT, top, 0, 5, s0, 0, 0, sh, d);
        }
      }
      if (pb < 6 || (pb == 6 && top > pv))
        for (int s = 0; s < 4; s++) {
          const u32 have = h->sm[s] & mask;
          const int sh = 5 - __builtin_popcount(have);
          if (sh > w) continue;
          u64 d = 0;
          for (u32 x = have; x; x &= x - 1) d += unit(__builtin_ctz(x));
          EMIT(FLUSH, top, 6, 5, s0, 0, s, sh, d);
        }
    }
  if (lead || pt == TUBE)
    for (int s0 = 1; s0 <= 12; s0++) {
      if (s0 + 2 <= v0) continue;
      int sh = 0;
      u64 d = 0;
      for (int i = 0; i < 3; i++) {
        const int r = RUNR(s0 + i), c = rc[r] < 2 ? rc[r] : 2;
        sh += 2 - c;
        d += c * unit(r);
      }
      if (sh <= w) EMIT(TUBE, s0 + 2, 0, 6, s0, 0, 0, sh, d);
    }
  if (lead || pt == PLATE)
    for (int s0 = 1; s0 <= 13; s0++) {
      if (s0 + 1 <= v0) continue;
      int sh = 0;
      u64 d = 0;
      for (int i = 0; i < 2; i++) {
        const int r = RUNR(s0 + i), c = rc[r] < 3 ? rc[r] : 3;
        sh += 3 - c;
        d += c * unit(r);
      }
      if (sh <= w) EMIT(PLATE, s0 + 1, 0, 6, s0, 0, 0, sh, d);
    }
  if (rc[15] == 2 && rc[16] == 2 && pb < 12) EMIT(JOKERS, 99, 12, 4, 15, 0, 0, 0, 2 * unit(15) + 2 * unit(16));
  return n;
}

// Removes the cards of a move: on each rank the lowest suits first.
static void takeRank(Hand *h, int r, int c) {
  if (r >= 15) { take(h, 37 + r, c); return; }
  for (int s = 0; s < 4 && c; s++) {
    const int k = (r - 2) * 4 + s;
    int x = h->k[k] < c ? h->k[k] : c;
    if (x) take(h, k, x), c -= x;
  }
}
static void removeMove(Hand *h, const Move *m) {
  h->n -= m->wilds;
  h->wild -= m->wilds;
  h->key -= m->wilds * WILDUNIT;
  if (m->type == FLUSH) {
    for (u32 x = h->sm[m->suit] & straightMask[m->r]; x; x &= x - 1) take(h, (__builtin_ctz(x) - 2) * 4 + m->suit, 1);
    return;
  }
  if (m->type == STRAIGHT) {
    const u32 mask = straightMask[m->r];
    int swapR = 0, swapS = 0;
    if (!m->wilds)
      for (int s = 0; s < 4; s++)
        if ((h->sm[s] & mask) == mask) {
          int low = 1;
          for (int t = 0; t < s; t++) if (h->sm[t] & mask) low = 0;
          if (!low) break;
          // every rank would take suit s: swap in the first card of another suit in hand order
          int best = 99;
          for (int i = 0; i < 5; i++) {
            const int r = RUNR(m->r + i);
            for (int t = 0; t < 4; t++)
              if (t != s && (h->sm[t] >> r & 1) && strength(r) * 4 + t < best) best = strength(r) * 4 + t, swapR = r, swapS = t;
          }
          break;
        }
    for (int i = 0; i < 5; i++) {
      const int r = RUNR(m->r + i);
      if (r == swapR) take(h, (r - 2) * 4 + swapS, 1);
      else if (h->rc[r]) takeRank(h, r, 1);
    }
    return;
  }
  for (u64 d = m->d & ((1ull << 52) - 1); d;) {
    const int i = __builtin_ctzll(d) >> 2, c = (d >> (4 * i)) & 15;
    takeRank(h, i + 2, c);
    d &= ~(15ull << (4 * i));
  }
  if (m->d >> 52 & 3) take(h, 52, m->d >> 52 & 3);
  if (m->d >> 54 & 3) take(h, 53, m->d >> 54 & 3);
}

// ---- the plan of a hand ----
#define CACHE_BITS 14
static struct { u64 key; double v; int plays, pad; } cache[2][1 << CACHE_BITS];
static const Weights *PW;
static int pw;       // wild cards left
static int fewest;   // the fewest plays any split of the hand needs, set by planScore

// A bomb (four or more of a rank) is never broken up, so it counts the same in
// every split. The other ranks have 0 to 3 cards: two bits each, 26 in all,
// 2 lowest and ace highest. What they count for is a sum over the ranks, kept
// in one table for every three ranks, but for the pairs that ride on triples and the wild cards.
typedef struct { double score; u32 n; } Part; // n: triples, pairs, singles and ranks, a byte each
static Part part[2][5][64];
static u32 topBits; // the ranks setTop() finds, two bits each
#define TWO 0x1555555u // the low bit of each rank

static void buildParts(int team) {
  const Weights *w = &W[team];
  for (int t = 0; t < 5; t++)
    for (int x = 0; x < 64; x++) {
      Part *q = &part[team][t][x];
      q->score = 0; q->n = 0;
      for (int i = 0; i < 3; i++) {
        const int r = 2 + 3 * t + i, c = x >> (2 * i) & 3;
        if (!c || r > 14) continue;
        const int low = r <= 10 && r != level;
        q->n += 1u << 24 | (c == 3 ? 1 : c == 2 ? 1 << 8 : 1 << 16);
        q->score += w->play;
        if (r == 14 || r == level) q->score -= w->control;
        if (r == level) q->score -= w->ctrlLevel;
        if (low) q->score += c == 3 ? w->lowTriple : c == 2 ? w->lowPair : w->lowSingle;
      }
    }
}
static inline int bits(u64 x) { return __builtin_popcountll(x); }

// The best score over every way to take out up to four runs, and leftoverScore()
// of what is left. Runs are taken out in one fixed order (straights, tubes,
// plates, each from the lowest): the order changes nothing, since a rank with
// a bomb is never touched. In `e` the ace is there twice, low and high, so
// shifts line up the ranks of every run at once.
static double plan(const Part (*q)[64], u32 x, int kind, int from, int runs) {
  const Part *a = &q[0][x & 63], *b = &q[1][x >> 6 & 63], *c = &q[2][x >> 12 & 63], *d = &q[3][x >> 18 & 63], *f = &q[4][x >> 24];
  const u32 n = a->n + b->n + c->n + d->n + f->n;
  const int triples = n & 255, pairs = n >> 8 & 255, singles = n >> 16 & 255;
  const int riding = triples < pairs ? triples : pairs, used = pw < singles ? pw : singles;
  const int plays = runs + (n >> 24) - riding - used;
  if (plays < fewest) fewest = plays;
  double best = a->score + b->score + c->score + d->score + f->score + (runs - riding - used) * PW->play - (pw - used) * PW->spareWild;
  if (topBits) best -= bits((x | x >> 1) & topBits) * PW->ctrlTop;
  if (runs == 4) return best;
  const u32 e = x << 2 | x >> 24, M = TWO << 2 | 1;
  for (; kind < 3; kind++, from = 0) {
    u32 starts, run;
    double more;
    if (kind == 0) {
      const u32 h = (e | e >> 1) & M, two = h & h >> 2;
      starts = two & two >> 4 & h >> 8;
      run = 0x155; more = PW->runStraight;
    } else if (kind == 1) {
      const u32 h = e >> 1 & M;
      starts = h & h >> 2 & h >> 4;
      run = 0x2A; more = PW->runTube;
    } else {
      const u32 h = e & e >> 1 & M;
      starts = h & h >> 2;
      run = 0xF; more = PW->runPlate;
    }
    for (starts = starts >> from << from; starts; starts &= starts - 1) {
      const int at = __builtin_ctz(starts);
      const u32 out = run << at; // in e: the low ace is the lowest two bits
      const double v = plan(q, x - (out >> 2) - ((out & 3) << 24), kind, at, runs + 1) + more;
      if (v < best) best = v;
    }
  }
  return best;
}
// topKey: which ranks topBits holds, in the spare bits of the key (setTop).
static u64 topKey;
static double planScore(u64 hand, int team) {
  const u64 key = hand | topKey;
  const u32 at = (key * 0x9E3779B97F4A7C15ull) >> (64 - CACHE_BITS);
  if (cache[team][at].key == key + 1) { fewest = cache[team][at].plays; return cache[team][at].v; }
  fewest = 99;
  const Weights *w = PW = &W[team];
  const u64 x = key & ((1ull << 52) - 1), M = 0x1111111111111ull, four = (x >> 2 | x >> 3) & M;
  const int small = key >> 52 & 3, big = key >> 54 & 3, bombs = bits(four);
  int more = bombs;
  double v = bombs * w->play - bombs * w->bombKeep -
             (bits(x & four) + 2 * bits(x >> 1 & four) + 4 * bits(x >> 3 & M)) * w->bombSize;
  if (small == 2 && big == 2) more++, v += w->play - 2 * w->bombKeep;
  else {
    const int kinds = (small > 0) + (big > 0);
    more += kinds;
    v += kinds * w->play - (small + big) * w->control - small * w->ctrlSmall - big * w->ctrlBig;
  }
  pw = key >> 56 & 3;
  u64 y = x & ~(four * 15); // two bits a rank, packed together
  y = (y | y >> 2) & 0x0F0F0F0F0F0F0Full;
  y = (y | y >> 4) & 0x00FF00FF00FF00FFull;
  y = (y | y >> 8) & 0x0000FFFF0000FFFFull;
  y = y | y >> 16;
  v += plan(part[team], (u32)y & 0x3FFFFFF, 0, 0, 0);
  fewest += more;
  cache[team][at].key = key + 1;
  cache[team][at].v = v;
  cache[team][at].plays = fewest;
  return v;
}

// ---- Expert ----
// Whether some cards of the other three hands make a stronger play of m's
// type that is not a bomb.
typedef struct { u8 rc[17], wild, ready; u32 m1, sm[4]; } Unseen;
static void readUnseen(const State *s, int p, Unseen *u) {
  if (!u->ready) {
    u->ready = 1;
    for (int r = 2; r <= 16; r++) u->rc[r] = 0;
    u->wild = 0; u->m1 = 0;
    for (int t = 0; t < 4; t++) u->sm[t] = 0;
    for (int i = 1; i < 4; i++) {
      const Hand *h = &s->h[(p + i) & 3];
      for (int r = 2; r <= 16; r++) u->rc[r] += h->rc[r];
      u->wild += h->wild;
      u->m1 |= h->m1;
      for (int t = 0; t < 4; t++) u->sm[t] |= h->sm[t];
    }
  }
}
static int canBeat(const State *s, int p, Unseen *u, const Move *m) {
  readUnseen(s, p, u);
  const u8 *rc = u->rc;
  const int w = u->wild, v = m->value;
  switch (m->type) {
    case SINGLE:
      for (int r = 2; r <= 16; r++) if (strength(r) > v && (rc[r] || (r == level && w))) return 1;
      return 0;
    case PAIR:
      for (int r = 2; r <= 16; r++)
        if (strength(r) > v && (rc[r] >= 2 || (r <= 14 && ((rc[r] && w) || (r == level && w == 2))))) return 1;
      return 0;
    case TRIPLE:
      for (int r = 2; r <= 14; r++) if (strength(r) > v && rc[r] + w >= 3) return 1;
      return 0;
    case FULL:
      for (int r = 2; r <= 14; r++) {
        if (strength(r) <= v || rc[r] + w < 3) continue;
        const int left = w - (rc[r] < 3 ? 3 - rc[r] : 0);
        for (int p2 = 2; p2 <= 16; p2++)
          if (p2 != r && (rc[p2] >= 2 || (p2 <= 14 && rc[p2] + left >= 2))) return 1;
      }
      return 0;
    case STRAIGHT:
      for (int s0 = v - 3; s0 <= 10; s0++) {
        const u32 mask = straightMask[s0];
        const int sh = 5 - __builtin_popcount(u->m1 & mask);
        if (sh > w) continue;
        if (sh) return 1;
        Hand f;
        for (int t = 0; t < 4; t++) f.sm[t] = u->sm[t];
        if (plainStraight(&f, mask)) return 1;
      }
      return 0;
    case TUBE:
      for (int s0 = v - 1; s0 <= 12; s0++) {
        int sh = 0;
        for (int i = 0; i < 3; i++) { const int c = rc[RUNR(s0 + i)]; sh += c < 2 ? 2 - c : 0; }
        if (sh <= w) return 1;
      }
      return 0;
    case PLATE:
      for (int s0 = v; s0 <= 13; s0++) {
        int sh = 0;
        for (int i = 0; i < 2; i++) { const int c = rc[RUNR(s0 + i)]; sh += c < 3 ? 3 - c : 0; }
        if (sh <= w) return 1;
      }
      return 0;
  }
  return 1;
}

// The ranks no more than two hidden cards top as singles: topBits, and
// their number in the key's spare bits.
static void setTop(const State *s, int p, Unseen *u, const Weights *w) {
  topKey = topBits = 0;
  if (w->ctrlTop == 0) return;
  readUnseen(s, p, u);
  int above = u->rc[16] + u->rc[15], n = 0;
  if (above <= 2) {
    topBits |= 1u << 2 * (level - 2); n++;
    above += u->rc[level] + u->wild;
    for (int r = 14; r >= 2 && above <= 2; r--) {
      if (r == level) continue;
      topBits |= 1u << 2 * (r - 2); n++;
      above += u->rc[r];
    }
  }
  topKey = (u64)n << 58;
}
static Move opts[1024];
static inline double bombCost(const Weights *w, const Move *m) {
  return (m->len - 4) * w->bombLength + (m->type == BOMB ? m->value * w->bombHeight : 0);
}

// While `watching`, choose() also works out how likely Expert is to make the
// move `seen` (an index into opts[] or -1 for a pass): each move it scores
// gets a share that falls by e for every `heat` its score is behind.
static int watching, seen;
static double heat = 10, seenScore, scores[25];
static int nscores;
#define NOTE(I, V) do { if (watching) { scores[nscores++] = V; if ((I) == seen) seenScore = V; } } while (0)

static inline void notePass(State *s, int p) {
  if (!s->h[p].n || ((s->leader ^ p) & 1) == 0) return;
  const int f = form(s->type), low = 20 - s->value;
  if (f >= 0 && low > s->weak[p][f]) s->weak[p][f] = low;
}

// ---- a small network over Expert ----
// It sees the choices choose() scored (the 24 best plans, and passing) as whole
// numbers: NCTX about the table and NOPT about each choice. Its output is
// added to Expert's own score for the choice; the highest sum is played. The
// differences between the sums are in the units of a softmax policy.
#define NCTX 86
#define NOPT 36
#define NH 64
#define NG 16
typedef struct {
  float on, skip; // skip: what a point of Expert's score counts for
  float a[NCTX][NH], b[NOPT][NH], h0[NH], g[NH][NG], g0[NG], y[NG];
} Net;
static Net net[2];
float *EXPORT(p_net)(void) { return (float *)net; }
int EXPORT(net_size)(void) { return sizeof(Net) / sizeof(float); }
static int8_t ctx[NCTX], alt[25][NOPT];
static int nalt, altIndex[25], harvesting;
static double altScore[25];

static inline int8_t fit(double x) { return x > 127 ? 127 : x < -127 ? -127 : (int8_t)(x < 0 ? x - 0.5 : x + 0.5); }
static inline int bombsIn(u64 key) {
  const u64 four = (key >> 2 | key >> 3) & 0x1111111111111ull;
  return __builtin_popcountll(four) + ((key >> 52 & 15) == 10);
}

static void describe(const State *s, int p, Unseen *u, const int *top, const int *tp, const double *ts, int nt) {
  const Hand *h = &s->h[p];
  const int team = p & 1, lead = s->type == NONE;
  const int q[3] = {s->h[(p + 2) & 3].n, s->h[(p + 1) & 3].n, s->h[(p + 3) & 3].n};
  const double before = planScore(h->key, team);
  const int playsBefore = fewest, bombs = bombsIn(h->key);
  readUnseen(s, p, u);
  int k = 0;
  ctx[k++] = lead;
  for (int i = 0; i < 3; i++) ctx[k++] = !lead && s->leader == ((p + (i == 0 ? 2 : i == 1 ? 1 : 3)) & 3);
  ctx[k++] = h->n;
  for (int i = 0; i < 3; i++) ctx[k++] = q[i];
  for (int i = 0; i < 3; i++) ctx[k++] = q[i] == 0, ctx[k++] = q[i] == 1, ctx[k++] = q[i] == 2, ctx[k++] = q[i] >= 3 && q[i] <= 5;
  ctx[k++] = fit(before / 4);
  ctx[k++] = playsBefore;
  ctx[k++] = bombs;
  ctx[k++] = h->wild;
  ctx[k++] = h->rc[15] + h->rc[16];
  ctx[k++] = u->rc[16];
  ctx[k++] = u->rc[15];
  ctx[k++] = u->wild;
  ctx[k++] = u->rc[level];
  ctx[k++] = level == 14 ? 0 : u->rc[14];
  int quads = 0;
  for (int r = 2; r <= 14; r++) quads += u->rc[r] >= 4;
  ctx[k++] = quads;
  ctx[k++] = lead ? 0 : s->value > 20 ? 20 : s->value;
  ctx[k++] = lead ? 0 : s->bomb;
  const int f = lead ? -1 : form(s->type);
  for (int i = 0; i < 7; i++) ctx[k++] = i == f;
  ctx[k++] = level;
  for (int r = 2; r <= 16; r++) ctx[k++] = h->rc[r];
  for (int r = 2; r <= 16; r++) ctx[k++] = u->rc[r];
  for (int i = 0; i < 3; i++) for (int t = 0; t < 5; t++) ctx[k++] = s->weak[(p + (i == 0 ? 2 : i == 1 ? 1 : 3)) & 3][t];
  double low = 1e300;
  for (int j = 0; j < nalt; j++) if (altScore[j] < low) low = altScore[j];
  int first = 1;
  for (int j = 0; j < nalt; j++) {
    int8_t *o = alt[j];
    __builtin_memset(o, 0, NOPT);
    o[0] = fit(altScore[j] - low);
    if (first && altScore[j] == low) o[1] = 1, first = 0;
    const int i = altIndex[j];
    if (i < 0) { o[2] = 1; o[4] = playsBefore; o[20] = h->n; continue; }
    int at = 0;
    while (top[at] != i) at++;
    const Move *m = &opts[i];
    const int plays = tp[at], boss = !m->bomb && !canBeat(s, p, u, m), g = form(m->type);
    o[3] = fit((ts[at] - before) / 4);
    o[4] = plays;
    o[5] = plays == 1; o[6] = plays == 2; o[7] = plays == 3;
    if (g >= 0) o[8 + g] = 1;
    o[15] = m->bomb > 0;
    o[16] = m->bomb;
    o[17] = m->type == FLUSH;
    o[18] = m->value > 20 ? 20 : m->value;
    o[19] = m->len;
    o[20] = h->n - m->len;
    o[21] = boss;
    o[22] = m->wilds;
    o[23] = (m->d >> 52 & 3) + (m->d >> 54 & 3);
    o[24] = bombsIn(h->key - m->d) - bombs;
    o[25] = boss && plays == 1;
    o[26] = !boss && m->len == q[1];
    o[27] = !boss && m->len == q[2];
    o[28] = m->len == q[0];
    o[29] = !m->bomb && m->value >= 14;
    // whether each other seat has passed on something no higher of this form
    if (g >= 0) for (int x = 0; x < 3; x++) {
      const int weak = s->weak[(p + (x == 0 ? 2 : x == 1 ? 1 : 3)) & 3][g];
      o[30 + x] = weak && 20 - weak <= m->value;
    }
    // hidden cards that top it: ranks held as often as this play needs
    if (g >= 0 && g <= 3) {
      const int need = g == 0 ? 1 : g == 1 ? 2 : 3;
      for (int r = 2; r <= (g < 2 ? 16 : 14); r++) o[33] += strength(r) > m->value && u->rc[r] >= need;
    }
    // what the play takes apart: naturals of its first rank left behind, and a level card used
    if (m->type <= BOMB) o[34] = h->rc[m->r] - (int)(m->r <= 14 ? m->d >> 4 * (m->r - 2) & 15 : m->d >> (52 + (m->r - 15) * 2) & 3);
    o[35] = m->d >> 4 * (level - 2) & 15;
  }
}
// The index into alt[] of the choice the network likes best.
static int refine(const Net *t) {
  float base[NH], h[NH], g[NG];
  for (int i = 0; i < NH; i++) base[i] = t->h0[i];
  for (int k = 0; k < NCTX; k++) if (ctx[k]) {
    const float x = ctx[k];
    for (int i = 0; i < NH; i++) base[i] += x * t->a[k][i];
  }
  int best = 0;
  double top = -1e300, low = 1e300;
  for (int j = 0; j < nalt; j++) if (altScore[j] < low) low = altScore[j];
  for (int j = 0; j < nalt; j++) {
    for (int i = 0; i < NH; i++) h[i] = base[i];
    for (int k = 0; k < NOPT; k++) if (alt[j][k]) {
      const float x = alt[j][k];
      for (int i = 0; i < NH; i++) h[i] += x * t->b[k][i];
    }
    for (int i = 0; i < NG; i++) g[i] = t->g0[i];
    for (int k = 0; k < NH; k++) if (h[k] > 0) for (int i = 0; i < NG; i++) g[i] += h[k] * t->g[k][i];
    float y = 0;
    for (int i = 0; i < NG; i++) if (g[i] > 0) y += g[i] * t->y[i];
    altScore[j] = y - t->skip * (altScore[j] - low);
    if (altScore[j] > top) top = altScore[j], best = j;
  }
  return best;
}

// Expert's move in opts[], or -1 for a pass, with the network's say if it is on.
static int choose(const State *s, int p) {
  const Hand *h = &s->h[p];
  const int lead = s->type == NONE, team = p & 1;
  const int n = genMoves(h, s->type, lead ? -1 : s->value, lead ? 0 : s->bomb, opts);
  if (!n) return -1;
  for (int i = 0; i < n; i++) if (opts[i].len == h->n) return i;
  const Weights *w = &W[team];
  const int partner = !lead && (s->leader & 1) == team;
  if (partner && w->overPartner >= 1e6) return -1;
  const int nx = s->h[(p + 1) & 3].n, pv = s->h[(p + 3) & 3].n, pa = s->h[(p + 2) & 3].n;
  const int a = nx ? nx : 1000, b = pv ? pv : 1000, oppMin = a < b ? a : b, danger = oppMin <= w->dangerAt;
  // the 24 best plans, in order, ties in the order of the moves
  int top[24], tp[24], nt = 0;
  double ts[24];
  Unseen u; u.ready = 0;
  setTop(s, p, &u, w);
  const int learned = net[team].on != 0, all = learned || harvesting;
  nalt = 0;
  for (int i = 0; i < n; i++) {
    const double v = planScore(h->key - opts[i].d, team);
    const int left = fewest;
    if (nt == 24 && v >= ts[23]) continue;
    int j = nt < 24 ? nt++ : 23;
    while (j > 0 && ts[j - 1] > v) ts[j] = ts[j - 1], top[j] = top[j - 1], tp[j] = tp[j - 1], j--;
    ts[j] = v; top[j] = i; tp[j] = left;
  }
  const double late = 1 - h->n / 27.0;
  int best = -1;
  double bs = 0;
  if (lead) {
    for (int j = 0; j < nt; j++) {
      const Move *m = &opts[top[j]];
      const int t = m->bomb ? 20 : m->value, rest = h->n - m->len;
      int boss = -1;
      double v = ts[j] + t * w->leadHeight;
      v += t * w->leadHeightLate * late + (m->bomb ? bombCost(w, m) : w->leadType[m->type < BOMB ? m->type : m->type == STRAIGHT ? 4 : m->type - 2]);
      if (m->bomb) v += danger ? w->leadBombDanger : w->leadBomb;
      v -= m->len * w->leadLength;
      if (rest <= 12 && (boss = !m->bomb && !canBeat(s, p, &u, m))) v -= w->leadBoss;
      if (rest > 12 && w->leadBossEarly != 0 && (boss = !m->bomb && !canBeat(s, p, &u, m))) v -= w->leadBossEarly;
      if (nx <= 5 && nx && !m->bomb) v -= t * w->leadNear;
      if (tp[j] <= 2 && !w->plain2) {
        if (boss < 0) boss = !m->bomb && !canBeat(s, p, &u, m);
        v -= tp[j] == 2 ? (boss ? w->leadTwoBoss : 0) : boss ? w->leadLastBoss : w->leadLast;
      }
      if (pa > 0 && pa <= 2 && m->len == pa && !m->bomb) v -= w->feedPartner - t * 0.4;
      for (int o = 0; o < 2; o++) {
        const int oc = o ? pv : nx;
        if (oc > 0 && oc == m->len) {
          if (boss < 0) boss = !m->bomb && !canBeat(s, p, &u, m);
          if (!boss) v += w->feedOpponent;
        }
      }
      if (all) altIndex[nalt] = top[j], altScore[nalt++] = v;
      if (!learned) NOTE(top[j], v);
      if (best < 0 || v < bs) best = top[j], bs = v;
    }
    if (all) describe(s, p, &u, top, tp, ts, nt);
    if (learned) best = altIndex[refine(&net[team])];
    if (learned && watching) for (int j = 0; j < nalt; j++) NOTE(altIndex[j], -altScore[j] * heat);
    return best;
  }
  const int lc = s->h[s->leader].n;
  bs = planScore(h->key, team) + w->passBase;
  if (fewest == 1) bs += w->passLastPlay;
  if (!partner) {
    if (lc > 0 && lc <= 6) bs += w->passDanger - lc * 3;
    if (lc == 0 || oppMin <= 2) bs += w->passCritical;
    if (s->leader == ((p + 1) & 3)) bs += w->passLast;
  }
  bs += h->n * w->passCards + (partner ? 0 : s->value * w->passHeight + (oppMin < 10 ? (10 - oppMin) * w->passNear : 0));
  if (pa && pa < 10) bs += (10 - pa) * w->passPartnerNear;
  if (pa == 1 || pa == 2) bs += w->passPartner;
  if (all) altIndex[nalt] = -1, altScore[nalt++] = bs;
  if (!learned) NOTE(-1, bs);
  for (int j = 0; j < nt; j++) {
    const Move *m = &opts[top[j]];
    const int t = m->bomb ? 20 : m->value, rest = h->n - m->len;
    double v = ts[j] + t * w->followHeight;
    v += m->bomb ? bombCost(w, m) + (s->bomb ? 0 : s->value * w->bombTrick) + ts[j] * w->bombPlan : t * w->followHeightLate * late;
    if (nx <= 5 && nx && !m->bomb) v -= t * w->followNear;
    if (tp[j] <= 2 && !w->plain2) {
      const int boss = !m->bomb && !canBeat(s, p, &u, m);
      v -= tp[j] == 2 ? (boss ? w->followTwoBoss : 0) : boss ? w->followLastBoss : w->followLast;
    }
    if (partner) v += m->bomb ? w->overPartnerBomb : w->overPartner + s->value * w->overPartnerHeight;
    if (!m->bomb && t >= 14 && w->followHigh != 0 && canBeat(s, p, &u, m)) v += w->followHigh;
    if (m->bomb) {
      v += danger ? w->followBombDanger : rest <= 6 ? w->followBombClose : w->followBomb + rest * w->followBombRest;
      if (s->bomb) v -= 2;
      // The next line spares most calls of canBeat(): it asks only where the
      // bonus could make the move the best. A negative followBoss, as the tuned
      // Expert has, is a charge, so there a move that would lose the lead by it
      // can escape it (0.4% of the follows). The numbers were tuned with this.
    } else if ((watching || all || v - (rest <= 10 ? w->followBoss : 2) < bs) && !canBeat(s, p, &u, m)) v -= rest <= 10 ? w->followBoss : 2;
    if (all) altIndex[nalt] = top[j], altScore[nalt++] = v;
    if (!learned) NOTE(top[j], v);
    if (v < bs) best = top[j], bs = v;
  }
  if (all) describe(s, p, &u, top, tp, ts, nt);
  if (learned) best = altIndex[refine(&net[team])];
  if (learned && watching) for (int j = 0; j < nalt; j++) NOTE(altIndex[j], -altScore[j] * heat);
  return best;
}

// ---- turn order ----
static void doPass(State *s) {
  notePass(s, s->turn);
  if (++s->passes == 3) {
    s->turn = s->h[s->leader].n ? s->leader : (s->leader + 2) & 3;
    s->type = NONE;
    s->bomb = 0;
    s->passes = 0;
  } else s->turn = (s->turn + 1) & 3;
}
static void skipFinished(State *s) {
  for (int guard = 0; !s->h[s->turn].n && guard < 8; guard++) {
    if (s->type == NONE) { s->turn = (s->turn + 2) & 3; return; }
    doPass(s);
  }
}
static void played(State *s, int p, int type, int value, int bomb) {
  s->type = type; s->value = value; s->bomb = bomb; s->leader = p; s->passes = 0;
  if (!s->h[p].n) {
    s->order[s->norder++] = p;
    for (int i = 0; i < s->norder - 1; i++) if (s->order[i] == ((p + 2) & 3)) { s->over = 1; return; }
  }
  s->turn = (p + 1) & 3;
  skipFinished(s);
}
// Levels won (positive) or lost by team 0.
static int outcome(const State *s) {
  int o[4], n = s->norder;
  for (int i = 0; i < n; i++) o[i] = s->order[i];
  for (int p = 0; p < 4; p++) {
    int in = 0;
    for (int i = 0; i < s->norder; i++) in |= s->order[i] == p;
    if (!in) o[n++] = p;
  }
  int place = 1;
  while (o[place - 1] != ((o[0] + 2) & 3)) place++;
  const int d = place == 2 ? 3 : place == 3 ? 2 : 1;
  return o[0] & 1 ? -d : d;
}
static int playOut(State *s) {
  for (int steps = 0; !s->over && steps < 3000; steps++) {
    const int p = s->turn, i = choose(s, p);
    if (tracing && ntrace < 1024) {
      u8 *t = &trace[4 * ntrace++];
      t[0] = p;
      t[1] = i < 0 ? 255 : opts[i].type;
      t[2] = i < 0 ? 0 : opts[i].value;
      t[3] = i < 0 ? 0 : opts[i].type == FULL ? opts[i].p : opts[i].suit;
    }
    if (i < 0) { doPass(s); skipFinished(s); }
    else {
      const Move m = opts[i];
      removeMove(&s->h[p], &m);
      played(s, p, m.type, m.value, m.bomb);
    }
  }
  return outcome(s);
}

// ---- deals of the hidden cards (sampleLearned in agents/belief.mjs) ----
static const u8 PAIRS[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
static void sample(u8 out[3][54]) {
  int left[3];
  for (int i = 0; i < 3; i++) {
    left[i] = room[i];
    for (int k = 0; k < 54; k++) out[i][k] = 0, left[i] -= forced[k][i];
  }
  int kinds[54], n = 0;
  for (int a = 1; a <= 2; a++) // the kinds with the fewest allowed seats first
    for (int k = 0; k < 54; k++) if (hidden[k] && allowed[k][0] + allowed[k][1] + allowed[k][2] == a) kinds[n++] = k;
  const int first = n;
  for (int k = 0; k < 54; k++) if (hidden[k] && allowed[k][0] + allowed[k][1] + allowed[k][2] == 3) kinds[n++] = k;
  for (int i = n - 1; i > first; i--) {
    const int j = first + rnd() % (u64)(i - first + 1), t = kinds[i];
    kinds[i] = kinds[j]; kinds[j] = t;
  }
  for (int x = 0; x < n; x++) {
    const int k = kinds[x], u = hidden[k];
    int ok[6], no = 0;
    double tot = 0;
    for (int j = 0; j < (u == 2 ? 6 : 3); j++) {
      int c[3] = {0, 0, 0}, good = 1;
      c[PAIRS[j][0]]++;
      if (u == 2) c[PAIRS[j][1]]++;
      for (int i = 0; i < 3; i++) {
        const int f = c[i] - forced[k][i];
        if (f < 0 || f > left[i] || (f > 0 && !allowed[k][i])) good = 0;
      }
      if (good) ok[no++] = j, tot += probs[k][j];
    }
    if (!no) continue; // cannot happen when the inputs agree
    int pick = ok[no - 1];
    if (tot > 0) {
      double r = unif() * tot;
      for (int i = 0; i < no; i++) {
        if (r < probs[k][ok[i]]) { pick = ok[i]; break; }
        r -= probs[k][ok[i]];
      }
    } else pick = ok[rnd() % (u64)no];
    int c[3] = {0, 0, 0};
    c[PAIRS[pick][0]]++;
    if (u == 2) c[PAIRS[pick][1]]++;
    for (int i = 0; i < 3; i++) out[i][k] = c[i], left[i] -= c[i] - forced[k][i];
  }
}

// ---- what the plays so far say about a deal ----
// The hand's events in order, plays and passes: the seat, the trick before it
// and the cards it played. A deal is weighed by how likely Expert, in each
// other seat, was to do what that seat did, holding what the deal gives it.
#define MAXE 256
static u8 evSeat[MAXE], evTrick[MAXE][4], evMove[MAXE][4], evCards[MAXE][54];
static u32 dealt[MAXW]; // which deal each world of search() uses
static double weight[4 * MAXW], logw[4 * MAXW], doubt = 0.05;
static int nev, inferring;
static u8 evWeak[MAXE][4][8]; // State.weak before each event
u8 *EXPORT(p_ev_seat)(void) { return evSeat; }
u8 *EXPORT(p_ev_trick)(void) { return &evTrick[0][0]; }
u8 *EXPORT(p_ev_move)(void) { return &evMove[0][0]; }
u8 *EXPORT(p_ev_cards)(void) { return &evCards[0][0]; }
double *EXPORT(p_weight)(void) { return weight; }
u32 *EXPORT(p_dealt)(void) { return dealt; }

// e^x for x <= 0, to about 3 parts in 1,000.
static inline double fall(double x) {
  if (x < -30) return 0;
  const double y = 1 + x / 256 * (1 + x / 512);
  double z = y;
  for (int i = 0; i < 8; i++) z *= z;
  return z;
}
// ln x for x > 0.
static inline double ln(double x) {
  union { double d; u64 u; } v = {x};
  const int e = (int)(v.u >> 52) - 1023;
  v.u = (v.u & 0xFFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
  const double t = (v.d - 1.4142135623730951) / (v.d + 1.4142135623730951), q = t * t;
  return (e + 0.5) * 0.6931471805599453 + 2 * t * (1 + q * (1.0 / 3 + q * (1.0 / 5 + q * (1.0 / 7 + q / 9))));
}
static void giveBack(Hand *h, const u8 *kinds) {
  const int wk = (level - 2) * 4 + 1;
  for (int k = 0; k < 54; k++) {
    const int c = kinds[k];
    if (!c) continue;
    h->n += c;
    if (k == wk) { h->wild += c; h->key += c * WILDUNIT; continue; }
    const int r = rankOf(k);
    h->k[k] += c; h->rc[r] += c; h->m1 |= 1u << r;
    if (k < 52) h->sm[k & 3] |= 1u << r;
    h->key += c * unit(r);
  }
}
static u64 packed(const u8 *kinds) {
  const int wk = (level - 2) * 4 + 1;
  u64 d = 0;
  for (int k = 0; k < 54; k++) if (kinds[k]) d += kinds[k] * (k == wk ? WILDUNIT : unit(rankOf(k)));
  return d;
}
// How likely seat p was to make event e from the state before it.
static double likely(const State *s, int p, int e) {
  const Hand *h = &s->h[p];
  const int lead = s->type == NONE;
  const int n = genMoves(h, s->type, lead ? -1 : s->value, lead ? 0 : s->bomb, opts);
  const double flat = 1.0 / (n + !lead);
  if (evMove[e][0] == NONE) {
    if (!n) return 1;
    seen = -1;
  } else {
    const u64 d = packed(evCards[e]);
    seen = -2;
    for (int i = 0; i < n; i++)
      if (opts[i].d == d && opts[i].type == evMove[e][0] && opts[i].value == evMove[e][1]) { seen = i; break; }
    if (seen == -2) return doubt * flat;
  }
  watching = 1; nscores = 0; seenScore = 1e300;
  const int best = choose(s, p);
  watching = 0;
  if (!nscores) return best == seen ? 1 - doubt : doubt * flat; // a rule decided, not the scores
  double low = scores[0], sum = 0;
  for (int i = 1; i < nscores; i++) if (scores[i] < low) low = scores[i];
  for (int i = 0; i < nscores; i++) sum += fall((low - scores[i]) / heat);
  const double q = seenScore == 1e300 ? 0 : fall((low - seenScore) / heat) / sum;
  return (1 - doubt) * q + doubt * flat;
}
static void dealWorld(State *s, u32 seed, u32 w) {
  rs = ((u64)seed << 32 | w) * 0xD1342543DE82EF95ull;
  u8 deal[3][54];
  sample(deal);
  *s = root;
  for (int i = 0; i < 3; i++) setHand(&s->h[rel[i]], deal[i]);
}
// Weighs `m` deals and picks `n` of them for search(), each in proportion to
// its weight, in random order. A few deals would often take nearly all the
// weight, and a search on them would play as if it saw the cards. So when the
// weights are worth fewer than `least` deals (their sum squared over the sum
// of their squares), they are all raised to the power below 1 that makes them
// worth that many. Returns that power.
static double power(int m, double b, double top, double *sum) {
  double a = 0, q = 0;
  for (int w = 0; w < m; w++) { const double x = fall(b * (logw[w] - top)); weight[w] = x; a += x; q += x * x; }
  *sum = a;
  return a * a / q;
}
double EXPORT(infer)(int m, int n, u32 seed, double temperature, double epsilon, double least) {
  heat = temperature; doubt = epsilon;
  double top = -1e300;
  for (int w = 0; w < m; w++) {
    State s;
    dealWorld(&s, seed, w);
    double x = 0;
    for (int e = nev - 1; e >= 0; e--) {
      const int p = evSeat[e];
      if (evMove[e][0] != NONE) giveBack(&s.h[p], evCards[e]);
      if (p == root.turn) continue;
      s.turn = p;
      s.type = evTrick[e][0]; s.value = evTrick[e][1]; s.bomb = evTrick[e][2]; s.leader = evTrick[e][3];
      __builtin_memcpy(s.weak, evWeak[e], sizeof s.weak);
      x += ln(likely(&s, p, e));
    }
    logw[w] = x;
    if (x > top) top = x;
  }
  double sum, b = 1;
  if (power(m, 1, top, &sum) < least) {
    double lo = 0, hi = 1;
    for (int i = 0; i < 12; i++) {
      b = (lo + hi) / 2;
      if (power(m, b, top, &sum) < least) hi = b; else lo = b;
    }
    power(m, b = lo, top, &sum);
  }
  rs = seed * 0x9E3779B97F4A7C15ull + 1;
  double at = unif(), c = 0;
  int i = 0;
  for (int w = 0; w < m && i < n; w++) {
    c += weight[w] * n / sum;
    while (i < n && at + i < c) dealt[i++] = w;
  }
  while (i < n) { dealt[i] = dealt[i - 1]; i++; }
  for (i = n - 1; i > 0; i--) {
    const int j = rnd() % (u64)(i + 1);
    const u32 t = dealt[i];
    dealt[i] = dealt[j]; dealt[j] = t;
  }
  return b;
}
// Takes in the `n` events of the hand so far, after position(): what each seat
// passed on, before every event and now.
void EXPORT(remember)(int n) {
  State s;
  __builtin_memset(&s, 0, sizeof s);
  for (int p = 0; p < 4; p++) s.h[p].n = 1;
  nev = n;
  for (int e = 0; e < n; e++) {
    __builtin_memcpy(evWeak[e], s.weak, sizeof s.weak);
    s.type = evTrick[e][0]; s.value = evTrick[e][1]; s.leader = evTrick[e][3];
    if (evMove[e][0] == NONE) notePass(&s, evSeat[e]);
  }
  __builtin_memcpy(root.weak, s.weak, sizeof s.weak);
}
// Writes deal `w` to `given`, for the seats in rel.
void EXPORT(show_deal)(u32 seed, u32 w) {
  rs = ((u64)seed << 32 | w) * 0xD1342543DE82EF95ull;
  u8 deal[3][54];
  sample(deal);
  for (int i = 0; i < 3; i++) __builtin_memcpy(given[rel[i]], deal[i], 54);
}
void EXPORT(use_inferred)(int on) { inferring = on; }

// ---- entry points ----
void EXPORT(init)(int lv) {
  level = lv;
  for (int s0 = 1; s0 <= 10; s0++) {
    straightMask[s0] = 0;
    for (int i = 0; i < 5; i++) straightMask[s0] |= 1u << RUNR(s0 + i);
  }
  for (int t = 0; t < 2; t++) {
    const Weights *w = &W[t];
    buildParts(t);
    W[t].plain2 = w->leadLast == 0 && w->leadLastBoss == 0 && w->leadTwoBoss == 0 && w->followLast == 0 && w->followLastBoss == 0 && w->followTwoBoss == 0;
    for (int i = 0; i < 1 << CACHE_BITS; i++) cache[t][i].key = 0;
  }
}
// The position before the choice: `given` holds the known hands by kind.
void EXPORT(position)(int turn, int type, int value, int bomb, int leader, int passes, int norder, int o0, int o1, int o2) {
  root.type = type; root.value = value; root.bomb = bomb; root.leader = leader;
  root.turn = turn; root.passes = passes; root.norder = norder; root.over = 0;
  root.order[0] = o0; root.order[1] = o1; root.order[2] = o2;
  for (int p = 0; p < 4; p++) setHand(&root.h[p], given[p]);
  __builtin_memset(root.weak, 0, sizeof root.weak);
  nev = 0;
}
// Plays the root position out as it stands; keeps the moves in `trace`.
int EXPORT(replay)(void) {
  State s = root;
  tracing = 1; ntrace = 0;
  const int v = playOut(&s);
  tracing = 0;
  return v;
}
int EXPORT(traced)(void) { return ntrace; }
// The choice of the player to move by its weights: an index into the list of
// moves(), or -1 for a pass. planned[i] becomes the plan's score after move i
// and `count` their number. Only the player's own hand and the public counts
// matter, so the hidden cards may be dealt in any way that keeps to them.
static double planned[1024];
double *EXPORT(p_planned)(void) { return planned; }
static int count, likedIndex[25], liked;
static double likedScore[25];
int EXPORT(options)(void) { return count; }
// With a network: the choices it scored (indices like pick()'s) and the scores.
int EXPORT(n_liked)(void) { return liked; }
int *EXPORT(p_liked_index)(void) { return likedIndex; }
double *EXPORT(p_liked_score)(void) { return likedScore; }
int EXPORT(pick)(void) {
  const int p = root.turn, lead = root.type == NONE;
  State s = root;
  u8 deal[3][54];
  rs = 1;
  sample(deal);
  for (int i = 0; i < 3; i++) setHand(&s.h[rel[i]], deal[i]);
  nalt = 0;
  const int best = choose(&s, p);
  liked = net[p & 1].on != 0 ? nalt : 0;
  for (int j = 0; j < liked; j++) likedIndex[j] = altIndex[j], likedScore[j] = altScore[j];
  count = genMoves(&s.h[p], s.type, lead ? -1 : s.value, lead ? 0 : s.bomb, opts);
  Unseen u; u.ready = 0;
  setTop(&s, p, &u, &W[p & 1]);
  for (int i = 0; i < count; i++) planned[i] = planScore(s.h[p].key - opts[i].d, p & 1);
  return best;
}
// Side 0's weights against side 1's: `n` random deals at one level, each played
// from both sides. Returns side 0's levels, summed over the 2n hands.
static double squares;
int EXPORT(arena)(int lv, u32 seed, int n) {
  init(lv);
  int total = 0;
  squares = 0;
  for (int d = 0; d < n; d++) {
    rs = ((u64)seed << 32 | (u32)d) * 0xD1342543DE82EF95ull;
    u8 c[108], hand[4][54];
    for (int i = 0; i < 108; i++) c[i] = i % 54;
    for (int i = 107; i > 0; i--) {
      const int j = rnd() % (u64)(i + 1), t = c[i];
      c[i] = c[j]; c[j] = t;
    }
    __builtin_memset(hand, 0, sizeof hand);
    for (int i = 0; i < 108; i++) hand[i & 3][c[i]]++;
    const int first = rnd() & 3;
    int net = 0;
    for (int side = 0; side < 2; side++) {
      State s;
      __builtin_memset(&s, 0, sizeof s);
      s.type = NONE;
      s.turn = (first + side) & 3;
      for (int p = 0; p < 4; p++) setHand(&s.h[(p + side) & 3], hand[p]);
      net += playOut(&s);
    }
    total += net;
    squares += net * net;
  }
  return total;
}
double EXPORT(arena_squares)(void) { return squares; }
// ---- training positions for the network ----
// Plays `n` self-play hands at one level with side 0's weights and network on
// both sides. At a share `rate` of the choices it plays every alternative out
// from the real position, all by the same policy, and writes a record: the
// number of alternatives, the one played, the seat's sign, ctx, then for each
// its description and the levels it won for the chooser's side. The real
// hidden cards are one fair draw of what the chooser could face, so the
// results are noisy but not biased, and the description holds nothing hidden.
// Returns the bytes written; stops early rather than overflow.
static int8_t harvested[1 << 22];
int8_t *EXPORT(p_harvested)(void) { return harvested; }
int EXPORT(harvest)(int lv, u32 seed, int n, double rate) {
  init(lv);
  __builtin_memcpy(&W[1], &W[0], sizeof W[0]);
  __builtin_memcpy(&net[1], &net[0], sizeof net[0]);
  int out = 0;
  for (int d = 0; d < n; d++) {
    rs = ((u64)seed << 32 | (u32)d) * 0xD1342543DE82EF95ull;
    u8 c[108], hand[4][54];
    for (int i = 0; i < 108; i++) c[i] = i % 54;
    for (int i = 107; i > 0; i--) {
      const int j = rnd() % (u64)(i + 1), t = c[i];
      c[i] = c[j]; c[j] = t;
    }
    __builtin_memset(hand, 0, sizeof hand);
    for (int i = 0; i < 108; i++) hand[i & 3][c[i]]++;
    State s;
    __builtin_memset(&s, 0, sizeof s);
    s.type = NONE;
    s.turn = rnd() & 3;
    for (int p = 0; p < 4; p++) setHand(&s.h[p], hand[p]);
    while (!s.over) {
      const int p = s.turn, take = unif() < rate;
      harvesting = take;
      nalt = 0;
      const int best = choose(&s, p);
      harvesting = 0;
      const Move played_ = best < 0 ? opts[0] : opts[best];
      if (take && nalt > 1) {
        if (out + 3 + NCTX + nalt * (NOPT + 1) > (int)sizeof harvested) return out;
        const int k = nalt;
        Move ms[25];
        int index[25];
        for (int j = 0; j < k; j++) { index[j] = altIndex[j]; if (index[j] >= 0) ms[j] = opts[index[j]]; }
        harvested[out] = k;
        harvested[out + 1] = 0;
        for (int j = 0; j < k; j++) if (index[j] == best) harvested[out + 1] = j;
        harvested[out + 2] = p;
        __builtin_memcpy(&harvested[out + 3], ctx, NCTX);
        int8_t *o = &harvested[out + 3 + NCTX];
        for (int j = 0; j < k; j++) __builtin_memcpy(o + j * (NOPT + 1), alt[j], NOPT);
        for (int j = 0; j < k; j++) {
          State x = s;
          if (index[j] < 0) { doPass(&x); skipFinished(&x); }
          else { removeMove(&x.h[p], &ms[j]); played(&x, p, ms[j].type, ms[j].value, ms[j].bomb); }
          const int v = playOut(&x);
          o[j * (NOPT + 1) + NOPT] = p & 1 ? -v : v;
        }
        out += 3 + NCTX + k * (NOPT + 1);
      }
      if (best < 0) { doPass(&s); skipFinished(&s); }
      else { removeMove(&s.h[p], &played_); played(&s, p, played_.type, played_.value, played_.bomb); }
    }
  }
  return out;
}
// Deals worlds from..to-1 and plays every candidate whose bit is set in each.
// results[c][w] is the outcome for the searcher's side. World w is dealt from
// the seed and w alone (or is the deal infer() picked for it), so calls can be
// split and repeated freely.
void EXPORT(search)(int from, int to, u32 lo, u32 hi, u32 seed) {
  const u64 mask = (u64)hi << 32 | lo;
  const int p = root.turn;
  const u8 *own = given[p];
  for (int w = from; w < to; w++) {
    State base;
    dealWorld(&base, seed, inferring ? dealt[w] : (u32)w);
    for (int c = 0; c < MAXC; c++) {
      if (!(mask >> c & 1)) continue;
      State s = base;
      if (candInfo[c][0] == NONE) { doPass(&s); skipFinished(&s); }
      else {
        u8 rest[54];
        for (int k = 0; k < 54; k++) rest[k] = own[k] - candCards[c][k];
        setHand(&s.h[p], rest);
        played(&s, p, candInfo[c][0], candInfo[c][1], candInfo[c][2]);
      }
      const int v = playOut(&s);
      results[c][w] = p & 1 ? -v : v;
    }
  }
}
