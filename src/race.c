/* Sampling as an exponential race, and draft trees that know its randomness.
 *
 * A request's seed fixes a unit exponential time E for every position and
 * token. The token at a position is the one with the least E/p, where p is its
 * probability: each token wins with probability p, independently at each
 * position, so the text has the model's distribution. The drafter can see the
 * same times before the target runs, and a token that it finds likely and that
 * is early in the race is likelier to win than one that is only likely. The
 * tree changes which tokens are verified, never which are drawn. After "Zero
 * Entropy Speculative Decoding" (arXiv 2612.25280). */
#include "race.h"
#include <float.h>
#include <math.h>
#include <string.h>

// SplitMix64's step and finalizer.
static uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static uint64_t race_key(uint64_t seed, uint64_t position) { return mix(mix(seed) ^ position); }

static double race_time(uint64_t key, uint32_t id) {
    return -log(((mix(key ^ ((uint64_t)id << 32)) >> 12) + 0.5) * 0x1p-52);
}

uint32_t citri_race_draw(const CitriCandidate *row, int count, double temperature, double top_p, double min_p,
                         uint64_t seed, uint64_t position) {
    int best = 0;
    for (int k = 1; k < count; ++k)
        if (row[k].logit > row[best].logit) best = k;
    if (temperature == 0) return row[best].id;
    double peak = row[best].logit, sum = 0, covered = 0, first = DBL_MAX;
    double weights[CITRI_RACE_CANDIDATES];
    for (int k = 0; k < count; ++k) sum += weights[k] = exp((row[k].logit - peak) / temperature);
    uint64_t key = race_key(seed, position);
    for (int k = 0; k < count && weights[k] >= min_p; ++k) {
        double time = race_time(key, row[k].id) / weights[k];
        if (time < first) first = time, best = k;
        if ((covered += weights[k]) >= top_p * sum) break;
    }
    return row[best].id;
}

/* The chance that a candidate wins the target's race, given the drafter's
 * scores and the race's times: a softmax, over the sixteen candidates and "none
 * of them" (score 0), of a linear function of the features below. A row for
 * each of the block's positions 0, 1, 2, 3-4, 5-8 and 9-14, by maximum
 * likelihood on 45,434 tokens that INT4 and Ora wrote in 72 replies. */
enum { FEATURES = 12 };
static const double SCORES[6][FEATURES] = {
#include "race-scores.inc"
};

typedef struct {
    double chance[16]; // the best first
    int candidate[16];
    double share[16], early[16]; // the logarithms of the drafter's probability and of 1/E
} Siblings;

static void siblings(Siblings *s, const float *row, int depth, int predecessor, double temperature, uint64_t key,
                     double parent_share, double parent_early) {
    static const int rows[] = {0, 1, 2, 3, 3, 4, 4, 4, 4};
    const double *w = SCORES[depth < 9 ? rows[depth] : 5];
    const float *logits = row + 16 * (1 + predecessor);
    double peak = -DBL_MAX, sum = 0, q[16], z[16], share[16], early[16], top = 0;
    for (int k = 0; k < 16; ++k) peak = fmax(peak, logits[k]);
    for (int k = 0; k < 16; ++k) sum += q[k] = exp((logits[k] - peak) / temperature);
    for (int k = 0; k < 16; ++k) {
        double p = q[k] / sum, time = fmax(race_time(key, (uint32_t)row[k]), 1e-9);
        double l = share[k] = log(fmax(p, 1e-7)), e = early[k] = -log(time);
        double f[FEATURES] = {1, l, l * l / 10, log(1 - fmin(p, 1 - 1e-5)), e, -fmin(time / fmax(p, 1e-7), 12), e * l / 5,
                              peak / 10, parent_share, parent_early, -log(sum), -e * log(sum)};
        z[k] = 0;
        for (int j = 0; j < FEATURES; ++j) z[k] += w[j] * f[j];
        top = fmax(top, z[k]);
    }
    sum = exp(-top);
    for (int k = 0; k < 16; ++k) sum += z[k] = exp(z[k] - top);
    for (int k = 0; k < 16; ++k) {
        int at = k;
        for (; at > 0 && s->chance[at-1] < z[k] / sum; --at) {
            s->chance[at] = s->chance[at-1], s->candidate[at] = s->candidate[at-1];
            s->share[at] = s->share[at-1], s->early[at] = s->early[at-1];
        }
        s->chance[at] = z[k] / sum, s->candidate[at] = k, s->share[at] = share[k], s->early[at] = early[k];
    }
}

int citri_race_tree(const float *lattice, int depths, int count, double temperature, uint64_t seed, uint64_t position,
                    CitriNode *nodes) {
    // For each row of the tree, its children, how many of them it has, and what it is.
    static _Thread_local Siblings children[CITRI_TREE_NODES + 1];
    int taken[CITRI_TREE_NODES + 1] = {0}, depth[CITRI_TREE_NODES + 1] = {0};
    double chance[CITRI_TREE_NODES + 1] = {1};
    siblings(&children[0], lattice, 0, 0, temperature, race_key(seed, position), 0, 0);
    int n = 0;
    while (n < count) {
        int row = -1;
        double best = -1;
        for (int r = 0; r <= n; ++r) {
            if (depth[r] == depths || taken[r] == 16) continue;
            double c = chance[r] * children[r].chance[taken[r]];
            if (c > best) best = c, row = r;
        }
        if (row < 0) break;
        const Siblings *s = &children[row];
        int k = taken[row]++, candidate = s->candidate[k], d = depth[row];
        nodes[n++] = (CitriNode){best, (uint32_t)lattice[272 * d + candidate], row};
        chance[n] = best;
        depth[n] = d + 1;
        if (d + 1 < depths)
            siblings(&children[n], lattice + 272 * (d + 1), d + 1, candidate, temperature, race_key(seed, position + d + 1),
                     s->share[k], s->early[k]);
    }
    return n;
}
