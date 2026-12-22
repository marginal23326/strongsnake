/* The two slow parts of training, for the CPU (bench-depth/nn/fastcells.py compiles this file and calls it; train.py uses it by default).
 *
 * train.py's dense way builds one float per plane and cell (2448 per 16x9 position, of which about 150 are 1) and multiplies the whole thing by
 * the first layer's weights. Here a position is instead the list of its active inputs, and the first layer is the sum of their weight rows
 * (forward) and the addition of the output's gradient to those rows (backward), as NNUE trainers do it. The same mathematics, so the same net up
 * to float rounding.
 *
 * Every function works on the positions [b0, b1) only, so the caller can run parts on threads. A position's list is idx[b * cap ...], len[b] long.
 */
#include <stdint.h>
#include <string.h>

/* The active inputs of each position, from the packed cells of train.py (`pack_cells`: low 4 bits what is in the cell, next 2 the territory).
 * cells + rows[b] * stride is the first cell of position b; perm + variant * n says which source cell each cell of the (mirrored) board is.
 * off[plane] is where that plane's inputs start (-1: plane switched off); planes as in train.py `build`.
 * info[4b..]: my territory cells, the enemy's, my head's cell, the enemy's head's cell (0 if it is not there). */
void features(const uint8_t *cells, int64_t stride, const int64_t *rows, const int64_t *p, int64_t b0, int64_t b1, int64_t n,
              const int32_t *perm, int64_t variant, const int32_t *off, int32_t *idx, int32_t *len, int32_t *info,
              int64_t canon, int64_t w, int64_t h, int64_t cap, int64_t near, int64_t near_base) {
    int32_t what[2][16], land[2][4];
    for (int me = 0; me < 2; me++) {
        for (int code = 0; code < 16; code++) {
            int plane = -1;
            if (code == 1) plane = 14;
            else if (code == 2 || code == 3) plane = (code - 2) != me;
            else if (code >= 4) plane = ((code - 4) / 6 == me ? 2 : 8) + (code - 4) % 6;
            what[me][code] = plane < 0 ? -1 : off[plane];
        }
        for (int t = 0; t < 4; t++) land[me][t] = t == 0 || t == 3 ? -1 : off[(t - 1) == me ? 15 : 16];
    }
    /* source[k]: the flip `variant`, then the mirror k (variants 0..3 are the plain mirrors; 4..7, for canon 2 on a square board, the
     * same followed by the diagonal). place: where the flip puts a cell. */
    int32_t source_of[8][n], place[n];
    int diag = canon == 2 && w == h;
    for (int k = 0; k < (diag ? 8 : 4); k++)
        for (int64_t i = 0; i < n; i++) source_of[k][i] = perm[variant * n + perm[k * n + i]];
    for (int64_t i = 0; i < n; i++) place[source_of[0][i]] = (int32_t)i;
    for (int64_t b = b0; b < b1; b++) {
        const uint8_t *c = cells + rows[b] * stride;
        int me = (int)p[b];
        const int32_t *source = source_of[0];
        if (canon)          /* my head to the low-left quarter (diag: and not above the diagonal), as train.py `build` and nn.rs do */
            for (int64_t i = 0; i < n; i++)
                if ((c[i] & 15) == 2 + me) {
                    int64_t x = place[i] % w, y = place[i] / w;
                    int fx = 2 * x > w - 1, fy = 2 * y > h - 1;
                    int above = diag && (fy ? h - 1 - y : y) > (fx ? w - 1 - x : x);
                    source = source_of[fx + 2 * fy + 4 * above];
                    break;
                }
        int32_t *out = idx + b * cap;
        int32_t m = 0, mine = 0, theirs = 0, head_me = -1, head_en = -1;
        for (int64_t i = 0; i < n; i++) {
            int v = c[source[i]];
            if (!v) continue;
            int code = v & 15, terr = v >> 4;
            if (code) {
                if (what[me][code] >= 0) out[m++] = what[me][code] + (int32_t)i;
                if (code == 2 + me) head_me = (int32_t)i;
                else if (code == 3 - me) head_en = (int32_t)i;
            }
            if (terr) {
                if (terr - 1 == me) mine++;
                else theirs++;
                if (land[me][terr] >= 0) out[m++] = land[me][terr] + (int32_t)i;
            }
        }
        if (near) {     /* the windows around the two heads, as train.py `build_near` */
            int64_t side_len = 2 * near + 1;
            for (int side = 0; side < 2; side++) {
                int32_t head = side ? head_en : head_me;
                if (head < 0) continue;
                for (int64_t dy = -near; dy <= near; dy++)
                    for (int64_t dx = -near; dx <= near; dx++) {
                        int64_t x = head % w + dx, y = head / w + dy, cls = -1;
                        if (x < 0 || y < 0 || x >= w || y >= h) cls = 14;
                        else {
                            int code = c[source[y * w + x]] & 15;
                            if (code == 1) cls = 12;
                            else if (code == 2 || code == 3) cls = (code - 2 != me) == !side ? 13 : -1;      /* the other head */
                            else if (code >= 4) cls = ((code - 4) / 6 == me ? 0 : 6) + (code - 4) % 6;
                        }
                        if (cls >= 0) out[m++] = (int32_t)(near_base + (side * 15 + cls) * side_len * side_len + (dy + near) * side_len + dx + near);
                    }
            }
        }
        len[b] = m;
        info[4 * b] = mine;
        info[4 * b + 1] = theirs;
        info[4 * b + 2] = head_me < 0 ? 0 : head_me;
        info[4 * b + 3] = head_en < 0 ? 0 : head_en;
    }
}

typedef float v8 __attribute__((vector_size(32), aligned(4), may_alias));

/* out[b] = bias + the sum of the rows w[input] of the position's inputs. w is [inputs][h], h a multiple of 8. */
#define SUM_ROWS(K) do { v8 a[K]; for (int q = 0; q < K; q++) a[q] = ((const v8 *)(bias + u))[q];                  \
        for (int32_t j = 0; j < count; j++) { const v8 *row = (const v8 *)(w + (int64_t)list[j] * h + u);          \
            for (int q = 0; q < K; q++) a[q] += row[q]; }                                                          \
        for (int q = 0; q < K; q++) ((v8 *)(out + b * h + u))[q] = a[q]; } while (0)

void first_forward(const float *w, const float *bias, int64_t h, const int32_t *idx, const int32_t *len, int64_t cap,
                   int64_t b0, int64_t b1, float *out) {
    for (int64_t b = b0; b < b1; b++) {
        const int32_t *list = idx + b * cap;
        int32_t count = len[b];
        int64_t u = 0;
        for (; u + 64 <= h; u += 64) SUM_ROWS(8);
        for (; u < h; u += 8) SUM_ROWS(1);
    }
}

/* The gradient: g[b] (the gradient of the h outputs) is added to the row of each of the position's inputs in gw ([inputs][h]). */
#define ADD_ROWS(K) do { v8 a[K]; for (int q = 0; q < K; q++) a[q] = ((const v8 *)(g + b * h + u))[q];             \
        for (int32_t j = 0; j < count; j++) { v8 *row = (v8 *)(gw + (int64_t)list[j] * h + u);                     \
            for (int q = 0; q < K; q++) row[q] += a[q]; } } while (0)

void first_backward(const float *g, int64_t h, const int32_t *idx, const int32_t *len, int64_t cap, int64_t b0, int64_t b1, float *gw) {
    for (int64_t b = b0; b < b1; b++) {
        const int32_t *list = idx + b * cap;
        int32_t count = len[b];
        int64_t u = 0;
        for (; u + 64 <= h; u += 64) ADD_ROWS(8);
        for (; u < h; u += 8) ADD_ROWS(1);
    }
}
