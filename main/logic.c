#include "logic.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const CLASS_NAMES[NUM_CLASSES] = {"bottle", "cup", "phone", "book", "mouse", "box", "toy_car"};
const char *const INTENT_NAMES[NUM_INTENTS] = {"COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"};
const char *const TARGET_NAMES[NUM_TARGETS] = {"bottle", "cup", "phone", "book", "mouse", "box", "toy_car",
                                               "ALL", "UNSPECIFIED"};

static const char *const VN[NUM_CLASSES] = {"chai", "cốc", "điện thoại", "sách", "chuột", "hộp", "xe đồ chơi"};

static float sig(float x) { return 1.f / (1.f + expf(-x)); }
static float clampf(float x, float hi) { return x < 0 ? 0 : x > hi ? hi : x; }

static int by_score(const void *a, const void *b)
{
    float d = ((const det_t *)b)->score - ((const det_t *)a)->score;
    return (d > 0) - (d < 0);
}

static float box_iou(const det_t *a, const det_t *b)
{
    float w = fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1);
    float h = fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1);
    if (w <= 0 || h <= 0) return 0;
    float inter = w * h;
    float u = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
    return inter / (u + 1e-9f);
}

#define MAX_CAND 512
int decode_levels(const det_level_t *lv, int nlv, float base_k, const float conf[NUM_CLASSES], float iou,
                  det_t *out, int max)
{
    static det_t cand[MAX_CAND];          /* toa do pixel 320x240 trong luc NMS (giong post.py) */
    const int C = 5 + NUM_CLASSES;
    int n = 0;
    float cmin = conf[0];
    for (int k = 1; k < NUM_CLASSES; k++) cmin = fminf(cmin, conf[k]);
    const float lc = logf(cmin / (1.f - cmin));     /* sig(obj) >= cmin <=> obj >= logit(cmin) */
    for (int l = 0; l < nlv; l++) {
        const det_level_t *L = &lv[l];
        const float s = (float)DET_IMG_H / L->H, base = 2.5f * s * base_k;
        const float othr = L->zp + lc / L->scale;
        const int qthr = othr > 127 ? 128 : (int)ceilf(othr);
        for (int i = 0; i < L->H; i++)
            for (int j = 0; j < L->W; j++) {
                const int8_t *v = L->q + (i * L->W + j) * C;
                if (v[4] < qthr) continue;                 /* phan lon o bi loai o day, khong tinh expf */
                int best = 0;
                for (int k = 1; k < NUM_CLASSES; k++) if (v[5 + k] > v[5 + best]) best = k;
                float dq[6];
                for (int k = 0; k < 5; k++) dq[k] = (v[k] - L->zp) * L->scale;
                dq[5] = (v[5 + best] - L->zp) * L->scale;
                float score = sig(dq[4]) * sig(dq[5]);
                if (score <= conf[best]) continue;         /* post.py: scores > conf, nguong cua lop */
                int idx = n;
                if (n < MAX_CAND) n++;
                else {                                     /* hiem: day thi thay box diem thap nhat */
                    idx = 0;
                    for (int k = 1; k < n; k++) if (cand[k].score < cand[idx].score) idx = k;
                    if (cand[idx].score >= score) continue;
                }
                float cx = (j + 2 * sig(dq[0]) - 0.5f) * s, cy = (i + 2 * sig(dq[1]) - 0.5f) * s;
                float tw = 2 * sig(dq[2]), th = 2 * sig(dq[3]);
                float w = tw * tw * base, h = th * th * base;
                cand[idx] = (det_t){best, score, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2};
            }
    }
    qsort(cand, n, sizeof(det_t), by_score);
    int keep = 0;
    for (int i = 0; i < n && keep < max; i++) {
        int ok = 1;
        for (int j = 0; j < keep && ok; j++)
            if (out[j].cls == cand[i].cls && box_iou(&out[j], &cand[i]) > iou) ok = 0;
        if (ok) out[keep++] = cand[i];
    }
    for (int i = 0; i < keep; i++) {     /* pixel -> 0..1 (cat bien nhu post.py) */
        out[i].x1 = clampf(out[i].x1, DET_IMG_W) / DET_IMG_W; out[i].x2 = clampf(out[i].x2, DET_IMG_W) / DET_IMG_W;
        out[i].y1 = clampf(out[i].y1, DET_IMG_H) / DET_IMG_H; out[i].y2 = clampf(out[i].y2, DET_IMG_H) / DET_IMG_H;
    }
    return keep;
}

void normalize_text(char *s)
{
    char *w = s;
    int space = 1;                          /* bo khoang trang dau chuoi */
    for (const char *r = s; *r; r++) {
        char c = *r;
        if (c >= 'A' && c <= 'Z') c = c - 'A' + 'a';
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) { *w++ = c; space = 0; }
        else if (!space) { *w++ = ' '; space = 1; }
    }
    if (w > s && w[-1] == ' ') w--;
    *w = 0;
}

static int lookup(const char *tok, size_t len, const char *const *vocab, int nv)
{
    for (int k = 0; k < nv; k++)
        if (strlen(vocab[k]) == len && !memcmp(vocab[k], tok, len)) return k + 2;
    return 1;
}

void encode_intent(const char *norm, const char *const *vocab, int nv,
                   const char *const *phrases, const signed char *phrase_cls, int np,
                   int32_t word_ids[WORD_LEN], int32_t byte_ids[BYTE_LEN])
{
    memset(word_ids, 0, WORD_LEN * sizeof(int32_t));
    memset(byte_ids, 0, BYTE_LEN * sizeof(int32_t));
    for (int i = 0; norm[i] && i < BYTE_LEN; i++) byte_ids[i] = (uint8_t)norm[i] + 2;

    int n = 0;
    const char *p = norm;
    while (*p && n < WORD_LEN) {
        int hit = -1;
        size_t plen = 0;
        for (int k = 0; k < np && hit < 0; k++) {           /* cum ten vat, khop o ranh gioi tu */
            plen = strlen(phrases[k]);
            if (!strncmp(p, phrases[k], plen) && (p[plen] == ' ' || p[plen] == 0)) hit = k;
        }
        if (hit >= 0) {
            char tok[24];
            int tl = snprintf(tok, sizeof tok, "%s_obj", CLASS_NAMES[(int)phrase_cls[hit]]);
            word_ids[n++] = lookup(tok, tl, vocab, nv);
            p += plen;
        } else {
            size_t len = strcspn(p, " ");
            word_ids[n++] = lookup(p, len, vocab, nv);
            p += len;
        }
        while (*p == ' ') p++;
    }
}

static int argmax(const float *v, int n)
{
    int b = 0;
    for (int k = 1; k < n; k++) if (v[k] > v[b]) b = k;
    return b;
}

int decode_intent(const float *out15, int *target)
{
    *target = argmax(out15 + 6, NUM_TARGETS);
    if (argmax(out15, 2) == 0) return 4;                    /* scope index 0 = OUT_OF_SCOPE */
    return argmax(out15 + 2, 4);                            /* COUNT EXIST LIST LOCATION */
}

void make_answer(int intent, int target, const det_t *d, int n, char *out, size_t sz, const char **loc)
{
    *loc = "";
    const char *name = INTENT_NAMES[intent];
    if (!strcmp(name, "OUT_OF_SCOPE")) {
        snprintf(out, sz, "Câu hỏi nằm ngoài phạm vi.");
        return;
    }
    if (!strcmp(name, "LIST")) {
        int seen[NUM_CLASSES] = {0}, k = 0;
        for (int i = 0; i < n; i++) k += !seen[d[i].cls]++;
        if (!k) { snprintf(out, sz, "Không có đối tượng nào trong ảnh."); return; }
        size_t p = snprintf(out, sz, "Có %d loại đối tượng", k);
        const char *sep = ":";
        for (int c = 0; c < NUM_CLASSES && p < sz; c++)
            if (seen[c]) { p += snprintf(out + p, sz - p, "%s %s", sep, VN[c]); sep = ","; }
        if (p < sz) snprintf(out + p, sz - p, ".");
        return;
    }
    if (target == TARGET_UNSPEC) {
        snprintf(out, sz, "Không xác định được đối tượng trong câu hỏi.");
        return;
    }
    int all = target == TARGET_ALL, cnt = 0, best = -1;
    for (int i = 0; i < n; i++)
        if (all || d[i].cls == target) { cnt++; if (best < 0) best = i; }   /* d da sort theo score */
    const char *vn = all ? "đối tượng" : VN[target];
    if (!strcmp(name, "COUNT")) {
        snprintf(out, sz, "Có %d %s.", cnt, vn);
    } else if (!strcmp(name, "EXIST")) {
        snprintf(out, sz, cnt ? "Có %s trong ảnh." : "Không có %s trong ảnh.", vn);
    } else if (best < 0) {
        snprintf(out, sz, "Không thấy %s trong ảnh.", vn);
    } else {
        float cx = (d[best].x1 + d[best].x2) / 2;
        *loc = cx < 1.f / 3 ? "ben trai" : cx < 2.f / 3 ? "o giua" : "ben phai";
        snprintf(out, sz, "%s nằm %s.", all ? VN[d[best].cls] : vn,
                 cx < 1.f / 3 ? "bên trái" : cx < 2.f / 3 ? "ở giữa" : "bên phải");
    }
}
