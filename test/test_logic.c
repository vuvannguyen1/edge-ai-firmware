/* Test logic tren may host: gcc -Imain test/test_logic.c main/logic.c -lm && ./a.out
 * So khop day du voi Python: pipeline/tools/check_firmware_host.py (repo EdgeAI) */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "logic.h"

#define C (5 + NUM_CLASSES)

/* dat 1 vat o o (i,j) muc stride 16 (15x20): scale 0.1, zp 0 -> q = logit * 10 */
static void put(int8_t *g, int W, int i, int j, int cls, int obj_q)
{
    int8_t *v = g + (i * W + j) * C;
    v[0] = v[1] = v[2] = v[3] = 0;          /* sig(0) = 0.5 -> tam o + 0.5, w = h = base */
    v[4] = obj_q;
    v[5 + cls] = 100;
}

int main(void)
{
    static int8_t g[15 * 20 * C];
    memset(g, -100, sizeof g);                       /* obj ~ 0 */
    put(g, 20, 7, 2, 1, 50);                         /* cup ben trai */
    put(g, 20, 7, 3, 1, 40);                         /* cup chong len cai tren -> NMS bo */
    put(g, 20, 7, 17, 1, 50);                        /* cup ben phai */
    put(g, 20, 2, 10, 3, 50);                        /* book giua */
    det_level_t lv = {g, 15, 20, 0.1f, 0};
    det_t d[64];
    const float thr[NUM_CLASSES] = {0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.35f};
    int n = decode_levels(&lv, 1, 2.0f, thr, 0.5f, d, 20);
    assert(n == 3);
    const float thr_book_hi[NUM_CLASSES] = {0.35f, 0.35f, 0.35f, 0.999f, 0.35f, 0.35f, 0.35f};
    assert(decode_levels(&lv, 1, 2.0f, thr_book_hi, 0.5f, d, 20) == 2);   /* nguong rieng lop: bo book */
    n = decode_levels(&lv, 1, 2.0f, thr, 0.5f, d, 20);
    assert(d[0].score >= d[1].score && d[1].score >= d[2].score);

    char q[] = "  Co bao nhieu COC, xyz?? ";
    normalize_text(q);
    assert(!strcmp(q, "co bao nhieu coc xyz"));
    const char *vocab[] = {"bao", "co", "cup_obj", "nhieu"};
    const char *ph[] = {"chai nuoc", "coc"};
    const signed char pc[] = {0, 1};
    int32_t w[WORD_LEN], b[BYTE_LEN];
    encode_intent(q, vocab, 4, ph, pc, 2, w, b);
    assert(w[0] == 3 && w[1] == 2 && w[2] == 5 && w[3] == 4 && w[4] == 1 && w[5] == 0);
    assert(b[0] == 'c' + 2 && b[2] == ' ' + 2 && b[strlen(q)] == 0);

    float o[15] = {0};
    o[1] = 1; o[2 + 3] = 2; o[6 + 1] = 3;            /* trong pham vi, LOCATION, cup */
    int t;
    assert(decode_intent(o, &t) == 3 && t == 1);
    o[0] = 5;
    assert(decode_intent(o, &t) == 4);

    char a[256];
    const char *loc;
    make_answer(0, 1, d, n, a, sizeof a, &loc); puts(a); assert(strstr(a, "2"));
    make_answer(0, TARGET_ALL, d, n, a, sizeof a, &loc); puts(a); assert(strstr(a, "3"));
    make_answer(1, 2, d, n, a, sizeof a, &loc); puts(a); assert(strstr(a, "Không"));
    make_answer(3, 3, d, n, a, sizeof a, &loc); puts(a); assert(!strcmp(loc, "o giua"));
    make_answer(2, 8, d, n, a, sizeof a, &loc); puts(a); assert(!strcmp(a, "Có 2 loại đối tượng: cốc, sách."));
    make_answer(4, 0, d, n, a, sizeof a, &loc); puts(a);
    make_answer(1, TARGET_UNSPEC, d, n, a, sizeof a, &loc); puts(a);
    puts("OK");
    return 0;
}
