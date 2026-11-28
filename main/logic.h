/* Logic thuan C (khong phu thuoc IDF) -> test duoc tren may host: test/test_logic.c */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NUM_CLASSES 7   /* thu tu = classes.txt cua dataset */
#define NUM_INTENTS 5
#define NUM_TARGETS 9   /* 7 lop + ALL + UNSPECIFIED (head target cua IntentSLMQA-v2) */
#define TARGET_ALL  7
#define TARGET_UNSPEC 8
#define WORD_LEN    32  /* input word_ids cua model intent */
#define BYTE_LEN    128 /* input byte_ids cua model intent */
#define DET_IMG_W   320
#define DET_IMG_H   240

extern const char *const CLASS_NAMES[NUM_CLASSES];
extern const char *const INTENT_NAMES[NUM_INTENTS];
extern const char *const TARGET_NAMES[NUM_TARGETS];

typedef struct { int cls; float score, x1, y1, x2, y2; } det_t;   /* toa do chuan hoa 0..1 */

/* Mot muc dau ra detection (NHWC int8 [H][W][12] = tx, ty, tw, th, obj, 7 class logits), stride suy tu H. */
typedef struct { const int8_t *q; int H, W; float scale; int zp; } det_level_t;

/* Decode kieu pipeline/det/post.py (mot nhan moi o): cx = (j + 2 sig(tx) - 0.5) * s, w = (2 sig(tw))^2 * base,
 * base = 2.5 * s * base_k, score = sig(obj) * sig(cls). Giu box co score > conf[lop] (nguong RIENG tung lop).
 * Loc som trong mien int8 theo obj voi nguong nho nhat (sig(cls) <= 1). NMS theo lop.
 * Tra ve so box (sap theo score giam dan), toa do chuan hoa 0..1. */
int decode_levels(const det_level_t *lv, int nlv, float base_k, const float conf[NUM_CLASSES], float iou,
                  det_t *out, int max);

/* = common.normalize cho chuoi da bo dau (web bo dau truoc khi gui): chu thuong, ky tu ngoai [a-z0-9] -> ' ',
 * gop khoang trang, cat 2 dau. Sua tai cho. */
void normalize_text(char *s);

/* Ma hoa cau da normalize cho IntentSLMQA-v2:
 *   word: cum ten vat -> "<lop>_obj", tra vocab (vocab[k] co id k+2), khong co -> 1, pad 0
 *   byte: byte cua cau + 2, pad 0 */
void encode_intent(const char *norm, const char *const *vocab, int nv,
                   const char *const *phrases, const signed char *phrase_cls, int np,
                   int32_t word_ids[WORD_LEN], int32_t byte_ids[BYTE_LEN]);

/* Luat quanh model intent (= pipeline/intent/rules.py, bang trong models/intent_rules.h):
 * intent_rewrite: cau da normalize -> viet lai teencode / viet tat ("bn" -> "bao nhieu" | "ban", "dt" -> "dien thoai",
 *   "ko" -> "khong"...), gop chu lap >= 3 lan ("naooo" -> "nao"). Ghi vao out (toi da sz - 1 ky tu, cat o ranh gioi tu).
 * intent_oos_rule: tren cau da viet lai, tra 1 = hoi thuoc tinh vat (mau, gia, hang, nang, pin...), 2 = nhac vat ngoai
 *   7 lop va khong nhac vat nao trong 7 lop (in_phr = obj_phrases), 0 = khong ap luat. Luat chi ep OUT_OF_SCOPE. */
void intent_rewrite(const char *in, char *out, size_t sz);
int intent_oos_rule(const char *t, const char *const *in_phr, int n_in);
extern const char *const INTENT_RULE_NAMES[3];

/* out15: 15 logit (scope 2 | operation 4 | target 9). Tra intent index (INTENT_NAMES), *target = index TARGET_NAMES */
int decode_intent(const float *out15, int *target);

/* Tra loi tu ket qua detector. *loc = "ben trai" / "o giua" / "ben phai" (LOCATION, chung ket) hoac "" */
void make_answer(int intent, int target, const det_t *d, int n, char *out, size_t sz, const char **loc);

#ifdef __cplusplus
}
#endif
