#pragma once
#include "logic.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IMG_W 320
#define IMG_H 240
#define IMG_BYTES (IMG_W * IMG_H * 3)

typedef struct { int us_pre, us_invoke, us_post; } det_timing_t;

int infer_init(void);                                       /* 0 = ok */
void infer_task_init(void);                                 /* goi 1 lan dau task infer (dual core esp-nn neu bat) */
void infer_input_rgb888(const uint8_t *rgb);                /* anh 320x240 RGB888 -> tensor input int8 */
void infer_input_rgb565(const uint8_t *fb);                 /* frame camera 320x240 RGB565 (byte cao truoc) */
int infer_detect(det_t *out, int max, det_timing_t *t);     /* chay tren input da nap; so box, <0 loi */
int infer_intent(const char *norm_q, int *target);          /* index INTENT_NAMES, <0 loi */
/* Intent co luat (= pipeline/intent/rules.py): viet lai teencode (-> rewritten, sz byte) -> model -> luat ep
 * OUT_OF_SCOPE (*rule = 1 thuoc tinh vat, 2 vat ngoai 7 lop, 0 khong). Tra index INTENT_NAMES, <0 loi */
int infer_intent_rules(const char *norm_q, char *rewritten, size_t sz, int *target, int *rule);
float *infer_class_thresh(void);                            /* mang NUM_CLASSES nguong score (doi duoc luc chay) */
void infer_det_info(char *js, size_t sz);                   /* JSON: model nhung (so byte, crc), base_k, nguong */

/* Tien xu ly anh CAMERA truoc detection (chinh luc chay qua web GET /pre). Mac dinh {0,100,100,100} = giu nguyen
 * anh (dung nhu luc train). Thu tu: gamma -> tuong phan (quanh muc 128) -> do sang -> bao hoa. */
typedef struct {
    int bright;     /* -100..100: cong vao gia tri pixel 0..255 */
    int contrast;   /* 50..200 %: he so gian quanh 128 */
    int gamma;      /* 50..200 %: x^(100/gamma), > 100 = sang vung toi */
    int sat;        /* 0..200 %: bao hoa so voi do sang Y (0 = anh xam) */
} pre_t;
void infer_pre_set(const pre_t *p);                         /* kep trong khoang hop le roi dung lai bang tra */
pre_t infer_pre_get(void);
void infer_pre_rgb565(const uint8_t *in, uint8_t *out);     /* frame RGB565 -> RGB565 sau tien xu ly (xem truoc) */

#ifdef __cplusplus
}
#endif
