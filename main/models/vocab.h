#pragma once
/* sinh boi pipeline/tools/export_firmware.py */
#define DET_BASE_K 2.0000f   /* base box = 2.5 * stride * DET_BASE_K (det_k trong summary.json) */
/* nguong score rieng tung lop bottle cup phone book mouse box toy_car (class_thresh.json canh file detection) */
#define DET_CLASS_THRESH {0.225f, 0.350f, 0.425f, 0.275f, 0.350f, 0.350f, 0.125f}
extern const char *const vocab[];
extern const int vocab_len;
extern const char *const obj_phrases[];
extern const signed char obj_phrase_cls[];
extern const int obj_phrase_len;
