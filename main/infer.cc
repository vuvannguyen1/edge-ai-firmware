#include "infer.h"
#include <math.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_rom_crc.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "model_config.h"
#if CONFIG_INFER_DUAL_CORE
#include "esp_nn_multicore.h"
#endif

static const char *TAG = "infer";

void infer_task_init(void)
{
#if CONFIG_INFER_DUAL_CORE
    esp_nn_dual_core_enable();                 /* goi tu core suy luan: worker sang core con lai */
    ESP_LOGI(TAG, "esp-nn dual core: %s", esp_nn_dual_core_active() ? "bat" : "khong bat duoc (thieu RAM)");
#endif
}

static tflite::MicroInterpreter *s_det, *s_txt;
static float s_thr[NUM_CLASSES] = DET_CLASS_THRESH;   /* nguong theo lop (vocab.h), web /thr doi luc chay */
static const float s_base_k = DET_BASE_K;              /* he so box (det_k trong summary.json cua model) */
static unsigned s_det_len, s_det_crc;                  /* model detection nhung trong firmware (models/det_model.cc) */
static det_level_t s_lv[3];           /* 3 output detection, sap luoi lon -> nho */
static int s_word_in, s_byte_in;      /* index input word_ids / byte_ids cua model intent */
static int8_t s_lut[256];             /* pixel 0..255 -> int8 da quantize */
static int8_t s_lut5[32], s_lut6[64]; /* kenh RGB565 5/6 bit -> tien xu ly -> int8 (mo rong bit nhu 8 bit day du) */
static pre_t s_pre = {0, 100, 100, 100};
static uint8_t s_tone[256];           /* 0..255 -> 0..255 sau gamma, tuong phan, do sang */
static bool s_lut_ready;

static const unsigned char *place_model(const unsigned char *data, unsigned len, const char *name)
{
#if MODEL_COPY_TO_PSRAM
    unsigned char *p = (unsigned char *)heap_caps_aligned_alloc(16, len, MALLOC_CAP_SPIRAM);
    if (p) { memcpy(p, data, len); return p; }
    ESP_LOGW(TAG, "%s: khong chep duoc sang PSRAM, dung tu flash", name);
#endif
    return data;
}

static tflite::MicroMutableOpResolver<RESOLVER_SIZE> &resolver(void)
{
    static tflite::MicroMutableOpResolver<RESOLVER_SIZE> ops;
    static bool ops_ready;
    if (!ops_ready) { REGISTER_OPS(ops); ops_ready = true; }
    return ops;
}

static tflite::MicroInterpreter *load(const unsigned char *data, unsigned len, int arena_kb, uint32_t caps,
                                      const char *name, uint8_t **arena_out = nullptr,
                                      const unsigned char **data_out = nullptr)
{
    auto &ops = resolver();
    const unsigned char *placed = place_model(data, len, name);
    if (data_out) *data_out = placed;
    const tflite::Model *model = tflite::GetModel(placed);
    if (model->version() != TFLITE_SCHEMA_VERSION) { ESP_LOGE(TAG, "%s: sai schema version", name); return nullptr; }
    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, arena_kb * 1024, caps);
    if (arena_out) *arena_out = arena;
    const char *where = caps & MALLOC_CAP_SPIRAM ? "PSRAM" : "SRAM";
    if (!arena && !(caps & MALLOC_CAP_SPIRAM)) {
        arena = (uint8_t *)heap_caps_aligned_alloc(16, arena_kb * 1024, MALLOC_CAP_SPIRAM);
        where = "PSRAM (SRAM khong du)";
    }
    if (!arena) { ESP_LOGE(TAG, "%s: khong cap phat duoc arena %d KB", name, arena_kb); return nullptr; }
    auto *it = new tflite::MicroInterpreter(model, ops, arena, arena_kb * 1024);
    if (it->AllocateTensors() != kTfLiteOk) { ESP_LOGE(TAG, "%s: AllocateTensors loi (xem log op thieu)", name); return nullptr; }
    ESP_LOGI(TAG, "%s OK | arena %s dung %u / %d KB", name, where, (unsigned)it->arena_used_bytes() / 1024, arena_kb);
    return it;
}

static int8_t quant(float v, const TfLiteTensor *t)
{
    return (int8_t)fminf(127, fmaxf(-128, roundf(v / t->params.scale + t->params.zero_point)));
}

static int fail(const char *msg)
{
    ESP_LOGE(TAG, "%s", msg);
    s_det = s_txt = nullptr;
    return -1;
}

/* Kiem tra input/output cua interpreter detection va dung bang tra pixel + 3 muc output. 0 = ok */
static int setup_det(tflite::MicroInterpreter *it, const char **why)
{
    TfLiteTensor *in = it->input(0);
    if (in->type != kTfLiteInt8 || in->bytes != IMG_BYTES || it->outputs_size() != 3) {
        *why = "can input int8 1x240x320x3 va 3 output"; return -1;
    }
    det_level_t lv[3];
    for (int k = 0; k < 3; k++) {
        TfLiteTensor *o = it->output(k);
        if (o->type != kTfLiteInt8 || o->dims->size != 4 || o->dims->data[3] != 5 + NUM_CLASSES) {
            *why = "output can int8 NHWC ...x12"; return -1;
        }
        lv[k] = (det_level_t){o->data.int8, o->dims->data[1], o->dims->data[2], o->params.scale, o->params.zero_point};
    }
    for (int a = 0; a < 3; a++)          /* sap luoi lon -> nho (thu tu output trong file khong co dinh) */
        for (int b = a + 1; b < 3; b++)
            if (lv[b].H > lv[a].H) { det_level_t t = lv[a]; lv[a] = lv[b]; lv[b] = t; }
    if (lv[0].H != 60 || lv[1].H != 30 || lv[2].H != 15) { *why = "luoi output phai 60x80, 30x40, 15x20"; return -1; }
    memcpy(s_lv, lv, sizeof lv);
    for (int v = 0; v < 256; v++) s_lut[v] = quant(v / 255.f, in);
    s_lut_ready = true;
    infer_pre_set(&s_pre);               /* bang tone + s_lut5/s_lut6 theo tham so tien xu ly hien tai */
    return 0;
}

/* ---- Tien xu ly anh camera ---- */
static inline uint8_t clamp8(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

void infer_pre_set(const pre_t *p)
{
    pre_t q = {clampi(p->bright, -100, 100), clampi(p->contrast, 50, 200), clampi(p->gamma, 50, 200),
               clampi(p->sat, 0, 200)};
    const float ig = 100.f / q.gamma, c = q.contrast / 100.f;
    for (int v = 0; v < 256; v++) {
        float x = powf(v / 255.f, ig) * 255.f;
        s_tone[v] = clamp8((int)lroundf((x - 128.f) * c + 128.f + q.bright));
    }
    s_pre = q;
    if (!s_lut_ready) return;
    for (int v = 0; v < 32; v++) s_lut5[v] = s_lut[s_tone[(v << 3) | (v >> 2)]];
    for (int v = 0; v < 64; v++) s_lut6[v] = s_lut[s_tone[(v << 2) | (v >> 4)]];
}

pre_t infer_pre_get(void) { return s_pre; }

/* 1 pixel RGB565 (quy uoc esp32-camera: byte cao truoc) -> r, g, b 0..255 sau tien xu ly */
static inline void pre_px(uint8_t hb, uint8_t lb, int *r, int *g, int *b)
{
    int r5 = hb >> 3, g6 = ((hb & 7) << 3) | (lb >> 5), b5 = lb & 0x1f;
    *r = s_tone[(r5 << 3) | (r5 >> 2)];
    *g = s_tone[(g6 << 2) | (g6 >> 4)];
    *b = s_tone[(b5 << 3) | (b5 >> 2)];
    if (s_pre.sat != 100) {
        int y = (77 * *r + 150 * *g + 29 * *b) >> 8;
        *r = clamp8(y + (*r - y) * s_pre.sat / 100);
        *g = clamp8(y + (*g - y) * s_pre.sat / 100);
        *b = clamp8(y + (*b - y) * s_pre.sat / 100);
    }
}

void infer_pre_rgb565(const uint8_t *in, uint8_t *out)
{
    for (int i = 0; i < IMG_W * IMG_H; i++) {
        int r, g, b;
        pre_px(in[2 * i], in[2 * i + 1], &r, &g, &b);
        out[2 * i] = (uint8_t)((r & 0xf8) | (g >> 5));
        out[2 * i + 1] = (uint8_t)(((g << 3) & 0xe0) | (b >> 3));
    }
}

void infer_det_info(char *js, size_t sz)
{
    int p = snprintf(js, sz, "{\"src\":\"nhung\",\"bytes\":%u,\"crc\":\"%08x\",\"base_k\":%.3f,\"thr\":{",
                     s_det_len, s_det_crc, s_base_k);
    for (int c = 0; c < NUM_CLASSES; c++)
        p += snprintf(js + p, sz - p, "%s\"%s\":%.3f", c ? "," : "", CLASS_NAMES[c], s_thr[c]);
    snprintf(js + p, sz - p, "}}");
}

int infer_init(void)
{
    s_det = load(DET_MODEL_DATA, DET_MODEL_LEN, DET_ARENA_KB, MALLOC_CAP_SPIRAM, "detection");
    /* PSRAM: SRAM trong phai de cho WiFi, stack httpd/stream, worker esp-nn (de SRAM thi stream :81 khong khoi dong duoc) */
    s_txt = load(TXT_MODEL_DATA, TXT_MODEL_LEN, TXT_ARENA_KB, MALLOC_CAP_SPIRAM, "intent");
    if (!s_det || !s_txt) return fail("nap model loi");
    s_det_len = DET_MODEL_LEN;
    s_det_crc = esp_rom_crc32_le(0, DET_MODEL_DATA, DET_MODEL_LEN);
    ESP_LOGI(TAG, "detection: model nhung %u byte, crc %08x", s_det_len, s_det_crc);
    const char *why = "";
    if (setup_det(s_det, &why) != 0) return fail(why);

    s_word_in = s_byte_in = -1;
    for (int k = 0; k < (int)s_txt->inputs_size(); k++) {
        TfLiteTensor *t = s_txt->input(k);
        int len = t->dims->data[t->dims->size - 1];
        if (t->type != kTfLiteInt32) return fail("intent: input can int32");
        if (len == WORD_LEN) s_word_in = k;
        else if (len == BYTE_LEN) s_byte_in = k;
    }
    TfLiteTensor *to = s_txt->output(0);
    if (s_word_in < 0 || s_byte_in < 0 || to->dims->data[to->dims->size - 1] != 6 + NUM_TARGETS)
        return fail("intent: can input word[32] + byte[128], output 15 (IntentSLMQA-v2)");
    ESP_LOGI(TAG, "vocab %d tu, %d cum ten vat", vocab_len, obj_phrase_len);
    return 0;
}

void infer_input_rgb888(const uint8_t *rgb)
{
    if (!s_det) return;
    int8_t *dst = s_det->input(0)->data.int8;
    for (int i = 0; i < IMG_BYTES; i++) dst[i] = s_lut[rgb[i]];
}

void infer_input_rgb565(const uint8_t *fb)
{
    if (!s_det) return;
    /* Quy uoc cua esp32-camera (fmt2rgb888/frame2jpg): byte cao truoc, R = hb[7:3], G = hb[2:0]lb[7:5], B = lb[4:0] */
    int8_t *dst = s_det->input(0)->data.int8;
    if (s_pre.sat == 100) {              /* gamma/tuong phan/do sang da gop vao s_lut5/s_lut6: nhanh nhu khong xu ly */
        for (int i = 0; i < IMG_W * IMG_H; i++) {
            uint8_t hb = fb[2 * i], lb = fb[2 * i + 1];
            dst[3 * i + 0] = s_lut5[hb >> 3];
            dst[3 * i + 1] = s_lut6[((hb & 7) << 3) | (lb >> 5)];
            dst[3 * i + 2] = s_lut5[lb & 0x1f];
        }
        return;
    }
    for (int i = 0; i < IMG_W * IMG_H; i++) {
        int r, g, b;
        pre_px(fb[2 * i], fb[2 * i + 1], &r, &g, &b);
        dst[3 * i + 0] = s_lut[r];
        dst[3 * i + 1] = s_lut[g];
        dst[3 * i + 2] = s_lut[b];
    }
}

int infer_detect(det_t *out, int max, det_timing_t *t)
{
    if (!s_det) return -1;
    int64_t t0 = esp_timer_get_time();
    if (s_det->Invoke() != kTfLiteOk) return -1;
    int64_t t1 = esp_timer_get_time();
    int n = decode_levels(s_lv, 3, s_base_k, s_thr, NMS_IOU, out, max < MAX_DET ? max : MAX_DET);
    if (t) { t->us_invoke = (int)(t1 - t0); t->us_post = (int)(esp_timer_get_time() - t1); }
    return n;
}

int infer_intent(const char *norm_q, int *target)
{
    if (!s_txt) return -1;
    encode_intent(norm_q, vocab, vocab_len, obj_phrases, obj_phrase_cls, obj_phrase_len,
                  s_txt->input(s_word_in)->data.i32, s_txt->input(s_byte_in)->data.i32);
    if (s_txt->Invoke() != kTfLiteOk) return -1;
    TfLiteTensor *o = s_txt->output(0);
    float v[6 + NUM_TARGETS];
    for (int k = 0; k < 6 + NUM_TARGETS; k++) v[k] = (o->data.int8[k] - o->params.zero_point) * o->params.scale;
    return decode_intent(v, target);
}

int infer_intent_rules(const char *norm_q, char *rewritten, size_t sz, int *target, int *rule)
{
    intent_rewrite(norm_q, rewritten, sz);
    int it = infer_intent(rewritten, target);
    *rule = it >= 0 ? intent_oos_rule(rewritten, obj_phrases, obj_phrase_len) : 0;
    if (*rule) { it = NUM_INTENTS - 1; *target = TARGET_UNSPEC; }      /* OUT_OF_SCOPE */
    return it;
}

float *infer_class_thresh(void) { return s_thr; }
