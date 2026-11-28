#pragma once
/* Cau hinh model. File trong main/models/ sinh bang pipeline/tools/export_firmware.py (repo EdgeAI):
 *   detection r10 = model chung ket (runs/loop/r10/det_int8.tflite, 198.196 tham so, nguong runs/loop/r10/class_thresh.json):
 *     input int8 1x240x320x3 (RGB/255), 3 output NHWC
 *     60x80x12, 30x40x12, 15x20x12 = tx, ty, tw, th, obj, 7 class (stride 4, 8, 16)
 *   intent V4 last (Merlin-0109/edge_ai, last_v2_compatible.pt -> INT8, dinh dang IntentSLMQA-v2): input word_ids int32 [1,32] +
 *     byte_ids int32 [1,128] (thu tu trong file: byte truoc, nhan dien theo kich thuoc), output int8 [1,15] */
#include "sdkconfig.h"
#include "det_model.h"
#include "textcnn_model.h"
#include "vocab.h"

#define DET_MODEL_DATA   det_model
#define DET_MODEL_LEN    det_model_len
#define TXT_MODEL_DATA   textcnn_model
#define TXT_MODEL_LEN    textcnn_model_len

#define DET_ARENA_KB     2560   /* PSRAM; tensor dinh ~1200 KB (tflite_cost.py) + phan phu TFLM */
#define TXT_ARENA_KB     64     /* PSRAM (dung ~43 KB); SRAM trong khong du cho WiFi + stream + esp-nn dual core */
/* Nguong score RIENG tung lop: DET_CLASS_THRESH trong models/vocab.h (sinh tu class_thresh.json) */
#define NMS_IOU          0.5f
#define MAX_DET          20

/* Chep model tu flash sang PSRAM luc khoi dong: CONFIG_MODEL_COPY_TO_PSRAM (menuconfig) */
#define MODEL_COPY_TO_PSRAM CONFIG_MODEL_COPY_TO_PSRAM

/* Op cua 2 model (doc tu file .tflite). Doi model -> AllocateTensors loi se bao op thieu */
#define RESOLVER_SIZE    15
#define REGISTER_OPS(r) do { \
    (r).AddConv2D(); (r).AddDepthwiseConv2D(); (r).AddAdd(); (r).AddResizeNearestNeighbor();   /* det */    \
    (r).AddGather(); (r).AddExpandDims(); (r).AddReshape(); (r).AddReduceMax(); (r).AddConcatenation();       \
    (r).AddFullyConnected(); (r).AddMean(); (r).AddSub(); (r).AddMul(); (r).AddRsqrt();         /* intent */ \
} while (0)
