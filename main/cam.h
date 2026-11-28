#pragma once
#include <stdbool.h>
#include "esp_err.h"
#include "esp_http_server.h"

/* Khoi tao OV7670 (QVGA 320x240 RGB565 = dung kich thuoc input detection) va mo server
 * MJPEG http://<ip>:81/stream (server ghim core 0). Loi -> tra ve ma loi, phan con lai cua firmware van chay. */
esp_err_t camera_web_start(void);

bool camera_ready(void);

/* Lay frame moi nhat -> nap thang vao tensor input detection (RGB565 -> int8, khong qua RGB888/JPEG). */
esp_err_t camera_to_model_input(void);

/* Frame cua lan GET /snap gan nhat -> tensor input (anh tren web dung la anh duoc nhan dien) */
esp_err_t camera_snap_to_model_input(void);

/* Dang ky GET /snap (chup, tra JPEG) va GET /cam (chinh AE/mau/CLKRC/JPEG, doc FPS) tren server cong 80 */
void camera_register_handlers(httpd_handle_t h);

/* true trong luc suy luan: stream MJPEG tam dung de khong tranh CPU core 0 / bang thong PSRAM voi Invoke() */
extern volatile bool g_infer_busy;
