/*
 * Camera OV7670 + MJPEG stream (lay tu ov7670_webcam). Chan:
 *   SDA=16, SCL=17, XCLK=12, PCLK=13, HREF=15, VSYNC=14, D0..D7=GPIO4..11, RST->3.3V, PWDN->GND
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_http_server.h"
#include "esp_camera.h"
#include "img_converters.h"
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "lwip/sockets.h"
#include "esp_wifi.h"
#include "cam.h"
#include "infer.h"

static const char *TAG = "cam";
static bool s_cam_ok;
volatile bool g_infer_busy;

#define CAM_PIN_PWDN   -1   /* PWDN noi GND */
#define CAM_PIN_RESET  -1   /* RST noi 3.3V */
#define CAM_PIN_XCLK   12
#define CAM_PIN_SIOD   16   /* SDA */
#define CAM_PIN_SIOC   17   /* SCL */
#define CAM_PIN_D0      4
#define CAM_PIN_D1      5
#define CAM_PIN_D2      6
#define CAM_PIN_D3      7
#define CAM_PIN_D4      8
#define CAM_PIN_D5      9
#define CAM_PIN_D6     10
#define CAM_PIN_D7     11
#define CAM_PIN_VSYNC  14
#define CAM_PIN_HREF   15
#define CAM_PIN_PCLK   13


/* Thanh ghi chat luong anh OV7670 (gamma, AEC/AGC, AWB, ma tran mau) lay tu driver Linux
 * drivers/media/i2c/ov7670.c. Driver esp32-camera chi ghi bo toi gian -> anh chay sang, am tim.
 * Bo qua clock/cua so/scaling de khong doi FPS va khung hinh. */
static const uint8_t OV7670_QUALITY_REGS[][2] = {
    /* Gamma */
    {0x7a,0x20},{0x7b,0x10},{0x7c,0x1e},{0x7d,0x35},{0x7e,0x5a},{0x7f,0x69},{0x80,0x76},{0x81,0x80},
    {0x82,0x88},{0x83,0x8f},{0x84,0x96},{0x85,0xa3},{0x86,0xaf},{0x87,0xc4},{0x88,0xd7},{0x89,0xe8},
    /* AGC/AEC: tat truoc khi chinh. AEC kieu trung binh (0xaa=0x14, Linux dung histogram 0x94 bo qua AEW/AEB), muc sang AEW/AEB/VPT */
    {0x13,0xe0},{0x00,0x00},{0x10,0x00},{0x0d,0x40},{0x14,0x18},{0xa5,0x05},{0xab,0x07},
    {0x24,0xa0},{0x25,0x90},{0x26,0xe5},{0x9f,0x78},{0xa0,0x68},{0xa1,0x03},{0xa6,0xd8},
    {0xa7,0xd8},{0xa8,0xf0},{0xa9,0x90},{0xaa,0x14},{0x13,0xe5},
    /* Reserved "magic" */
    {0x0e,0x61},{0x0f,0x4b},{0x16,0x02},{0x1e,0x07},{0x21,0x02},{0x22,0x91},{0x29,0x07},{0x33,0x0b},
    {0x35,0x0b},{0x37,0x1d},{0x38,0x71},{0x39,0x2a},{0x3c,0x78},{0x4d,0x40},{0x4e,0x20},{0x69,0x00},
    {0x74,0x10},{0x8d,0x4f},{0x8e,0x00},{0x8f,0x00},{0x90,0x00},{0x91,0x00},{0x96,0x00},{0x9a,0x00},
    {0xb0,0x84},{0xb1,0x0c},{0xb2,0x0e},{0xb3,0x82},{0xb8,0x0a},
    /* Can bang trang (AWB) */
    {0x43,0x0a},{0x44,0xf0},{0x45,0x34},{0x46,0x58},{0x47,0x28},{0x48,0x3a},{0x59,0x88},{0x5a,0x88},
    {0x5b,0x44},{0x5c,0x67},{0x5d,0x49},{0x5e,0x0e},{0x6c,0x0a},{0x6d,0x55},{0x6e,0x11},{0x6f,0x9f},
    {0x6a,0x40},{0x01,0x40},{0x02,0x60},{0x13,0xe7},
    /* Ma tran, edge, denoise, banding */
    {0x58,0x9e},{0x41,0x08},{0x3f,0x00},{0x75,0x05},{0x76,0xe1},{0x4c,0x00},{0x77,0x01},{0x4b,0x09},
    {0xc9,0x60},{0x41,0x38},{0x56,0x40},{0x34,0x11},{0x3b,0x12},{0xa4,0x88},{0x96,0x00},{0x97,0x30},
    {0x98,0x20},{0x99,0x30},{0x9a,0x84},{0x9b,0x29},{0x9c,0x03},{0x9d,0x4c},{0x9e,0x3f},{0x78,0x04},
    {0x79,0x01},{0xc8,0xf0},{0x79,0x0f},{0xc8,0x00},{0x79,0x10},{0xc8,0x7e},{0x79,0x0a},{0xc8,0x80},
    {0x79,0x0b},{0xc8,0x01},{0x79,0x0c},{0xc8,0x0f},{0x79,0x0d},{0xc8,0x20},{0x79,0x09},{0xc8,0x80},
    {0x79,0x02},{0xc8,0xc0},{0x79,0x03},{0xc8,0x40},{0x79,0x05},{0xc8,0x30},{0x79,0x26},
    {0x14,0x38},{0x4f,0xb3},{0x50,0xb3},{0x51,0x00},{0x52,0x3d},{0x53,0xa7},{0x54,0xe4},{0x3d,0xc0},
};

/* ---- Tham so camera chinh luc chay qua web (GET /cam?ae=&sat=&clk=&q=) ----
 * ae : muc sang muc tieu cua AEC (AEW = ae+8, AEB = ae-8). Bang thanh ghi goc dung 0xa0/0x90 -> anh chay
 *      sang (do sang TB ~203 so voi ~93 cua anh train) -> mac dinh ha xuong 0x60.
 * sat: % he so ma tran mau (0x4f..0x54) so voi bo cua driver Linux (100 = giu nguyen).
 * clk: CLKRC (FPS cam bien = max / (clk + 1)); q: chat luong JPEG stream (5..63, nho = dep, cham hon). */
extern int SCCB_Write(uint8_t, uint8_t, uint8_t);
static uint8_t s_addr;
static int s_ae = 0x60, s_sat = 100, s_clkrc = CONFIG_CAM_CLKRC, s_jq = CONFIG_CAM_JPEG_QUALITY;
static volatile float s_fps;
static volatile int s_cap_ms, s_enc_ms, s_send_ms, s_kb;
static uint8_t *s_snap;                  /* frame RGB565 cua lan "Chup anh" gan nhat (PSRAM) */
static bool s_snap_ok;

/* JPEG anh chup / anh sau tien xu ly gui ve web (chi de xem; model nhan RGB565 goc khong nen).
 * 80: ~10-25 KB, tai nhanh hon ~2 lan so voi 92 tren WiFi yeu */
#define SNAP_JPEG_Q 80

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static void cam_apply(void)
{
    if (!s_addr) return;
    int aew = clampi(s_ae + 8, 0, 255), aeb = clampi(s_ae - 8, 0, 255);
    SCCB_Write(s_addr, 0x24, aew);                                          /* AEW */
    SCCB_Write(s_addr, 0x25, aeb);                                          /* AEB */
    SCCB_Write(s_addr, 0x26, (clampi((aew >> 4) + 1, 0, 15) << 4) | clampi((aeb >> 4) - 1, 0, 15));   /* VPT */
    static const uint8_t MTX[6] = {0xb3, 0xb3, 0x00, 0x3d, 0xa7, 0xe4};    /* MTX1..6, dau o 0x58 giu nguyen */
    for (int k = 0; k < 6; k++) SCCB_Write(s_addr, 0x4f + k, clampi(MTX[k] * s_sat / 100, 0, 255));
    SCCB_Write(s_addr, 0x11, s_clkrc);                                      /* CLKRC */
}

static esp_err_t camera_init(void)
{
    camera_config_t cfg = {0};
    cfg.ledc_channel = LEDC_CHANNEL_0;
    cfg.ledc_timer   = LEDC_TIMER_0;
    cfg.pin_d0 = CAM_PIN_D0;  cfg.pin_d1 = CAM_PIN_D1;
    cfg.pin_d2 = CAM_PIN_D2;  cfg.pin_d3 = CAM_PIN_D3;
    cfg.pin_d4 = CAM_PIN_D4;  cfg.pin_d5 = CAM_PIN_D5;
    cfg.pin_d6 = CAM_PIN_D6;  cfg.pin_d7 = CAM_PIN_D7;
    cfg.pin_xclk  = CAM_PIN_XCLK;
    cfg.pin_pclk  = CAM_PIN_PCLK;
    cfg.pin_vsync = CAM_PIN_VSYNC;
    cfg.pin_href  = CAM_PIN_HREF;
    cfg.pin_sccb_sda = CAM_PIN_SIOD;
    cfg.pin_sccb_scl = CAM_PIN_SIOC;
    cfg.sccb_i2c_port = 0;
    cfg.pin_pwdn  = CAM_PIN_PWDN;
    cfg.pin_reset = CAM_PIN_RESET;
    cfg.xclk_freq_hz = CONFIG_CAM_XCLK_MHZ * 1000000;
    cfg.pixel_format = PIXFORMAT_RGB565;
    cfg.frame_size   = FRAMESIZE_QVGA;      /* 320x240 = input model detection */
    cfg.jpeg_quality = CONFIG_CAM_JPEG_QUALITY;
    cfg.fb_count     = 2;                   /* firmware nay bat buoc PSRAM (arena detection) */
    cfg.fb_location  = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode    = CAMERA_GRAB_LATEST;

    esp_err_t err = esp_camera_init(&cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_camera_init loi 0x%x (%s)", err, esp_err_to_name(err));
        return err;
    }

    sensor_t *s = esp_camera_sensor_get();
    if (s) {
        ESP_LOGI(TAG, "Sensor PID=0x%02x VER=0x%02x", s->id.PID, s->id.VER);
        /* Driver ov7670 doc CLKRC qua SCCB bi loi (tra ve 0xa1) roi ghi lai -> clock chia 34, ~1 FPS.
         * shortcut: ghi de CLKRC sau init, bo khi driver esp32-camera sua loi doc SCCB. */
        SCCB_Write(s->slv_addr, 0x11, CONFIG_CAM_CLKRC);
        for (size_t i = 0; i < sizeof(OV7670_QUALITY_REGS) / sizeof(OV7670_QUALITY_REGS[0]); i++) {
            if (SCCB_Write(s->slv_addr, OV7670_QUALITY_REGS[i][0], OV7670_QUALITY_REGS[i][1]) != 0) {
                ESP_LOGW(TAG, "Ghi thanh ghi OV7670 0x%02x loi", OV7670_QUALITY_REGS[i][0]);
            }
        }
        /* Cua so anh QVGA theo driver Linux (driver esp32-camera de ~8 cot rac o mep trai) */
        int hs = 172, he = 28, vs = 12, ve = 492;
        SCCB_Write(s->slv_addr, 0x17, hs >> 3);                                  /* HSTART */
        SCCB_Write(s->slv_addr, 0x18, he >> 3);                                  /* HSTOP */
        SCCB_Write(s->slv_addr, 0x32, 0x80 | ((he & 7) << 3) | (hs & 7));        /* HREF */
        SCCB_Write(s->slv_addr, 0x19, vs >> 2);                                  /* VSTRT */
        SCCB_Write(s->slv_addr, 0x1a, ve >> 2);                                  /* VSTOP */
        SCCB_Write(s->slv_addr, 0x03, ((ve & 3) << 2) | (vs & 3));               /* VREF */
        s_addr = s->slv_addr;
        cam_apply();                     /* de AE/mau/CLKRC theo tham so mac dinh ben duoi */
    }
    return ESP_OK;
}

#define STREAM_BOUNDARY "frameboundary1234567890"
static const char *STREAM_CT   = "multipart/x-mixed-replace;boundary=" STREAM_BOUNDARY;
static const char *STREAM_SEP  = "\r\n--" STREAM_BOUNDARY "\r\n";
#define STREAM_PART_FMT "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n"

static esp_err_t stream_handler(httpd_req_t *req)
{
    esp_err_t res = httpd_resp_set_type(req, STREAM_CT);
    if (res != ESP_OK) return res;
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    /* Moi khung gom nhieu lan gui nho -> Nagle + delayed ACK lam moi khung cho ~100 ms tren SoftAP. Tat Nagle. */
    int fd = httpd_req_to_sockfd(req), one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);

    /* Thong ke FPS: cong don thoi gian tung buoc, in log moi giay */
    int frames = 0;
    int64_t t_cap = 0, t_enc = 0, t_send = 0, bytes = 0;
    int64_t t_win = esp_timer_get_time();

    while (true) {
        if (g_infer_busy) {                                    /* nhuong CPU + PSRAM cho Invoke() */
            while (g_infer_busy) vTaskDelay(pdMS_TO_TICKS(5));
            t_win = esp_timer_get_time(); frames = 0; t_cap = t_enc = t_send = bytes = 0;   /* khong tinh luc dung */
        }
        int64_t t0 = esp_timer_get_time();
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) {
            ESP_LOGE(TAG, "Camera capture failed");
            res = ESP_FAIL;
            break;
        }
        int64_t t1 = esp_timer_get_time();
        uint8_t *jpg = NULL;
        size_t len = 0;
        bool ok = frame2jpg(fb, 100 - s_jq * 100 / 63, &jpg, &len);
        esp_camera_fb_return(fb);
        if (!ok) {
            ESP_LOGE(TAG, "JPEG compression failed");
            res = ESP_FAIL;
            break;
        }
        int64_t t2 = esp_timer_get_time();

        char hdr[128];                                           /* ranh gioi + header gop 1 lan gui */
        size_t hlen = snprintf(hdr, sizeof(hdr), "%s" STREAM_PART_FMT, STREAM_SEP, (unsigned)len);

        res = httpd_resp_send_chunk(req, hdr, hlen);
        if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)jpg, len);
        free(jpg);
        if (res != ESP_OK) break;
        int64_t t3 = esp_timer_get_time();

        frames++;
        t_cap += t1 - t0; t_enc += t2 - t1; t_send += t3 - t2; bytes += len;
        if (t3 - t_win >= 1000000) {
            ESP_LOGI(TAG, "FPS %.1f | cap %lldms enc %lldms send %lldms | %lldKB/frame",
                     frames * 1e6 / (t3 - t_win), t_cap / frames / 1000, t_enc / frames / 1000,
                     t_send / frames / 1000, bytes / frames / 1024);
            s_fps = frames * 1e6f / (t3 - t_win);
            s_cap_ms = t_cap / frames / 1000; s_enc_ms = t_enc / frames / 1000;
            s_send_ms = t_send / frames / 1000; s_kb = bytes / frames / 1024;
            frames = 0; t_cap = t_enc = t_send = bytes = 0; t_win = t3;
        }
    }
    return res;
}

bool camera_ready(void) { return s_cam_ok; }

esp_err_t camera_to_model_input(void)
{
    if (!s_cam_ok) return ESP_ERR_INVALID_STATE;
    camera_fb_t *fb = esp_camera_fb_get();          /* CAMERA_GRAB_LATEST -> frame moi nhat */
    if (!fb) return ESP_FAIL;
    esp_err_t r = ESP_OK;
    if (fb->format != PIXFORMAT_RGB565 || fb->width != IMG_W || fb->height != IMG_H) {
        ESP_LOGE(TAG, "frame %dx%d format %d, can 320x240 RGB565", fb->width, fb->height, fb->format);
        r = ESP_ERR_INVALID_SIZE;
    } else {
        infer_input_rgb565(fb->buf);
        if (!s_snap) s_snap = heap_caps_malloc(IMG_W * IMG_H * 2, MALLOC_CAP_SPIRAM);
        if (s_snap) { memcpy(s_snap, fb->buf, IMG_W * IMG_H * 2); s_snap_ok = true; }   /* cho GET /last.jpg */
    }
    esp_camera_fb_return(fb);
    return r;
}

/* GET /last.jpg: JPEG cua dung khung hinh lan suy luan / lan chup gan nhat (web ve box len anh nay) */
static esp_err_t last_handler(httpd_req_t *req)
{
    if (!s_snap_ok) return httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "chua co anh");
    camera_fb_t fb = {.buf = s_snap, .len = IMG_W * IMG_H * 2, .width = IMG_W, .height = IMG_H,
                      .format = PIXFORMAT_RGB565};
    uint8_t *jpg = NULL;
    size_t len = 0;
    if (!frame2jpg(&fb, 92, &jpg, &len)) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "JPEG loi");
    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    esp_err_t r = httpd_resp_send(req, (const char *)jpg, len);
    free(jpg);
    return r;
}

/* GET /pre.jpg: anh chup gan nhat SAU tien xu ly (/pre) = anh detection thuc su nhan (web ve box len anh nay) */
static esp_err_t pre_jpg_handler(httpd_req_t *req)
{
    static uint8_t *buf;
    if (!s_snap_ok) return httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "chua co anh");
    if (!buf) buf = heap_caps_malloc(IMG_W * IMG_H * 2, MALLOC_CAP_SPIRAM);
    if (!buf) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "het PSRAM");
    infer_pre_rgb565(s_snap, buf);
    camera_fb_t fb = {.buf = buf, .len = IMG_W * IMG_H * 2, .width = IMG_W, .height = IMG_H,
                      .format = PIXFORMAT_RGB565};
    uint8_t *jpg = NULL;
    size_t len = 0;
    if (!frame2jpg(&fb, SNAP_JPEG_Q, &jpg, &len)) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "JPEG loi");
    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    esp_err_t r = httpd_resp_send(req, (const char *)jpg, len);
    free(jpg);
    return r;
}

esp_err_t camera_snap_to_model_input(void)
{
    if (!s_snap_ok) return ESP_ERR_INVALID_STATE;
    infer_input_rgb565(s_snap);
    return ESP_OK;
}

/* GET /snap: chup frame moi nhat, giu ban RGB565 tren board (de /run?src=snap dung dung anh nay), tra JPEG */
static esp_err_t snap_handler(httpd_req_t *req)
{
    if (!s_snap) s_snap = heap_caps_malloc(IMG_W * IMG_H * 2, MALLOC_CAP_SPIRAM);
    camera_fb_t *fb = esp_camera_fb_get();
    if (!s_snap || !fb) {
        if (fb) esp_camera_fb_return(fb);
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "chup anh loi");
    }
    if (fb->format != PIXFORMAT_RGB565 || fb->width != IMG_W || fb->height != IMG_H) {
        esp_camera_fb_return(fb);
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "frame khong phai 320x240 RGB565");
    }
    memcpy(s_snap, fb->buf, IMG_W * IMG_H * 2);
    s_snap_ok = true;
    uint8_t *jpg = NULL;
    size_t len = 0;
    bool ok = frame2jpg(fb, SNAP_JPEG_Q, &jpg, &len);
    esp_camera_fb_return(fb);
    if (!ok) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "JPEG loi");
    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    esp_err_t r = httpd_resp_send(req, (const char *)jpg, len);
    free(jpg);
    return r;
}

/* GET /cam[?ae=96&sat=100&clk=1&q=12]: doi tham so (neu co) va tra JSON tham so + FPS stream */
static esp_err_t cam_handler(httpd_req_t *req)
{
    char qs[96], v[12];
    if (httpd_req_get_url_query_str(req, qs, sizeof qs) == ESP_OK &&
        httpd_query_key_value(qs, "stop", v, sizeof v) == ESP_OK && s_cam_ok) {   /* chan doan nhieu: tat camera */
        s_cam_ok = false;
        vTaskDelay(pdMS_TO_TICKS(300));
        esp_camera_deinit();
        return httpd_resp_sendstr(req, "da tat camera (khoi dong lai de bat)");
    }
    if (httpd_req_get_url_query_str(req, qs, sizeof qs) == ESP_OK) {
        if (httpd_query_key_value(qs, "ae", v, sizeof v) == ESP_OK) s_ae = clampi(atoi(v), 16, 240);
        if (httpd_query_key_value(qs, "sat", v, sizeof v) == ESP_OK) s_sat = clampi(atoi(v), 0, 250);
        if (httpd_query_key_value(qs, "clk", v, sizeof v) == ESP_OK) s_clkrc = clampi(atoi(v), 0, 31);
        if (httpd_query_key_value(qs, "q", v, sizeof v) == ESP_OK) s_jq = clampi(atoi(v), 5, 63);
        cam_apply();
    }
    char js[200];
    wifi_ap_record_t ap = {0};
    int rssi = esp_wifi_sta_get_ap_info(&ap) == ESP_OK ? ap.rssi : 0;     /* 0 = che do AP (khong co) */
    snprintf(js, sizeof js, "{\"ae\":%d,\"sat\":%d,\"clk\":%d,\"q\":%d,\"fps\":%.1f,\"cap\":%d,\"enc\":%d,"
             "\"send\":%d,\"kb\":%d,\"rssi\":%d}", s_ae, s_sat, s_clkrc, s_jq, s_fps, s_cap_ms, s_enc_ms, s_send_ms,
             s_kb, rssi);
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, js);
}

void camera_register_handlers(httpd_handle_t h)
{
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/snap", .method = HTTP_GET, .handler = snap_handler});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/cam", .method = HTTP_GET, .handler = cam_handler});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/last.jpg", .method = HTTP_GET, .handler = last_handler});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/pre.jpg", .method = HTTP_GET, .handler = pre_jpg_handler});
}

esp_err_t camera_web_start(void)
{
    esp_err_t err = camera_init();
    if (err != ESP_OK) return err;
    s_cam_ok = true;

    /* Server rieng cong 81: stream chay vo han, khong chan trang chinh / /run o cong 80.
     * Ghim core 0 (cung WiFi): JPEG encode khong chiem core 1 dang danh cho suy luan. */
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.core_id = 0;
    cfg.server_port = 81;
    cfg.ctrl_port = 32769;
    cfg.stack_size = 8192;
    cfg.max_open_sockets = 3;
    cfg.lru_purge_enable = true;
    httpd_handle_t h;
    err = httpd_start(&h, &cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "server stream :81 loi %s | SRAM trong con %u B (khoi lon nhat %u B)", esp_err_to_name(err),
                 (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
        return err;
    }
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/stream", .method = HTTP_GET, .handler = stream_handler});
    ESP_LOGI(TAG, "Camera stream: http://<ip>:81/stream");
    return ESP_OK;
}
