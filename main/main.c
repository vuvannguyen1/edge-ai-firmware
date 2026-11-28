/*
 * Web server inference tren ESP32-S3:
 *   GET  /     trang web (tai anh, nhap cau hoi, Run)
 *   POST /run  body = 320x240 RGB888 (230400 byte, trinh duyet da resize) + cau hoi (ASCII, da bo dau)
 *              hoac  = chi cau hoi: /run?src=snap -> anh cua lan GET /snap gan nhat; /run -> frame moi nhat
 *              -> JSON {src, ms_total, ms_pre, ms_det, ms_post, ms_intent, dets:[{c,s,b:[x1,y1,x2,y2]}],
 *                       intent, target, loc, answer}
 *   GET  /snap chup frame camera, giu tren board, tra JPEG (web hien o "Anh goc")
 *   GET  /pre  doc / doi tien xu ly anh camera (?bright=&contrast=&gamma=&sat=, luu NVS); /pre.jpg anh sau xu ly
 *   GET  /model  thong tin model detection nhung trong firmware (chi doc: so byte, crc, nguong)
 *   GET  /thr  doc / doi nguong score rieng tung lop (?bottle=0.3&cup=0.25...)
 *   GET  /cam  chinh AE / bao hoa / CLKRC / chat luong JPEG luc chay, doc FPS stream
 *   GET  :81/stream  MJPEG camera OV7670 (neu co)
 * Suy luan chay trong task rieng ghim core CONFIG_INFER_CORE (mac dinh 1), uu tien CONFIG_INFER_PRIO
 * (mac dinh 5, thap hon cam_task cua esp32-camera cung o core 1). httpd va WiFi o core 0.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "nvs_flash.h"
#include "nvs.h"
#include "infer.h"
#include "cam.h"

#define MAX_Q 512
#define MAX_DETS 64

static const char *TAG = "main";
static EventGroupHandle_t s_ev;
#define BIT_GOT_IP BIT0
#define BIT_FAIL   BIT1
static int s_retry;
static bool s_ap_mode, s_connected_once;
static int s_n_disc, s_last_reason;      /* so lan rot WiFi + ly do cuoi (wifi_err_reason_t), xem /wifi */

static void on_wifi(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_ap_mode) return;
        s_n_disc++;
        s_last_reason = ((wifi_event_sta_disconnected_t *)data)->reason;
        if (s_connected_once || s_retry < CONFIG_WIFI_MAX_RETRY) {
            s_retry++;
            ESP_LOGW(TAG, "Mat ket noi WiFi (ly do %d), thu lai (%d)", s_last_reason, s_retry);
            esp_wifi_connect();
        } else {
            xEventGroupSetBits(s_ev, BIT_FAIL);
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data;
        s_retry = 0;
        s_connected_once = true;
        esp_wifi_set_ps(WIFI_PS_NONE);           /* moi lan (ket noi lai) deu tat tiet kiem dien */
        ESP_LOGI(TAG, "==> Mo trinh duyet: http://" IPSTR "/", IP2STR(&e->ip_info.ip));
        wifi_ap_record_t ap;
        if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK)   /* > -60 tot, -70 tam duoc, < -75 yeu (mat goi, cham) */
            ESP_LOGI(TAG, "WiFi RSSI %d dBm, kenh %d", ap.rssi, ap.primary);
        xEventGroupSetBits(s_ev, BIT_GOT_IP);
    }
}

static void start_softap(void)
{
    s_ap_mode = true;
    esp_wifi_stop();
    wifi_config_t ap = {0};
    strlcpy((char *)ap.ap.ssid, CONFIG_AP_SSID, sizeof(ap.ap.ssid));
    strlcpy((char *)ap.ap.password, CONFIG_AP_PASSWORD, sizeof(ap.ap.password));
    ap.ap.ssid_len = strlen(CONFIG_AP_SSID);
    ap.ap.channel = 6;
    ap.ap.max_connection = 4;
    ap.ap.authmode = strlen(CONFIG_AP_PASSWORD) >= 8 ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_LOGW(TAG, "==> Che do AP: ket noi WiFi \"%s\" (pass \"%s\") roi mo http://192.168.4.1/",
             CONFIG_AP_SSID, CONFIG_AP_PASSWORD);
}

static void wifi_start(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    s_ev = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_wifi, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_wifi, NULL));

    if (strlen(CONFIG_WIFI_SSID) == 0) {
        start_softap();
    } else {
        wifi_config_t sta = {0};
        /* SSID toi da 32 byte, KHONG can ky tu ket thuc: strlcpy se cat byte cuoi cua ten dai dung 32 byte
         * (vd. ten tieng Viet co dau "Sinh viên bách khoa thế nào" = 32 byte UTF-8) -> khong bao gio ket noi duoc */
        memcpy(sta.sta.ssid, CONFIG_WIFI_SSID, strnlen(CONFIG_WIFI_SSID, sizeof(sta.sta.ssid)));
        strlcpy((char *)sta.sta.password, CONFIG_WIFI_PASSWORD, sizeof(sta.sta.password));
        sta.sta.listen_interval = 1;          /* thuc moi beacon neu router van coi la dang ngu */
        ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
        ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta));
        /* Tat tiet kiem dien TRUOC khi ket noi: mac dinh driver bat modem sleep (listen 307 ms) luc ket noi,
         * tat sau do khong het tre -> ping 100-600 ms, /snap 16 KB mat ~3 s tren STA. */
        esp_wifi_set_ps(WIFI_PS_NONE);
        ESP_ERROR_CHECK(esp_wifi_start());
        esp_wifi_set_max_tx_power(84);        /* 84 x 0,25 = 21 dBm: cong suat phat toi da */
        ESP_LOGI(TAG, "Dang ket noi WiFi \"%s\"...", CONFIG_WIFI_SSID);
        EventBits_t b = xEventGroupWaitBits(s_ev, BIT_GOT_IP | BIT_FAIL, pdFALSE, pdFALSE,
                                            pdMS_TO_TICKS(20000));
        if (!(b & BIT_GOT_IP)) {
            ESP_LOGW(TAG, "Khong ket noi duoc WiFi -> chuyen sang AP du phong");
            start_softap();
        }
    }
    esp_wifi_set_ps(WIFI_PS_NONE);
}

extern const char index_html[] asm("_binary_index_html_start");
extern const char index_html_end[] asm("_binary_index_html_end");
static uint8_t *s_body;   /* PSRAM: anh + cau hoi */

static esp_err_t index_get(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, index_html, index_html_end - index_html);
}

/* ---- Task suy luan (core 1): detection -> intent -> tra loi tu ket qua detector ---- */
enum { SRC_UPLOAD, SRC_SNAP, SRC_LIVE };
static const char *const SRC_NAMES[] = {"upload", "snap", "camera"};
typedef struct {
    int src;                  /* SRC_UPLOAD: RGB888 trong s_body; SRC_SNAP: anh /snap; SRC_LIVE: frame moi nhat */
    const char *q;            /* cau hoi da normalize ("" = khong hoi) */
    TaskHandle_t waiter;
    /* ket qua */
    int err, n, intent, target, rule;
    char qn[256];             /* cau hoi sau khi viet lai teencode (dua vao model, hien tren web) */
    det_t d[MAX_DETS];
    det_timing_t t;
    int us_pre, us_intent;
    const char *loc;
    char answer[256];
} job_t;

static QueueHandle_t s_jobs;

static void infer_task(void *arg)
{
    job_t *j;
    infer_task_init();
    /* Tu kiem luc khoi dong (xem qua cong serial, khong can WiFi): toc do detection + intent mau */
    memset(s_body, 128, IMG_BYTES);
    int inv_min = 1 << 30, inv_sum = 0;
    const int RUNS = 1;                       /* 1 lan: board san sang nhanh (~1,5 s sau khi len WiFi) */
    for (int k = 0; k < RUNS; k++) {
        static det_t d[MAX_DETS];
        det_timing_t t = {0};
        int64_t t0 = esp_timer_get_time();
        infer_input_rgb888(s_body);
        int us_pre = (int)(esp_timer_get_time() - t0);
        int n = infer_detect(d, MAX_DETS, &t);
        ESP_LOGI(TAG, "selftest det #%d: %d box | pre %.1f ms, invoke %.1f ms, post %.2f ms", k, n,
                 us_pre / 1000.f, t.us_invoke / 1000.f, t.us_post / 1000.f);
        inv_min = t.us_invoke < inv_min ? t.us_invoke : inv_min;
        inv_sum += t.us_invoke;
        vTaskDelay(1);                        /* cho IDLE1 chay (task watchdog) */
    }
    ESP_LOGI(TAG, "selftest det: invoke min %.1f ms, tb %.1f ms (%d lan)", inv_min / 1000.f, inv_sum / 1000.f / RUNS, RUNS);
    static const char *const QS[] = {"co bao nhieu chai nuoc trong anh", "cai coc nam ben nao",
                                     "trong anh co nhung do vat gi", "hom nay troi co mua khong",
                                     "co bn cai dt z", "chuot may tinh mau gi", "co bao nhieu cai but"};
    for (int k = 0; k < (int)(sizeof QS / sizeof QS[0]); k++) {
        char q[64], qn[96];
        strlcpy(q, QS[k], sizeof q);
        normalize_text(q);
        int target = -1, rule = 0;
        int64_t t0 = esp_timer_get_time();
        int it = infer_intent_rules(q, qn, sizeof qn, &target, &rule);
        ESP_LOGI(TAG, "selftest intent \"%s\" -> \"%s\" -> %s / %s%s%s (%.2f ms)", q, qn, it >= 0 ? INTENT_NAMES[it] : "LOI",
                 target >= 0 ? TARGET_NAMES[target] : "-", rule ? " | luat: " : "", INTENT_RULE_NAMES[rule],
                 (esp_timer_get_time() - t0) / 1000.f);
    }
    for (;;) {
        if (xQueueReceive(s_jobs, &j, portMAX_DELAY) != pdTRUE) continue;
        g_infer_busy = true;
        j->err = 0; j->n = 0; j->intent = j->target = -1; j->rule = 0; j->qn[0] = 0; j->loc = ""; j->answer[0] = 0;
        int64_t t0 = esp_timer_get_time();
        if (j->src == SRC_SNAP) {
            if (camera_snap_to_model_input() != ESP_OK) j->err = 1;
        } else if (j->src == SRC_LIVE) {
            if (camera_to_model_input() != ESP_OK) j->err = 1;
        } else {
            infer_input_rgb888(s_body);
        }
        j->us_pre = (int)(esp_timer_get_time() - t0);
        if (!j->err && (j->n = infer_detect(j->d, MAX_DETS, &j->t)) < 0) j->err = 2;
        int64_t t1 = esp_timer_get_time();
        if (!j->err && j->q[0]) {
            j->intent = infer_intent_rules(j->q, j->qn, sizeof j->qn, &j->target, &j->rule);
            if (j->intent >= 0) make_answer(j->intent, j->target, j->d, j->n, j->answer, sizeof j->answer, &j->loc);
        }
        j->us_intent = (int)(esp_timer_get_time() - t1);
        g_infer_busy = false;
        xTaskNotifyGive(j->waiter);
        vTaskDelay(1);                        /* request lien tiep: van cho IDLE1 chay (task watchdog) */
    }
}

static esp_err_t run_post(httpd_req_t *req)
{
    size_t len = req->content_len;
    bool use_cam = len < IMG_BYTES;                           /* khong kem anh: dung camera */
    char qs[32], v[12];
    int src = SRC_UPLOAD;
    if (use_cam) {
        src = SRC_LIVE;
        if (httpd_req_get_url_query_str(req, qs, sizeof qs) == ESP_OK &&
            httpd_query_key_value(qs, "src", v, sizeof v) == ESP_OK && !strcmp(v, "snap")) src = SRC_SNAP;
    }
    if (len > IMG_BYTES + MAX_Q || (use_cam && len > MAX_Q))
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "body = [230400 byte RGB] + cau hoi");
    if (use_cam && !camera_ready())
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "khong co camera: gui kem anh 230400 byte RGB");
    uint8_t *dst = use_cam ? s_body + IMG_BYTES : s_body;    /* che do camera: chi nhan cau hoi */
    for (size_t got = 0; got < len;) {
        int r = httpd_req_recv(req, (char *)dst + got, len - got);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
        if (r <= 0) return ESP_FAIL;
        got += r;
    }
    char *q = (char *)s_body + IMG_BYTES;
    q[use_cam ? len : len - IMG_BYTES] = 0;
    normalize_text(q);

    static job_t job;                                         /* httpd 1 task -> 1 job moi luc */
    job.src = src;
    job.q = q;
    job.waiter = xTaskGetCurrentTaskHandle();
    job_t *jp = &job;
    xQueueSend(s_jobs, &jp, portMAX_DELAY);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    if (job.err) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR,
                                            job.err == 1 ? "camera loi / chua chup anh" : "detection loi");

    static char js[MAX_DETS * 80 + 640];
    size_t p = snprintf(js, sizeof js,
                        "{\"src\":\"%s\",\"ms_total\":%.1f,\"ms_pre\":%.1f,\"ms_det\":%.1f,\"ms_post\":%.1f,"
                        "\"ms_intent\":%.1f,\"dets\":[",
                        SRC_NAMES[src], (job.us_pre + job.t.us_invoke + job.t.us_post + job.us_intent) / 1000.f,
                        job.us_pre / 1000.f, job.t.us_invoke / 1000.f, job.t.us_post / 1000.f, job.us_intent / 1000.f);
    for (int i = 0; i < job.n; i++)
        p += snprintf(js + p, sizeof js - p, "%s{\"c\":\"%s\",\"s\":%.3f,\"b\":[%.4f,%.4f,%.4f,%.4f]}",
                      i ? "," : "", CLASS_NAMES[job.d[i].cls], job.d[i].score,
                      job.d[i].x1, job.d[i].y1, job.d[i].x2, job.d[i].y2);
    snprintf(js + p, sizeof js - p, "],\"intent\":\"%s\",\"target\":\"%s\",\"loc\":\"%s\",\"answer\":\"%s\","
             "\"q\":\"%s\",\"rule\":\"%s\"}",
             job.intent >= 0 ? INTENT_NAMES[job.intent] : "", job.target >= 0 ? TARGET_NAMES[job.target] : "",
             job.loc, job.answer, job.qn, INTENT_RULE_NAMES[job.rule]);   /* answer, qn khong chua dau " */
    ESP_LOGI(TAG, "%s: %d box | pre %.1f ms, invoke %.1f ms, post %.1f ms | intent %s (%.1f ms)",
             SRC_NAMES[src], job.n, job.us_pre / 1000.f, job.t.us_invoke / 1000.f,
             job.t.us_post / 1000.f, job.intent >= 0 ? INTENT_NAMES[job.intent] : "-", job.us_intent / 1000.f);
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, js);
}

/* GET /model : thong tin model detection nhung trong firmware (chi doc) */
static esp_err_t model_get(httpd_req_t *req)
{
    char info[400];
    infer_det_info(info, sizeof info);
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, info);
}

/* Tien xu ly anh camera: luu NVS (namespace "pre") -> khoi dong lai van giu tham so da chinh */
static void pre_load(void)
{
    nvs_handle_t h;
    pre_t p;
    size_t n = sizeof p;
    if (nvs_open("pre", NVS_READONLY, &h) != ESP_OK) return;
    if (nvs_get_blob(h, "p", &p, &n) == ESP_OK && n == sizeof p) infer_pre_set(&p);
    nvs_close(h);
    p = infer_pre_get();
    ESP_LOGI(TAG, "tien xu ly: sang %d, tuong phan %d%%, gamma %d%%, bao hoa %d%%", p.bright, p.contrast, p.gamma, p.sat);
}

static void pre_save(void)
{
    nvs_handle_t h;
    pre_t p = infer_pre_get();
    if (nvs_open("pre", NVS_READWRITE, &h) != ESP_OK) return;
    nvs_set_blob(h, "p", &p, sizeof p);
    nvs_commit(h);
    nvs_close(h);
}

/* GET /pre[?bright=0&contrast=100&gamma=100&sat=100 | ?reset=1]: doi (neu co) + luu, tra JSON tham so */
static esp_err_t pre_handler(httpd_req_t *req)
{
    char qs[96], v[12];
    pre_t p = infer_pre_get();
    if (httpd_req_get_url_query_str(req, qs, sizeof qs) == ESP_OK) {
        if (httpd_query_key_value(qs, "reset", v, sizeof v) == ESP_OK) p = (pre_t){0, 100, 100, 100};
        if (httpd_query_key_value(qs, "bright", v, sizeof v) == ESP_OK) p.bright = atoi(v);
        if (httpd_query_key_value(qs, "contrast", v, sizeof v) == ESP_OK) p.contrast = atoi(v);
        if (httpd_query_key_value(qs, "gamma", v, sizeof v) == ESP_OK) p.gamma = atoi(v);
        if (httpd_query_key_value(qs, "sat", v, sizeof v) == ESP_OK) p.sat = atoi(v);
        infer_pre_set(&p);
        pre_save();
        p = infer_pre_get();
    }
    char js[96];
    snprintf(js, sizeof js, "{\"bright\":%d,\"contrast\":%d,\"gamma\":%d,\"sat\":%d}", p.bright, p.contrast, p.gamma, p.sat);
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, js);
}

/* GET /thr[?bottle=0.3&cup=0.25...]: doi nguong score tung lop luc chay, tra JSON nguong hien tai */
static esp_err_t thr_handler(httpd_req_t *req)
{
    float *t = infer_class_thresh();
    char qs[200], v[12];
    if (httpd_req_get_url_query_str(req, qs, sizeof qs) == ESP_OK)
        for (int c = 0; c < NUM_CLASSES; c++)
            if (httpd_query_key_value(qs, CLASS_NAMES[c], v, sizeof v) == ESP_OK) {
                float x = atof(v);
                if (x >= 0.01f && x <= 0.99f) t[c] = x;
            }
    char js[256];
    size_t p = snprintf(js, sizeof js, "{");
    for (int c = 0; c < NUM_CLASSES; c++)
        p += snprintf(js + p, sizeof js - p, "%s\"%s\":%.3f", c ? "," : "", CLASS_NAMES[c], t[c]);
    snprintf(js + p, sizeof js - p, "}");
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, js);
}

void app_main(void)
{
    s_body = heap_caps_malloc(IMG_BYTES + MAX_Q + 1, MALLOC_CAP_SPIRAM);
    ESP_ERROR_CHECK(s_body ? ESP_OK : ESP_ERR_NO_MEM);
    if (infer_init() != 0) ESP_LOGE(TAG, "Nap model loi -> /run se khong dung duoc");
    s_jobs = xQueueCreate(1, sizeof(job_t *));
    /* Stack o SRAM trong (TFLM goi kernel sau). Uu tien < cam_task (configMAX_PRIORITIES - 2) */
    xTaskCreatePinnedToCore(infer_task, "infer", 16 * 1024, NULL, CONFIG_INFER_PRIO, NULL, CONFIG_INFER_CORE);
    ESP_LOGI(TAG, "Task infer: core %d, uu tien %d", CONFIG_INFER_CORE, CONFIG_INFER_PRIO);
    wifi_start();
    pre_load();                   /* sau nvs_flash_init (trong wifi_start) */

    httpd_handle_t h;
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.max_uri_handlers = 16;    /* / run thr pre model snap cam last.jpg pre.jpg = 9, mac dinh chi 8 */
    cfg.stack_size = 8 * 1024;    /* Invoke() da chuyen sang task infer */
    cfg.core_id = 0;              /* nhan/gui HTTP cung core voi WiFi, nhuong core 1 cho suy luan */
    ESP_ERROR_CHECK(httpd_start(&h, &cfg));
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/", .method = HTTP_GET, .handler = index_get});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/run", .method = HTTP_POST, .handler = run_post});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/thr", .method = HTTP_GET, .handler = thr_handler});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/pre", .method = HTTP_GET, .handler = pre_handler});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/model", .method = HTTP_GET, .handler = model_get});

    if (camera_web_start() != ESP_OK) ESP_LOGW(TAG, "Khong co camera -> web chi dung anh tai len");
    else camera_register_handlers(h);
}
