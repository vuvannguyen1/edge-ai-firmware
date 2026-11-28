/* So khop logic C voi Python tren may host (khong can ESP32). Duoc goi boi tools/check_host.py.
 *   host_compare intent <cau_hoi.txt>   -> moi dong: 32 word id | 128 byte id
 *   host_compare det <dump.bin>         -> moi anh: "img n" roi n dong "cls score x1 y1 x2 y2" (pixel)
 * dump.bin: int32 so_anh; moi anh: 3 muc x (int32 H, W, zp; float scale; H*W*12 int8)
 * gcc -O2 -Imain -Imain/models test/host_compare.c main/logic.c main/models/vocab.cc -lm  (vocab.cc la C hop le) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "logic.h"
#include "vocab.h"

int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    if (!strcmp(argv[1], "intent")) {
        FILE *f = fopen(argv[2], "rb");
        char line[1024];
        int32_t w[WORD_LEN], b[BYTE_LEN];
        while (fgets(line, sizeof line, f)) {
            line[strcspn(line, "\r\n")] = 0;
            normalize_text(line);
            encode_intent(line, vocab, vocab_len, obj_phrases, obj_phrase_cls, obj_phrase_len, w, b);
            for (int i = 0; i < WORD_LEN; i++) printf("%d ", w[i]);
            printf("|");
            for (int i = 0; i < BYTE_LEN; i++) printf(" %d", b[i]);
            printf("\n");
        }
        return 0;
    }
    FILE *f = fopen(argv[2], "rb");
    int n_img;
    if (fread(&n_img, 4, 1, f) != 1) return 3;
    float conf[NUM_CLASSES] = DET_CLASS_THRESH;            /* argv[3..9] (neu co) de len nguong cua vocab.h */
    for (int c = 0; c < NUM_CLASSES && 3 + c < argc; c++) conf[c] = atof(argv[3 + c]);
    for (int im = 0; im < n_img; im++) {
        det_level_t lv[3];
        for (int l = 0; l < 3; l++) {
            int32_t hdr[3]; float sc;
            if (fread(hdr, 4, 3, f) != 3 || fread(&sc, 4, 1, f) != 1) return 4;
            size_t sz = (size_t)hdr[0] * hdr[1] * 12;
            int8_t *q = malloc(sz);
            if (fread(q, 1, sz, f) != sz) return 5;
            lv[l] = (det_level_t){q, hdr[0], hdr[1], sc, hdr[2]};
        }
        det_t d[100];
        int n = decode_levels(lv, 3, DET_BASE_K, conf, 0.5f, d, 20);
        printf("img %d\n", n);
        for (int i = 0; i < n; i++)
            printf("%d %.6f %.3f %.3f %.3f %.3f\n", d[i].cls, d[i].score, d[i].x1 * DET_IMG_W, d[i].y1 * DET_IMG_H,
                   d[i].x2 * DET_IMG_W, d[i].y2 * DET_IMG_H);
        for (int l = 0; l < 3; l++) free((void *)lv[l].q);
    }
    return 0;
}
