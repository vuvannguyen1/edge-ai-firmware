/* Host: doc tung dong (cau da bo dau kieu trinh duyet) -> normalize_text -> intent_rewrite -> intent_oos_rule,
 * in "cau_viet_lai<TAB>luat". Dung boi pipeline/tools/check_intent_rules.py de so khop voi pipeline/intent/rules.py. */
#include <stdio.h>
#include <string.h>
#include "logic.h"
#include "vocab.h"

int main(void)
{
    static char line[1024], out[256];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        normalize_text(line);
        intent_rewrite(line, out, sizeof out);
        printf("%s\t%d\n", out, intent_oos_rule(out, obj_phrases, obj_phrase_len));
    }
    return 0;
}
