#include <stdint.h>
#include <stdio.h>
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

int main(void) {
    // IQ4_XS's levels for the two codes of a byte: the low one's in byte 0,
    // the high one's in byte 2 (muse_dense).
    uint32_t pairs[256];
    // The signs of eight weights as two words of bytes: 0xfe for a minus
    // (an odd value's negation is its XOR with that), then 0xff, then 0xff
    // for seven signs whose parity gives the eighth.
    uint8_t odd[256][8], all[256][8], seven[128][8];
    for (int i = 0; i < 256; i++) for (int k = 0; k < 8; k++) {
        odd[i][k] = i>>k&1 ? 0xfe : 0;
        all[i][k] = i>>k&1 ? 0xff : 0;
        if (i < 128) seven[i][k] = (k < 7 ? i>>k&1 : __builtin_parity(i)) ? 0xff : 0;
    }
    for (int i = 0; i < 256; i++) pairs[i] = (uint8_t)kvalues_iq4nl[i&15] | (uint32_t)(uint8_t)kvalues_iq4nl[i>>4] << 16;
    return fwrite(iq2xxs_grid, sizeof(iq2xxs_grid), 1, stdout) != 1 ||
           fwrite(iq3s_grid, sizeof(iq3s_grid), 1, stdout) != 1 ||
           fwrite(iq3xxs_grid, sizeof(iq3xxs_grid), 1, stdout) != 1 ||
           fwrite(iq2s_grid, sizeof(iq2s_grid), 1, stdout) != 1 ||
           fwrite(iq2xs_grid, sizeof(iq2xs_grid), 1, stdout) != 1 ||
           fwrite(iq1s_grid, sizeof(iq1s_grid), 1, stdout) != 1 ||
           fwrite(pairs, sizeof(pairs), 1, stdout) != 1 ||
           fwrite(odd, sizeof(odd), 1, stdout) != 1 || fwrite(all, sizeof(all), 1, stdout) != 1 ||
           fwrite(seven, sizeof(seven), 1, stdout) != 1 || fflush(stdout);
}
