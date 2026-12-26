#ifndef ZIRAN_NUMPY_RANDOM_H
#define ZIRAN_NUMPY_RANDOM_H
#include <stdint.h>

/* RandomState uses scalar initialization for integer seeds and combines the
 * high bits of two tempered words for a binary64 sample. */
static void np_mt_initialize(uint32_t state[624], uint32_t seed) {
  state[0] = seed;
  for (int i = 1; i < 624; i++) {
    uint32_t x = state[i - 1];
    state[i] = 1812433253U * (x ^ (x >> 30)) + i;
  }
}

static double np_mt_sample(uint32_t a, uint32_t b) {
  return ((a >> 5) * 67108864.0 + (b >> 6)) / 9007199254740992.0;
}
#endif
