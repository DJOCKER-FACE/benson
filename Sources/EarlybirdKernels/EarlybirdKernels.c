#include "EarlybirdKernels.h"
#include <math.h>
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define VECTORS 1
#endif

// Never one rounding where the plain version has two: the last bit of a word's confidence would change.
#pragma clang fp contract(off)

static size_t smaller(size_t a, size_t b) { return a < b ? a : b; }

// MARK: - Unpacking

#if VECTORS
// The 16 weights a group of 4-bit codes can stand for, as four tables: the first byte of each, the second, and so on.
static inline uint8x16x4_t possible_weights(float scale, float zero) {
    static const float code[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    uint8x16_t v[4];
    for (int i = 0; i < 4; i++) v[i] = vreinterpretq_u8_f32(vaddq_f32(vmulq_n_f32(vld1q_f32(code + 4 * i), scale), vdupq_n_f32(zero)));
    const uint8x16_t a = vuzp1q_u8(v[0], v[1]), b = vuzp2q_u8(v[0], v[1]), c = vuzp1q_u8(v[2], v[3]), d = vuzp2q_u8(v[2], v[3]);
    return (uint8x16x4_t){{vuzp1q_u8(a, c), vuzp1q_u8(b, d), vuzp2q_u8(a, c), vuzp2q_u8(b, d)}};
}
#endif

void earlybird_unpack4(earlybird_weights w, float *restrict out) {
    const size_t stride = (w.cols + 1) / 2;
    for (size_t r = 0; r < w.rows; r++, out += w.cols) {
        const uint8_t *codes = w.codes + r * stride;
        for (size_t g = 0; g < w.groups && g * w.group < w.cols; g++) {
            const float scale = w.scales[r * w.groups + g], zero = w.zeros[r * w.groups + g];
            size_t c = g * w.group;
            const size_t end = smaller(c + w.group, w.cols);
#if VECTORS
            if (c + 32 <= end) {
                const uint8x16x4_t table = possible_weights(scale, zero);
                for (; c + 32 <= end; c += 32) {
                    const uint8x16_t both = vld1q_u8(codes + c / 2), low = vandq_u8(both, vdupq_n_u8(15)), high = vshrq_n_u8(both, 4);
                    const uint8x16_t code[2] = {vzip1q_u8(low, high), vzip2q_u8(low, high)};
                    for (int half = 0; half < 2; half++) {
                        uint8x16x4_t bytes;
                        for (int k = 0; k < 4; k++) bytes.val[k] = vqtbl1q_u8(table.val[k], code[half]);
                        vst4q_u8((uint8_t *)(out + c + 16 * half), bytes);
                    }
                }
            }
#endif
            for (; c < end; c++) {
                const float scaled = (float)(c % 2 ? codes[c / 2] >> 4 : codes[c / 2] & 15) * scale;
                out[c] = scaled + zero;
            }
        }
    }
}

void earlybird_unpack8(earlybird_weights w, float *restrict out) {
    for (size_t r = 0; r < w.rows; r++, out += w.cols) {
        const uint8_t *codes = w.codes + r * w.cols;
        for (size_t g = 0; g < w.groups && g * w.group < w.cols; g++) {
            const float scale = w.scales[r * w.groups + g], zero = w.zeros[r * w.groups + g];
            // The compiler makes good vectors of this one by itself.
            for (size_t c = g * w.group, end = smaller(c + w.group, w.cols); c < end; c++) {
                const float scaled = (float)codes[c] * scale;
                out[c] = scaled + zero;
            }
        }
    }
}

// MARK: - Multiplying, the plain way (also for sizes the vectors leave over)

static float dot4(const uint8_t *codes, const float *even, const float *odd, size_t bytes) {
    float e[8] = {0}, o[8] = {0};
    size_t b = 0;
    for (; b + 8 <= bytes; b += 8)
        for (int i = 0; i < 8; i++) {
            e[i] = fmaf((float)(codes[b + i] & 15), even[b + i], e[i]);
            o[i] = fmaf((float)(codes[b + i] >> 4), odd[b + i], o[i]);
        }
    float sum = e[0] + o[0];
    for (int i = 1; i < 8; i++) sum += e[i] + o[i];
    for (; b < bytes; b++) sum += (float)(codes[b] & 15) * even[b] + (float)(codes[b] >> 4) * odd[b];
    return sum;
}

static float dot8(const uint8_t *codes, const float *input, size_t count) {
    float lane[8] = {0};
    size_t c = 0;
    for (; c + 8 <= count; c += 8)
        for (int i = 0; i < 8; i++) lane[i] = fmaf((float)codes[c + i], input[c + i], lane[i]);
    float sum = lane[0];
    for (int i = 1; i < 8; i++) sum += lane[i];
    for (; c < count; c++) sum += (float)codes[c] * input[c];
    return sum;
}

// MARK: - Multiplying, with NEON

#if VECTORS
// Four bytes of `v` at a time, each at the start of a lane of its own.
static const uint8_t spread[4][16] = {
    {0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255},
    {4, 255, 255, 255, 5, 255, 255, 255, 6, 255, 255, 255, 7, 255, 255, 255},
    {8, 255, 255, 255, 9, 255, 255, 255, 10, 255, 255, 255, 11, 255, 255, 255},
    {12, 255, 255, 255, 13, 255, 255, 255, 14, 255, 255, 255, 15, 255, 255, 255}};
static inline float32x4_t floats(uint8x16_t v, int k) { return vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v, vld1q_u8(spread[k])))); }

static inline void turn(float32x4_t v[4]) {
    const float32x4_t a = vtrn1q_f32(v[0], v[1]), b = vtrn2q_f32(v[0], v[1]), c = vtrn1q_f32(v[2], v[3]), d = vtrn2q_f32(v[2], v[3]);
    v[0] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(c)));
    v[1] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(b), vreinterpretq_f64_f32(d)));
    v[2] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(c)));
    v[3] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(b), vreinterpretq_f64_f32(d)));
}
// Four times eight lanes, `first` the lanes 0 to 3 and `second` 4 to 7. Each eight are added in order, all four at once.
static inline float32x4_t ordered(float32x4_t first[4], float32x4_t second[4]) {
    turn(first);
    turn(second);
    float32x4_t sum = first[0];
    for (int i = 1; i < 4; i++) sum = vaddq_f32(sum, first[i]);
    for (int i = 0; i < 4; i++) sum = vaddq_f32(sum, second[i]);
    return sum;
}

// One group of two weight rows against one input, which is loaded once for both.
static inline void pair4(const uint8_t *codes, size_t stride, const float *even, const float *odd, size_t bytes, float32x4_t *first, float32x4_t *second) {
    float32x4_t e[2][2], o[2][2];
    for (int r = 0; r < 2; r++) e[r][0] = e[r][1] = o[r][0] = o[r][1] = vdupq_n_f32(0);
    for (size_t b = 0; b < bytes; b += 16) {
        float32x4_t x[4], y[4];
        for (int k = 0; k < 4; k++) x[k] = vld1q_f32(even + b + 4 * k), y[k] = vld1q_f32(odd + b + 4 * k);
        for (int r = 0; r < 2; r++) {
            const uint8x16_t both = vld1q_u8(codes + r * stride + b), low = vandq_u8(both, vdupq_n_u8(15)), high = vshrq_n_u8(both, 4);
            for (int k = 0; k < 4; k++) {
                e[r][k % 2] = vfmaq_f32(e[r][k % 2], floats(low, k), x[k]);
                o[r][k % 2] = vfmaq_f32(o[r][k % 2], floats(high, k), y[k]);
            }
        }
    }
    for (int r = 0; r < 2; r++) {
        first[r] = vaddq_f32(e[r][0], o[r][0]);
        second[r] = vaddq_f32(e[r][1], o[r][1]);
    }
}

// One group of one weight row against up to four inputs, for which the codes are unpacked once.
static inline __attribute__((always_inline)) float32x4_t inputs4(const uint8_t *codes, const float *even, const float *odd, size_t half, size_t bytes, const size_t inputs) {
    float32x4_t e[4][2], o[4][2], first[4], second[4];
    for (int m = 0; m < 4; m++) e[m][0] = e[m][1] = o[m][0] = o[m][1] = vdupq_n_f32(0);
    for (size_t b = 0; b < bytes; b += 16) {
        const uint8x16_t both = vld1q_u8(codes + b), low = vandq_u8(both, vdupq_n_u8(15)), high = vshrq_n_u8(both, 4);
        const float32x4_t l[4] = {floats(low, 0), floats(low, 1), floats(low, 2), floats(low, 3)};
        const float32x4_t h[4] = {floats(high, 0), floats(high, 1), floats(high, 2), floats(high, 3)};
        for (size_t m = 0; m < inputs; m++) {
            const float *x = even + m * half + b, *y = odd + m * half + b;
            for (int k = 0; k < 4; k++) e[m][k % 2] = vfmaq_f32(e[m][k % 2], l[k], vld1q_f32(x + 4 * k));
            for (int k = 0; k < 4; k++) o[m][k % 2] = vfmaq_f32(o[m][k % 2], h[k], vld1q_f32(y + 4 * k));
        }
    }
    for (int m = 0; m < 4; m++) {
        first[m] = vaddq_f32(e[m][0], o[m][0]);
        second[m] = vaddq_f32(e[m][1], o[m][1]);
    }
    return ordered(first, second);
}

static inline __attribute__((always_inline)) float32x4_t inputs8(const uint8_t *codes, const float *input, size_t cols, size_t count, const size_t inputs) {
    float32x4_t lanes[4][2], first[4], second[4];
    for (int m = 0; m < 4; m++) lanes[m][0] = lanes[m][1] = vdupq_n_f32(0);
    for (size_t c = 0; c < count; c += 16) {
        const uint8x16_t code = vld1q_u8(codes + c);
        const float32x4_t v[4] = {floats(code, 0), floats(code, 1), floats(code, 2), floats(code, 3)};
        for (size_t m = 0; m < inputs; m++)
            for (int k = 0; k < 4; k++) lanes[m][k % 2] = vfmaq_f32(lanes[m][k % 2], v[k], vld1q_f32(input + m * cols + c + 4 * k));
    }
    for (int m = 0; m < 4; m++) {
        first[m] = lanes[m][0];
        second[m] = lanes[m][1];
    }
    return ordered(first, second);
}

// All weight rows against up to four inputs. `bits` and `inputs` are constants where this is used, so that the compiler
// lays out a loop for each.
static inline __attribute__((always_inline)) void rows_times_inputs(earlybird_weights w, const float *even, const float *odd, const float *sums, const size_t inputs, const int bits, float *out) {
    for (size_t r = 0; r < w.rows; r++) {
        float32x4_t total = vdupq_n_f32(0);
        for (size_t g = 0; g < w.groups && g * w.group < w.cols; g++) {
            const size_t from = g * w.group, count = smaller(w.group, w.cols - from);
            const float32x4_t dot = bits == 4 ? inputs4(w.codes + (r * w.cols + from) / 2, even + from / 2, odd + from / 2, w.cols / 2, count / 2, inputs)
                                              : inputs8(w.codes + r * w.cols + from, even + from, w.cols, count, inputs);
            const float32x4_t scaled = vmulq_n_f32(dot, w.scales[r * w.groups + g]), shift = vmulq_n_f32(vld1q_f32(sums + 4 * g), w.zeros[r * w.groups + g]);
            total = vaddq_f32(total, vaddq_f32(scaled, shift));
        }
        float result[4];
        vst1q_f32(result, total);
        for (size_t m = 0; m < inputs; m++) out[m * w.rows + r] = result[m];
    }
}

// One input: four weight rows at a time, `rows` a multiple of four.
static void rows_times_input4(earlybird_weights w, const float *even, const float *odd, const float *sums, float *out) {
    const size_t stride = w.cols / 2, n = w.groups;
    for (size_t r = 0; r < w.rows; r += 4) {
        float32x4_t total = vdupq_n_f32(0);
        for (size_t g = 0; g < n && g * w.group < w.cols; g++) {
            const size_t from = g * w.group / 2, bytes = smaller(w.group / 2, stride - from);
            const uint8_t *codes = w.codes + r * stride + from;
            float32x4_t first[4], second[4];
            pair4(codes, stride, even + from, odd + from, bytes, first, second);
            pair4(codes + 2 * stride, stride, even + from, odd + from, bytes, first + 2, second + 2);
            const float *s = w.scales + r * n + g, *z = w.zeros + r * n + g;
            const float32x4_t scale = {s[0], s[n], s[2 * n], s[3 * n]}, zero = {z[0], z[n], z[2 * n], z[3 * n]};
            total = vaddq_f32(total, vaddq_f32(vmulq_f32(ordered(first, second), scale), vmulq_n_f32(zero, sums[4 * g])));
        }
        vst1q_f32(out + r, total);
    }
}

// How many of the rows the vectors can do.
static size_t vector_rows(earlybird_weights w, size_t inputs, int bits) {
    const size_t step = bits == 4 ? 32 : 16;
    if (w.cols % step || w.group % step || inputs < 1 || inputs > 4) return 0;
    return bits == 4 && inputs == 1 ? w.rows / 4 * 4 : w.rows;
}
#endif

// MARK: - Multiplying

void earlybird_multiply4(earlybird_weights w, const float *restrict even, const float *restrict odd, const float *restrict sums, size_t inputs, float *restrict out) {
    const size_t half = w.cols / 2;
    size_t r = 0;
#if VECTORS
    earlybird_weights part = w;
    part.rows = r = vector_rows(w, inputs, 4);
    if (r) switch (inputs) {
        case 1: rows_times_input4(part, even, odd, sums, out); break;
        case 2: rows_times_inputs(part, even, odd, sums, 2, 4, out); break;
        case 3: rows_times_inputs(part, even, odd, sums, 3, 4, out); break;
        case 4: rows_times_inputs(part, even, odd, sums, 4, 4, out); break;
    }
#endif
    for (; r < w.rows; r++)
        for (size_t m = 0; m < inputs; m++) {
            float total = 0;
            for (size_t g = 0; g < w.groups && g * w.group < w.cols; g++) {
                const size_t from = g * w.group / 2, bytes = smaller(w.group / 2, half - from);
                const float dot = dot4(w.codes + r * half + from, even + m * half + from, odd + m * half + from, bytes);
                total += dot * w.scales[r * w.groups + g] + w.zeros[r * w.groups + g] * sums[4 * g + m];
            }
            out[m * w.rows + r] = total;
        }
}

void earlybird_multiply8(earlybird_weights w, const float *restrict input, const float *restrict sums, size_t inputs, float *restrict out) {
    size_t r = 0;
#if VECTORS
    r = vector_rows(w, inputs, 8);
    if (r) switch (inputs) {
        case 1: rows_times_inputs(w, input, input, sums, 1, 8, out); break;
        case 2: rows_times_inputs(w, input, input, sums, 2, 8, out); break;
        case 3: rows_times_inputs(w, input, input, sums, 3, 8, out); break;
        case 4: rows_times_inputs(w, input, input, sums, 4, 8, out); break;
    }
#endif
    for (; r < w.rows; r++)
        for (size_t m = 0; m < inputs; m++) {
            float total = 0;
            for (size_t g = 0; g < w.groups && g * w.group < w.cols; g++) {
                const size_t from = g * w.group, count = smaller(w.group, w.cols - from);
                const float dot = dot8(w.codes + r * w.cols + from, input + m * w.cols + from, count);
                total += dot * w.scales[r * w.groups + g] + w.zeros[r * w.groups + g] * sums[4 * g + m];
            }
            out[m * w.rows + r] = total;
        }
}
