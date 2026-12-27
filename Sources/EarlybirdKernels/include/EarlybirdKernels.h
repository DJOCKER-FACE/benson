#pragma once
#include <stddef.h>
#include <stdint.h>

// The inner loops of the wake-word recognizer, over its packed weights. They are the largest part of its work, and in C
// they need about half the instructions of the same loops in Swift.
//
// The results are the same bits with NEON and without: every step is rounded in the order written here.

/// Packed weights, `rows` x `cols`. Every `group` columns of a row share one scale and one zero, `groups` of them a row,
/// and a weight is `code * scale + zero`. 4-bit codes lie two in a byte, the lower half first; each row starts with a new
/// byte, and `group` is even.
typedef struct {
    const uint8_t *_Nonnull codes;
    const float *_Nonnull scales;
    const float *_Nonnull zeros;
    size_t rows, cols, groups, group;
} earlybird_weights;

/// Unpacks all rows into `out`, `rows` x `cols`: `code * scale`, rounded, plus `zero`, rounded again.
void earlybird_unpack4(earlybird_weights weights, float *_Nonnull out);
void earlybird_unpack8(earlybird_weights weights, float *_Nonnull out);

/// Multiplies `inputs` rows of `cols` numbers (1 to 4 rows) by the packed weights: `out[m * rows + r]` is input `m` times
/// weight row `r`. An input gets the same result alone as together with others.
///
/// Within a group the codes are multiplied without their scale, in eight lanes of fused multiply-adds, and the lanes are
/// added from the first to the last. The group then counts `lanes * scale + zero * sum`, where `sums[g * 4 + m]` is the sum
/// of group `g` of input `m`.
///
/// `scratch` has room for `inputs` x `cols` numbers. For 4 bits `cols` is even. The inputs are far below 2^100, or the
/// vectors would run over.
void earlybird_multiply4(earlybird_weights weights, const float *_Nonnull input, const float *_Nonnull sums, size_t inputs, float *_Nonnull scratch, float *_Nonnull out);
void earlybird_multiply8(earlybird_weights weights, const float *_Nonnull input, const float *_Nonnull sums, size_t inputs, float *_Nonnull scratch, float *_Nonnull out);
