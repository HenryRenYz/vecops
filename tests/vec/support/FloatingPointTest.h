// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_TESTS_VEC_FLOATINGPOINTTEST_H
#define VECOPS_TESTS_VEC_FLOATINGPOINTTEST_H

#include <concepts>
#include <cstdint>
#include <cstring>

namespace vec_test {

/**
 * Widening conversion used by the scalar accuracy oracles.
 *
 * Every math-family suite already read a narrow scalar through double before
 * comparing it (the narrow formats only gain precision through the f32
 * pipeline). Keeping one definition avoids three subtly different copies.
 */
template <typename T>
double as_double(T value) {
  return static_cast<double>(value);
}

/**
 * Raw IEEE-754 bit pattern of a floating scalar.
 *
 * `float16_t`/`bfloat16_t` expose `to_bits()`; the wider formats are read
 * through `memcpy` so the helper makes no union/aliasing assumption. The
 * narrow branch is selected by type identity, exactly as the pre-existing
 * per-file copies did, so this extraction does not change any comparison.
 */
template <typename T>
std::uint64_t bits(T value) {
  if constexpr (std::same_as<T, float>) {
    std::uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
  } else if constexpr (std::same_as<T, double>) {
    std::uint64_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
  } else {
    return value.to_bits();
  }
}

/**
 * Compare floating bit patterns or integer values exactly.
 * Preserves zero signs and distinguishes NaN payloads.
 */
template <typename T>
bool values_identical(T expected, T actual) {
  if constexpr (std::same_as<T, float> || std::same_as<T, double> ||
                requires(T value) { value.to_bits(); }) {
    return bits(expected) == bits(actual);
  } else {
    return expected == actual;
  }
}

/**
 * Distance in raw bit patterns between two same-sign floating values.
 *
 * This is a plain unsigned difference, not a sign-ordered distance: callers
 * first reject sign disagreements (the zero crossing is a contract violation
 * for the log/reciprocal families), so the raw difference is the ULP count
 * they intend. The sign-ordered variant used by the trig suite stays local to
 * its own file because it is not duplicated elsewhere.
 */
template <typename T>
std::uint64_t ulps_between(T expected, T actual) {
  const std::uint64_t expected_bits = bits(expected);
  const std::uint64_t actual_bits = bits(actual);
  return expected_bits > actual_bits ? expected_bits - actual_bits
                                     : actual_bits - expected_bits;
}

} // namespace vec_test

#endif // VECOPS_TESTS_VEC_FLOATINGPOINTTEST_H
