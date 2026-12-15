#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define JITTER_HD __host__ __device__
#else
#define JITTER_HD
#endif

namespace flashinfer::far_emu {

// The integer CDF boundaries are round(2^32 * 0.999) and round(2^32 * 0.9999).
// Values are nanoseconds. The extra latency has mean 70 us (within 1 ns of rounding).
JITTER_HD inline uint32_t latency_from_uniform(uint32_t u) {
  constexpr uint64_t q999 = 4290672329ull;
  constexpr uint64_t q9999 = 4294537799ull;
  constexpr uint64_t end = 1ull << 32;
  if (u < q999) return 59956u + uint32_t(uint64_t(u) * 20044u / q999);
  if (u < q9999) return 80000u + uint32_t((uint64_t(u) - q999) * 20000u / (q9999 - q999));
  return 100000u + uint32_t((uint64_t(u) - q9999) * 20000u / (end - q9999));
}

JITTER_HD inline uint32_t sample_latency(uint32_t seed, uint32_t step, uint32_t packet) {
  // Mix a packet/key independently of the CUDA scheduling and reservation order.
  uint64_t x = ((uint64_t(step) << 32) | packet) + uint64_t(seed) * 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  x ^= x >> 31;
  return latency_from_uniform(uint32_t(x >> 32));
}

}  // namespace flashinfer::far_emu

#undef JITTER_HD
