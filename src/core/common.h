// VyrGPU - common utilities shared by all components.
#pragma once

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace vyr {

using Microsoft::WRL::ComPtr;

[[noreturn]] void fail_hr(HRESULT hr, const char* expr, const char* file, int line);
[[noreturn]] void fail(const std::string& msg);

#define VYR_CHECK(x)                                                    \
  do {                                                                  \
    HRESULT hr__ = (x);                                                 \
    if (FAILED(hr__)) ::vyr::fail_hr(hr__, #x, __FILE__, __LINE__);     \
  } while (0)

// High resolution wall clock in seconds (QueryPerformanceCounter).
double now_sec();

std::string narrow(const std::wstring& w);
std::string hr_to_string(HRESULT hr);
std::string fmt_bytes(uint64_t bytes);

constexpr uint64_t KiB = 1024ull;
constexpr uint64_t MiB = 1024ull * KiB;
constexpr uint64_t GiB = 1024ull * MiB;

inline uint64_t align_up(uint64_t v, uint64_t a) {
  if (!a) fail("align_up: zero alignment");
  const uint64_t remainder = v % a;
  if (!remainder) return v;
  const uint64_t padding = a - remainder;
  if (v > UINT64_MAX - padding) fail("align_up: size overflow");
  return v + padding;
}

// Deterministic 32-bit mixing function used to generate and verify data
// patterns. The same function is implemented in HLSL (see compute.cpp).
inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Value expected at 32-bit word index `word` (global logical index) for a seed.
inline uint32_t pattern_word(uint64_t word, uint32_t seed) {
  return mix32(static_cast<uint32_t>(word) ^ mix32(static_cast<uint32_t>(word >> 32) + seed));
}

}  // namespace vyr
