#include "core/common.h"

#include <stdexcept>

namespace vyr {

std::string hr_to_string(HRESULT hr) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "0x%08lX", static_cast<unsigned long>(hr));
  return buf;
}

void fail_hr(HRESULT hr, const char* expr, const char* file, int line) {
  char buf[1024];
  std::snprintf(buf, sizeof(buf), "%s failed with HRESULT %s at %s:%d", expr,
                hr_to_string(hr).c_str(), file, line);
  throw std::runtime_error(buf);
}

void fail(const std::string& msg) { throw std::runtime_error(msg); }

double now_sec() {
  static const double inv_freq = [] {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    return 1.0 / static_cast<double>(f.QuadPart);
  }();
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return static_cast<double>(c.QuadPart) * inv_freq;
}

std::string narrow(const std::wstring& w) {
  if (w.empty()) return {};
  int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  std::string s(n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
  return s;
}

std::string fmt_bytes(uint64_t b) {
  char buf[64];
  if (b >= GiB) std::snprintf(buf, sizeof(buf), "%.2f GiB", double(b) / GiB);
  else if (b >= MiB) std::snprintf(buf, sizeof(buf), "%.2f MiB", double(b) / MiB);
  else if (b >= KiB) std::snprintf(buf, sizeof(buf), "%.2f KiB", double(b) / KiB);
  else std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(b));
  return buf;
}

}  // namespace vyr
