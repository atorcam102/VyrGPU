// Deterministic unit checks for wait aggregation. No Vulkan loader or GPU.
#include "vk_wait.h"

#include <cstdio>
#include <cstdlib>

using vyrvk::wait_mirrored;

struct Budget {
  uint64_t ns;
  uint64_t remaining() const { return ns; }
};

static void require(bool ok, const char* what) {
  if (!ok) {
    fprintf(stderr, "Failed: %s\n", what);
    exit(1);
  }
}

int main() {
  // GPU0 finished A and GPU1 finished B. Neither logical object is ready.
  bool ready[2][2] = {{true, false}, {false, true}};
  auto poll = [&](int g, uint32_t i, uint32_t count, uint64_t ns) {
    require(ns == 0 && count == 1, "wait-any polls one object without blocking");
    return ready[g][i] ? VK_SUCCESS : VK_TIMEOUT;
  };
  require(wait_mirrored(2, 2, false, Budget{0}, poll) == VK_TIMEOUT, "crossed completions");

  // B finishes while the host is blocked on A. Recheck every candidate
  // before reporting a timeout, even when the last slice used the budget.
  Budget budget{500};
  auto progress = [&](int g, uint32_t i, uint32_t count, uint64_t ns) {
    if (!ns) return poll(g, i, count, ns);
    require(ns == budget.ns, "bounded wait-any");
    budget.ns = 0;
    ready[0][1] = true;
    return VK_TIMEOUT;
  };
  require(wait_mirrored(2, 2, false, budget, progress) == VK_SUCCESS, "second object wins");
  require(wait_mirrored(2, 2, false, Budget{0}, poll) == VK_SUCCESS, "second object already complete");

  budget.ns = 100;
  auto partial = [&](int g, uint32_t first, uint32_t count, uint64_t ns) {
    require(first == 0 && count == 2, "native wait-all batch");
    require(ns == (g == 0 ? 100 : 30), "one timeout across both GPUs");
    budget.ns = g == 0 ? 30 : 0;
    return g == 0 ? VK_SUCCESS : VK_TIMEOUT;
  };
  require(wait_mirrored(2, 2, true, budget, partial) == VK_TIMEOUT, "shared budget exhausted");

  auto lost = [](int g, uint32_t, uint32_t, uint64_t ns) {
    require(ns != UINT64_MAX, "do not block forever on the first GPU");
    return g == 0 ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
  };
  require(wait_mirrored(2, 1, false, Budget{UINT64_MAX}, lost) == VK_ERROR_DEVICE_LOST, "single-object loss");
  require(wait_mirrored(2, 2, false, Budget{UINT64_MAX}, lost) == VK_ERROR_DEVICE_LOST, "wait-any loss");
  puts("Mirrored wait checks passed");
}
