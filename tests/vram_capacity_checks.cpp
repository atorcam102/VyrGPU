// CPU-only policy tests. Synthetic boundaries here are not GPU measurements.
#include "vram_capacity.h"

using namespace vyr;

namespace {
using Limits = CapacitySearch::Limits;
constexpr uint64_t step = kCapacityStep;

void check(bool condition, const char* message) {
  if (!condition) fail(message);
}

void check_limits() {
  check(!capacity_limit(32, 33, 1), "Usage underflow");
  check(!capacity_limit(4 * GiB, 1, UINT64_MAX), "Reserve underflow");
  check(capacity_limit(5 * GiB + 31 * MiB, 8 * MiB, 256 * MiB) == 4 * GiB + 784 * MiB,
        "Lost a tail smaller than a page");
  check(capacity_limit(UINT64_MAX, 0, 0) == UINT64_MAX - step + 1, "Limit rounded up");
}

void check_historical_retry() {
  // First max attempt in vram_aggregation.json. GPU0 reported 512 MiB
  // of slow pages. No evidence warranted dropping another 256 MiB.
  const Limits first{14848 * MiB, 4864 * MiB};
  CapacitySearch s(first, first);
  check(s.next(first) == first, "Skipped initial placement");
  check(!s.observe({512 * MiB, 0}), "Accepted a spill");
  check(s.next(first) == Limits{14336 * MiB, 4864 * MiB}, "Double-counted the reserve or shrank GPU1");
  check(!s.observe({0, 0}), "Stopped at the first successful retry");
  const auto larger = s.next(first);
  check(larger[0] > 14336 * MiB && larger[0] < first[0] && larger[1] == first[1], "Did not search the gap");
}

void check_pressure() {
  const Limits cap{12 * step, 6 * step};
  CapacitySearch s(cap, cap);
  s.next(cap);
  s.out_of_memory(1);
  const auto reduced = s.next(cap);
  check(reduced[0] == cap[0] && reduced[1] < cap[1], "OOM affected the other GPU");
  check(!s.observe({0, 0}), "Reported an unconfirmed allocation");

  CapacitySearch moving(cap, cap);
  moving.next(cap);
  check(!moving.observe({0, 0}), "One sample is insufficient");
  const Limits lower{11 * step, 6 * step};
  check(moving.next(lower) == lower, "Ignored a live budget cut");
  check(!moving.observe({0, 0}), "Reused a different placement as confirmation");
  check(moving.next(cap) == lower, "Exceeded the reduced ceiling");
  check(!moving.observe({step, 0}), "Accepted a failed confirmation");
  const auto retry = moving.next(cap);
  check(retry[0] < lower[0] && retry[1] == lower[1], "Did not reopen a failed confirmation");
}

void check_convergence(const Limits& start, const Limits& cap, const Limits& boundary) {
  CapacitySearch s(start, cap);
  Limits previous;
  for (int attempt = 0; attempt < CapacitySearch::kMaxAttempts; ++attempt) {
    const auto trial = s.next(cap);
    Limits slow(cap.size());
    for (size_t g = 0; g < cap.size(); ++g) {
      check(trial[g] <= cap[g] && trial[g] % step == 0, "Invalid probe");
      if (trial[g] > boundary[g]) {
        // A whole page can read slowly even for a much smaller overshoot.
        slow[g] = std::min(trial[g], align_up(trial[g] - boundary[g], 256 * MiB));
      }
    }
    if (s.observe(slow)) {
      check(trial == boundary && previous == trial, "Wrong or unconfirmed final placement");
      return;
    }
    previous = trial;
  }
  fail("Search did not converge");
}
}  // namespace

int main() {
  try {
    check_limits();
    check_historical_retry();
    check_pressure();
    // Both GPUs can fail independently, including while the other grows.
    for (uint64_t a = 0; a <= 48; ++a)
      for (uint64_t b = 0; b <= 19; ++b)
        if (a || b) check_convergence({32 * step, 9 * step}, {48 * step, 19 * step}, {a * step, b * step});
    check_convergence({0, 3 * GiB}, {0, 32 * GiB}, {0, 31 * GiB - step});
    check_convergence({14 * GiB, 5 * GiB}, {15 * GiB, 6 * GiB}, {14 * GiB - step, 5 * GiB + 7 * step});
    std::puts("VRAM capacity policy checks passed (CPU only)");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vram_capacity_checks: %s\n", e.what());
    return 1;
  }
}
