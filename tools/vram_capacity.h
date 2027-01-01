// Per-adapter search policy for vyr_vram. All sizes and bounds are in bytes.
#pragma once

#include "core/common.h"

#include <algorithm>
#include <utility>

namespace vyr {

// Keep large pages for bandwidth measurements. Only the tail needs to shrink.
constexpr uint64_t kCapacityStep = 16 * MiB;

inline uint64_t capacity_limit(uint64_t ceiling, uint64_t usage, uint64_t reserve) {
  if (usage >= ceiling || reserve >= ceiling - usage) return 0;
  return (ceiling - usage - reserve) / kCapacityStep * kCapacityStep;
}

class CapacitySearch {
 public:
  using Limits = std::vector<uint64_t>;
  static constexpr int kMaxAttempts = 32;

  // Start at the current budget even if the caller opts into probing beyond
  // it. Never grow the original safety ceiling during a search.
  CapacitySearch(const Limits& start, const Limits& ceiling) {
    if (start.empty() || start.size() != ceiling.size()) fail("Invalid GPU count for capacity search");
    for (size_t g = 0; g < start.size(); ++g) {
      if (start[g] > ceiling[g] || start[g] % kCapacityStep || ceiling[g] % kCapacityStep)
        fail("Invalid capacity search bounds");
      ranges_.push_back({0, ceiling[g], start[g]});
    }
  }

  // Recheck headroom after each release. A lower budget can invalidate a
  // previously passing size. The smaller placement must be tested again.
  Limits next(const Limits& live_ceiling) {
    if (live_ceiling.size() != ranges_.size()) fail("Missing capacity ceiling");
    Limits limits;
    for (size_t g = 0; g < ranges_.size(); ++g) {
      auto& r = ranges_[g];
      r.high = std::min(r.high, live_ceiling[g] / kCapacityStep * kCapacityStep);
      r.low = std::min(r.low, r.high);
      r.trial = std::min(r.trial, r.high);
      if (!r.trial && r.high) r.trial = std::min(r.high, kGrowth);
      limits.push_back(r.trial);
    }
    return limits;
  }

  // Only for fully checked data with known residency. A slow page indicates
  // where to look next, not how much memory is permanently unavailable.
  // Never publish the sum of independent per-GPU wins: the complete placement
  // must pass twice in a row, with fresh allocations, at the end of the search.
  bool observe(const Limits& slow_bytes) {
    if (slow_bytes.size() != ranges_.size()) fail("Missing GPU residency sample");
    Limits placement;
    bool clean = true, settled = true;
    for (size_t g = 0; g < ranges_.size(); ++g) {
      auto& r = ranges_[g];
      placement.push_back(r.trial);
      if (slow_bytes[g]) {
        if (slow_bytes[g] > r.trial) fail("Invalid slow page count");
        r.reject(slow_bytes[g]);
        clean = false;
      } else {
        r.low = r.trial;
        const uint64_t gap = r.high - r.low;
        r.trial += r.bracketed ? midpoint_step(gap) : std::min(gap, r.growth);
        if (!r.bracketed && r.growth <= gap / 2) r.growth *= 2;
      }
      settled &= r.high == r.low;
    }
    const bool confirmed = clean && settled && placement == last_pass_ &&
                           std::any_of(placement.begin(), placement.end(), [](uint64_t n) { return n != 0; });
    if (clean) last_pass_ = std::move(placement);
    else last_pass_.clear();
    return confirmed;
  }

  // A failed allocation says nothing about adapters whose data was not
  // checked. Leave those trials unchanged and narrow only the failing one.
  void out_of_memory(size_t gpu) {
    ranges_.at(gpu).reject(0);
    last_pass_.clear();
  }

 private:
  static constexpr uint64_t kGrowth = 256 * MiB;
  static uint64_t midpoint_step(uint64_t gap) {
    return ((gap / kCapacityStep + 1) / 2) * kCapacityStep;
  }

  struct Range {
    uint64_t low, high, trial;
    bool bracketed = false;
    uint64_t growth = kGrowth;

    void reject(uint64_t slow) {
      if (!trial) fail("Cannot reject an empty GPU allocation");
      high = trial - kCapacityStep;
      if (low > high) low = 0;  // a previously passing size failed confirmation
      const uint64_t hint = (trial - slow) / kCapacityStep * kCapacityStep;
      // Use the first measurement to get close, then bisect even if the
      // verifier reports an entire 256 MiB page for a much smaller spill.
      trial = !bracketed && hint > low && hint <= high ? hint : low + midpoint_step(high - low);
      bracketed = true;
    }
  };
  std::vector<Range> ranges_;
  Limits last_pass_;
};

}  // namespace vyr
