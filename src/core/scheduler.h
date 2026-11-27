// VyrGPU - cost model based work distribution.
//
// The model is deliberately simple and fully driven by measurements:
//   per device g:  T_g(n) = L_g + n * max(X_g, 1/R_g)
//   X_g = max(in/BW_h2d, out/BW_d2h, (in/BW_h2d + out/BW_d2h) / duplex_g)
// (transfers and compute are pipelined, so the slowest stage dominates; the
// duplex term captures links whose two directions do not fully overlap).
// R_g is the measured kernel throughput, BW from the topology probe. Nothing
// is specific to a PCIe width: a faster link simply lowers the transfer term.
#pragma once

#include "core/topology.h"

#include <string>
#include <vector>

namespace vyr {

struct DeviceCost {
  double rate = 0;      // work items per second (kernel only)
  LinkModel h2d, d2h;   // host links
  double fixed_s = 0;   // per-device fixed overhead (submission, sync)
  double duplex = 2.0;  // see GpuLinkProfile::duplex_factor
};

struct WorkProfile {
  uint64_t items = 0;
  double in_bytes = 0;   // host->device bytes per item
  double out_bytes = 0;  // device->host bytes per item
  uint64_t chunk_items = 0;  // pipeline granularity (0 = ignore fill cost)
};

double per_item_cost(const DeviceCost& d, const WorkProfile& w);
double predict_device_time(const DeviceCost& d, const WorkProfile& w, double share);
double predict_makespan(const std::vector<DeviceCost>& d, const WorkProfile& w, const std::vector<double>& shares);

std::vector<double> split_equal(size_t n);
std::vector<double> split_proportional(const std::vector<DeviceCost>& d);  // compute power only

struct SplitDecision {
  std::vector<double> shares;
  double predicted_s = 0;
  double predicted_single_s = 0;
  std::string reason;
};
// Bandwidth-aware split: shares ∝ 1/per_item_cost, then drops any device
// whose participation does not improve the predicted makespan by at least
// `min_gain` (relative). Device 0 is the primary.
SplitDecision split_bandwidth_aware(const std::vector<DeviceCost>& d, const WorkProfile& w, double min_gain = 0.03);

}  // namespace vyr
