#include "core/scheduler.h"

#include <algorithm>
#include <cstdio>

namespace vyr {

double per_item_cost(const DeviceCost& d, const WorkProfile& w) {
  double c = d.rate > 0 ? 1.0 / d.rate : 1e30;
  double ti = w.in_bytes > 0 ? w.in_bytes / d.h2d.bandwidth : 0.0;
  double to = w.out_bytes > 0 ? w.out_bytes / d.d2h.bandwidth : 0.0;
  double x = std::max(std::max(ti, to), (ti + to) / std::max(1.0, d.duplex));
  return std::max(c, x);
}

double predict_device_time(const DeviceCost& d, const WorkProfile& w, double share) {
  if (share <= 0) return 0;
  double lat = d.fixed_s;
  if (w.in_bytes > 0) lat += d.h2d.latency_s;
  if (w.out_bytes > 0) lat += d.d2h.latency_s;
  // Pipeline fill/drain: the first chunk's upload and the last chunk's
  // download cannot overlap with anything on this device.
  double items = share * double(w.items);
  if (w.chunk_items > 0) {
    double c = std::min<double>(double(w.chunk_items), items);
    if (w.in_bytes > 0) lat += c * w.in_bytes / d.h2d.bandwidth;
    if (w.out_bytes > 0) lat += c * w.out_bytes / d.d2h.bandwidth;
  }
  return lat + items * per_item_cost(d, w);
}

double predict_makespan(const std::vector<DeviceCost>& d, const WorkProfile& w, const std::vector<double>& s) {
  double m = 0;
  for (size_t i = 0; i < d.size(); ++i) m = std::max(m, predict_device_time(d[i], w, s[i]));
  return m;
}

std::vector<double> split_equal(size_t n) { return std::vector<double>(n, 1.0 / double(n)); }

std::vector<double> split_proportional(const std::vector<DeviceCost>& d) {
  double sum = 0;
  for (auto& x : d) sum += x.rate;
  std::vector<double> s;
  for (auto& x : d) s.push_back(x.rate / sum);
  return s;
}

SplitDecision split_bandwidth_aware(const std::vector<DeviceCost>& d, const WorkProfile& w, double min_gain) {
  SplitDecision r;
  std::vector<bool> active(d.size(), true);
  auto shares_for = [&](const std::vector<bool>& act) {
    double sum = 0;
    for (size_t i = 0; i < d.size(); ++i)
      if (act[i]) sum += 1.0 / per_item_cost(d[i], w);
    std::vector<double> s(d.size(), 0.0);
    for (size_t i = 0; i < d.size(); ++i)
      if (act[i]) s[i] = (1.0 / per_item_cost(d[i], w)) / sum;
    return s;
  };
  std::vector<double> single(d.size(), 0.0);
  single[0] = 1.0;
  r.predicted_single_s = predict_makespan(d, w, single);
  // Greedily drop the least useful secondary device while it does not help.
  for (;;) {
    auto s = shares_for(active);
    double t = predict_makespan(d, w, s);
    int worst = -1;
    double worst_t = 1e30;
    for (size_t i = 1; i < d.size(); ++i) {
      if (!active[i]) continue;
      auto a2 = active;
      a2[i] = false;
      double t2 = predict_makespan(d, w, shares_for(a2));
      if (t2 < worst_t) { worst_t = t2; worst = int(i); }
    }
    if (worst >= 0 && worst_t <= t * (1.0 + min_gain)) {
      active[worst] = false;
      continue;
    }
    r.shares = s;
    r.predicted_s = t;
    break;
  }
  char buf[256];
  int n_active = 0;
  for (bool a : active) n_active += a;
  if (n_active == 1)
    std::snprintf(buf, sizeof(buf), "secondary GPUs give < %.0f%% predicted gain: primary only (%.2f ms)",
                  min_gain * 100, r.predicted_s * 1e3);
  else
    std::snprintf(buf, sizeof(buf), "%d GPUs, predicted %.2f ms vs %.2f ms single (%.2fx)", n_active,
                  r.predicted_s * 1e3, r.predicted_single_s * 1e3, r.predicted_single_s / r.predicted_s);
  r.reason = buf;
  return r;
}

}  // namespace vyr
