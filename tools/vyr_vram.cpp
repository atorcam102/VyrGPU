// vyr_vram - real VRAM aggregation test.
//
// For each target size, allocates a single logical range in the VyrGPU
// logical space, distributed over the physical GPUs using live DXGI budgets,
// with optional headroom probes up to dedicated memory minus usage and reserve:
//   1. fills every page on its owning GPU with a deterministic pattern
//      (generated on the GPU, no host upload),
//   2. verifies every word on the GPU (mismatch counter + checksum),
//   3. spot-checks random ranges by reading them back to the host and
//      comparing against the CPU reference,
//   4. measures on-GPU read bandwidth per page with GPU timestamps. A page that
//      had been demoted to system memory would read at PCIe speed (<1 GB/s on
//      the RTX 2060, ~40 GB/s on the RTX 5070 Ti) instead of VRAM speed
//      (hundreds of GB/s) - this is a residency estimate,
//   5. records DXGI local / non-local segment usage per GPU and the process
//      commit charge before/after, to separate VRAM residency from RAM paging.
//
// Usage: vyr_vram [--sizes 12,16,17,18,19,20,max] [--policy fill|prop|interleave]
//                 [--reserve-mb 256] [--probe-physical | --overcommit-mb N] [--out path]
#include "core/compute.h"
#include "core/logical_space.h"
#include "vram_capacity.h"

#include <psapi.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <optional>
#include <random>
#include <sstream>

using namespace vyr;

namespace {

uint64_t parse_mib(const std::string& text) {
  uint64_t value = 0;
  const char* end = text.data() + text.size();
  auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value > UINT64_MAX / MiB)
    fail("Invalid MiB count: " + text);
  return value * MiB;
}

uint64_t parse_gib(const std::string& text) {
  double value = 0;
  const char* end = text.data() + text.size();
  auto result = std::from_chars(text.data(), end, value);
  const double bytes = value * double(GiB);
  if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(bytes) || bytes < 1 ||
      bytes >= double(UINT64_MAX))
    fail("Invalid GiB size: " + text);
  return uint64_t(bytes);
}

uint64_t add_capacity(uint64_t a, uint64_t b) {
  if (b > UINT64_MAX - a) fail("Capacity overflow");
  return a + b;
}

using Limits = CapacitySearch::Limits;

uint64_t total_capacity(const Limits& limits) {
  uint64_t total = 0;
  for (auto v : limits) total = add_capacity(total, v);
  return total;
}

Json byte_list(const Limits& limits) {
  Json items = Json::array();
  for (auto v : limits) items.push(v);
  return items;
}

struct Verification {
  bool data_ok;
  bool known;
  Limits slow_bytes;
};

uint64_t process_commit() {
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)))
    fail("Cannot query process memory");
  return pmc.PrivateUsage;
}

uint64_t process_working_set() {
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)))
    fail("Cannot query working set");
  return pmc.WorkingSetSize;
}

uint64_t available_phys() {
  MEMORYSTATUSEX ms{sizeof(ms)};
  if (!GlobalMemoryStatusEx(&ms)) fail("Cannot query available physical memory");
  return ms.ullAvailPhys;
}

struct PageResult {
  int gpu = -1;
  double read_gbps = 0;         // first pass (right after fill)
  double steady_read_gbps = 0;  // second, verify-only pass
  uint32_t errors = 0;
  uint32_t first_checksum = 0;
};

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> sizes = {"12", "16", "17", "18", "19", "20", "max"};
  Placement policy = Placement::FillInOrder;
  uint64_t reserve = 256 * MiB;
  uint64_t overcommit = 0;
  bool allow_busy = false, probe_physical = false;
  std::string out = "bench/results/vram_aggregation.json";
  try {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (++i >= argc) fail("Missing argument for " + a);
        return argv[i];
      };
      if (a == "--sizes") {
        sizes.clear();
        std::string text = next();
        if (text.empty() || text.back() == ',') fail("Empty size in --sizes");
        std::stringstream ss(text);
        std::string t;
        while (std::getline(ss, t, ',')) sizes.push_back(t);
      } else if (a == "--policy") {
        std::string p = next();
        if (p == "prop") policy = Placement::Proportional;
        else if (p == "interleave") policy = Placement::Interleave;
        else if (p == "fill") policy = Placement::FillInOrder;
        else fail("Unknown placement policy: " + p);
      } else if (a == "--reserve-mb") reserve = parse_mib(next());
      else if (a == "--overcommit-mb") overcommit = parse_mib(next());
      else if (a == "--probe-physical") probe_physical = true;
      else if (a == "--out") out = next();
      else if (a == "--allow-busy") allow_busy = true;
      else fail("Unknown argument: " + a);
    }
    std::vector<uint64_t> requests;
    for (const auto& sz : sizes) requests.push_back(sz == "max" ? 0 : parse_gib(sz));
    const bool has_max = std::find(requests.begin(), requests.end(), 0) != requests.end();
    if (probe_physical && (overcommit || allow_busy || !has_max))
      fail("--probe-physical requires max and cannot be combined with --overcommit-mb or --allow-busy");
    if (probe_physical)
      std::puts("Physical probe: may exceed the DXGI budget and cause paging or stutter. Use only on idle GPUs.");
    auto gpus = enumerate_gpus();
    if (gpus.empty()) fail("No discrete D3D12 GPUs available");
    if (!ensure_gpus_idle(gpus, allow_busy)) return 2;
    std::vector<Gpu*> gp;
    for (auto& g : gpus) gp.push_back(g.get());
    std::vector<std::unique_ptr<ComputeKernels>> kernels;
    std::vector<std::unique_ptr<GpuTimer>> timers;
    std::vector<ComPtr<ID3D12Resource>> results, readbacks;
    for (auto* g : gp) {
      kernels.push_back(std::make_unique<ComputeKernels>(*g));
      timers.push_back(std::make_unique<GpuTimer>(*g, g->direct(), 1024));
      results.push_back(g->create_buffer(64 * KiB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
      readbacks.push_back(g->create_buffer(64 * KiB, D3D12_HEAP_TYPE_READBACK));
    }

    uint64_t physical_total = 0;
    for (auto* g : gp) physical_total = add_capacity(physical_total, g->dedicated_vram());
    std::vector<MemoryInfo> idle;
    for (auto* g : gp) idle.push_back(g->memory_info());

    Json report = Json::object();
    report["physical_aggregate_bytes"] = physical_total;
    Json gj = Json::array();
    for (size_t i = 0; i < gp.size(); ++i) {
      Json o = Json::object();
      o["name"] = gp[i]->name();
      o["dedicated_vram_bytes"] = gp[i]->dedicated_vram();
      o["local_budget_bytes"] = idle[i].local_budget;
      o["local_usage_idle_bytes"] = idle[i].local_usage;
      gj.push(o);
    }
    report["gpus"] = gj;
    report["system_ram_available_bytes"] = available_phys();
    report["reserve_per_gpu_bytes"] = reserve;
    report["overcommit_bytes"] = overcommit;
    report["probe_physical"] = probe_physical;
    report["capacity_step_bytes"] = kCapacityStep;
    Json runs = Json::array();

    auto measure = [&](uint64_t target, const Limits& limits, const std::vector<MemoryInfo>& before,
                       Json& run) -> Verification {
      const uint64_t commit0 = process_commit();
      const uint64_t ws0 = process_working_set();
      const uint64_t avail0 = available_phys();
      LogicalSpace space(gp, 256 * MiB);
      double t0 = now_sec();
      const uint64_t base = space.allocate(target, policy, limits);
      double t_alloc = now_sec() - t0;
      const uint32_t seed = 0xC0FFEEu ^ static_cast<uint32_t>(target >> 20);

      // 1+2. Fill and verify every page on its owner GPU; time the verify
      // pass per page (read bandwidth). Pages are batched per GPU per list.
      std::vector<PageResult> pr(space.pages().size());
      constexpr size_t kStride = D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT;
      static_assert(kStride >= 3 * sizeof(uint32_t));
      uint64_t checked_words = 0, incomplete_passes = 0, checksum_mismatches = 0;
      auto run_pass = [&](bool do_fill) {
        std::vector<std::unique_ptr<CmdContext>> ctx;
        for (auto* g : gp) ctx.push_back(std::make_unique<CmdContext>(g->device(), g->direct()));
        std::vector<uint32_t> stamp(gp.size(), 0);
        std::vector<std::vector<std::pair<size_t, uint32_t>>> stamped(gp.size());
        auto flush = [&](size_t g) {
          if (stamp[g] == 0) return;
          timers[g]->resolve(ctx[g]->list(), stamp[g]);
          auto to_copy = transition(results[g].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_STATE_COPY_SOURCE);
          ctx[g]->list()->ResourceBarrier(1, &to_copy);
          ctx[g]->list()->CopyBufferRegion(readbacks[g].Get(), 0, results[g].Get(), 0, 64 * KiB);
          ctx[g]->submit_and_wait();
          for (auto& [idx, s] : stamped[g]) {
            double sec = timers[g]->seconds(s, s + 1);
            if (!std::isfinite(sec) || sec <= 0) fail("Invalid GPU verification duration");
            (do_fill ? pr[idx].read_gbps : pr[idx].steady_read_gbps) = double(space.pages()[idx].size) / sec / 1e9;
          }
          // Each raw root UAV starts on an aligned byte boundary.
          uint32_t* m = nullptr;
          D3D12_RANGE r{0, 64 * KiB};
          VYR_CHECK(readbacks[g]->Map(0, &r, reinterpret_cast<void**>(&m)));
          for (size_t k = 0; k < stamped[g].size(); ++k) {
            const size_t idx = stamped[g][k].first;
            const uint32_t* counters = m + k * kStride / sizeof(*m);
            pr[idx].errors += counters[0];
            if (do_fill) pr[idx].first_checksum = counters[1];
            else if (pr[idx].first_checksum != counters[1]) ++checksum_mismatches;
            checked_words += counters[2];
            if (counters[2] != space.pages()[idx].size / sizeof(*m)) ++incomplete_passes;
          }
          D3D12_RANGE w{0, 0};
          readbacks[g]->Unmap(0, &w);
          stamped[g].clear();
          stamp[g] = 0;
          ctx[g]->begin();
        };
        // Zero counters with a fill of zeros via CopyBufferRegion from a zeroed upload buffer.
        std::vector<ComPtr<ID3D12Resource>> zeros;
        for (size_t g = 0; g < gp.size(); ++g) {
          zeros.push_back(gp[g]->create_buffer(64 * KiB, D3D12_HEAP_TYPE_UPLOAD));
          void* m = nullptr;
          VYR_CHECK(zeros[g]->Map(0, nullptr, &m));
          std::memset(m, 0, 64 * KiB);
          zeros[g]->Unmap(0, nullptr);
        }
        auto reset_counters = [&](size_t g) {
          ctx[g]->list()->CopyBufferRegion(results[g].Get(), 0, zeros[g].Get(), 0, 64 * KiB);
          auto b = transition(results[g].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
          ctx[g]->list()->ResourceBarrier(1, &b);
        };
        for (size_t i = 0; i < space.pages().size(); ++i) {
          const Page& p = space.pages()[i];
          size_t g = size_t(p.gpu);
          if (!stamp[g]) reset_counters(g);
          pr[i].gpu = p.gpu;
          auto* l = ctx[g]->list();
          const uint64_t words = p.size / 4, base_word = p.logical / 4;
          if (do_fill) {
            kernels[g]->fill(l, p.res->GetGPUVirtualAddress(), words, base_word, seed);
            auto b = uav_barrier();
            l->ResourceBarrier(1, &b);
          }
          uint32_t s = stamp[g];
          timers[g]->stamp(l, s);
          size_t slot = stamped[g].size();
          kernels[g]->verify(l, p.res->GetGPUVirtualAddress(), results[g]->GetGPUVirtualAddress() + slot * kStride,
                             words, base_word, seed, true);
          timers[g]->stamp(l, s + 1);
          stamped[g].push_back({i, s});
          stamp[g] += 2;
          if (stamped[g].size() >= 16) flush(g);
        }
        for (size_t g = 0; g < gp.size(); ++g) flush(g);
      };
      t0 = now_sec();
      run_pass(true);
      double t_fill_verify = now_sec() - t0;
      t0 = now_sec();
      run_pass(false);
      double t_verify2 = now_sec() - t0;

      // Memory accounting while everything is allocated and was just touched.
      std::vector<MemoryInfo> after;
      std::vector<double> verify_link;
      for (auto* g : gp) {
        after.push_back(g->memory_info());
        refresh_live_link(g->pci(), g->desc().VendorId);
        verify_link.push_back(g->pci().theoretical_bw_effective() / 1e9);
      }
      const uint64_t commit1 = process_commit();
      const uint64_t ws1 = process_working_set();
      const uint64_t avail1 = available_phys();

      // 3. Check up to 1 MiB per page, including sub-MiB tails.
      t0 = now_sec();
      std::mt19937_64 rng(target);
      uint64_t spot_errors = 0, spot_bytes = 0;
      std::vector<uint32_t> buf(1 * MiB / 4);
      for (size_t i = 0; i < space.pages().size(); ++i) {
        const Page& p = space.pages()[i];
        const uint64_t bytes = std::min(p.size, MiB);
        // A whole-MiB block index can never reach a final partial block.
        const uint64_t off = p.size % MiB ? p.size - bytes : (rng() % (p.size / MiB)) * MiB;
        space.read(p.logical + off, buf.data(), bytes);
        uint64_t w0 = (p.logical + off) / 4;
        for (size_t k = 0; k < bytes / sizeof(buf[0]); ++k)
          if (buf[k] != pattern_word(w0 + k, seed)) ++spot_errors;
        spot_bytes += bytes;
      }
      double t_spot = now_sec() - t0;

      // 4. Analyse per-GPU bandwidth and errors.
      auto st = space.stats();
      uint64_t gpu_errors = 0;
      Json per = Json::array();
      bool all_vram = true;
      bool residency_known = true;
      std::vector<uint64_t> demoted(gp.size(), 0);
      for (size_t g = 0; g < gp.size(); ++g) {
        double mn = 1e30, mx = 0, sum = 0, mn_first = 1e30;
        int n = 0;
        for (auto& r : pr)
          if (r.gpu == int(g)) {
            mn = std::min(mn, r.steady_read_gbps);
            mx = std::max(mx, r.steady_read_gbps);
            sum += r.steady_read_gbps;
            mn_first = std::min(mn_first, r.read_gbps);
            ++n;
            gpu_errors += r.errors;
          }
        // A long host check on GPU0 can leave GPU1 at idle link speed.
        // Use the higher rate observed after verification and readback.
        refresh_live_link(gp[g]->pci(), gp[g]->desc().VendorId);
        const double link = std::max(verify_link[g], gp[g]->pci().theoretical_bw_effective() / 1e9);
        const bool link_known = std::isfinite(link) && link > 0;
        const bool known = n > 0 && link_known;
        if (n) residency_known &= known;
        for (size_t i = 0; i < pr.size(); ++i)
          if (known && pr[i].gpu == int(g) && pr[i].steady_read_gbps < 4.0 * link)
            demoted[g] += space.pages()[i].size;
        bool vram = known && demoted[g] == 0;
        if (n) all_vram &= vram;
        int64_t local_delta = int64_t(after[g].local_usage) - int64_t(before[g].local_usage);
        int64_t nonlocal_delta = int64_t(after[g].nonlocal_usage) - int64_t(before[g].nonlocal_usage);
        Json o = Json::object();
        o["gpu"] = int(g);
        o["name"] = gp[g]->name();
        o["pages"] = n;
        o["allocated_bytes"] = st.allocated_per_gpu[g];
        o["replicated_bytes"] = st.replicated_per_gpu[g];
        o["local_usage_delta_bytes"] = (long long)local_delta;
        o["nonlocal_usage_delta_bytes"] = (long long)nonlocal_delta;
        o["local_usage_bytes"] = after[g].local_usage;
        o["local_budget_bytes"] = after[g].local_budget;
        o["first_pass_page_read_GBps_min"] = n ? Json(mn_first) : Json();
        o["page_read_GBps_min"] = n ? Json(mn) : Json();
        o["page_read_GBps_avg"] = n ? Json(sum / n) : Json();
        o["page_read_GBps_max"] = n ? Json(mx) : Json();
        o["pcie_link_GBps"] = link_known ? Json(link) : Json();
        o["all_pages_vram_resident"] = known ? Json(vram) : Json();
        o["demoted_bytes_detected_by_bandwidth"] = known ? Json(demoted[g]) : Json();
        per.push(o);
        const char* label = !n ? "NO PAGES" : !known ? "UNKNOWN LINK" :
                            vram ? "likely local" : "SLOW PAGES (possible paging)";
        std::printf("  gpu%zu %-26s pages %3d  alloc %10s  local %+7.2f GiB  nonlocal %+6.2f GiB  ",
                    g, gp[g]->name().c_str(), n, fmt_bytes(st.allocated_per_gpu[g]).c_str(), double(local_delta) / GiB,
                    double(nonlocal_delta) / GiB);
        if (n) std::printf("read %6.1f..%6.1f GB/s  ", mn, mx);
        std::puts(label);
        if (demoted[g]) std::printf("       -> %s of gpu%zu pages read at PCIe speed\n",
                                    fmt_bytes(demoted[g]).c_str(), g);
      }
      uint64_t alloc_total = 0;
      for (auto a : st.allocated_per_gpu) alloc_total += a;
      // Resident = allocated minus pages detected (by bandwidth) in system RAM.
      uint64_t resident_total = 0, paged_total = 0;
      for (size_t g = 0; g < gp.size(); ++g) {
        resident_total += st.allocated_per_gpu[g] - demoted[g];
        paged_total += demoted[g];
      }
      const bool complete = !incomplete_passes && !checksum_mismatches && checked_words == 2 * (alloc_total / 4);
      const bool placement_ok = target != total_capacity(limits) || st.allocated_per_gpu == limits;
      const bool ok = complete && placement_ok && alloc_total == align_up(target, 64 * KiB) &&
                      spot_bytes > 0 && gpu_errors == 0 && spot_errors == 0;
      if (residency_known)
        std::printf("  allocated %s | ESTIMATED resident %s | slow pages %s\n", fmt_bytes(alloc_total).c_str(),
                    fmt_bytes(resident_total).c_str(), fmt_bytes(paged_total).c_str());
      else
        std::printf("  allocated %s | residency unknown (missing PCIe link rate)\n", fmt_bytes(alloc_total).c_str());
      std::printf("  host: commit charge %+.2f GiB (backing-store reservation), working set %+.2f GiB, "
                  "available RAM %+.2f GiB\n",
                  (double(commit1) - double(commit0)) / GiB, (double(ws1) - double(ws0)) / GiB,
                  (double(avail1) - double(avail0)) / GiB);
      std::printf("  GPU words checked %llu, incomplete page passes %llu, checksum mismatches %llu\n",
                  (unsigned long long)checked_words, (unsigned long long)incomplete_passes,
                  (unsigned long long)checksum_mismatches);
      std::printf("  GPU verify errors %llu, host spot-check errors %llu over %s  ->  %s\n",
                  (unsigned long long)gpu_errors, (unsigned long long)spot_errors, fmt_bytes(spot_bytes).c_str(),
                  ok ? "DATA CORRECT" : "VERIFICATION FAILED");
      std::printf("  times: alloc %.2fs, fill+verify %.2fs, verify2 %.2fs, spot %.2fs\n", t_alloc, t_fill_verify,
                  t_verify2, t_spot);

      run["status"] = !ok ? "fail" : !residency_known ? "pass_data_residency_unknown" :
                      all_vram ? "pass" : "pass_data_but_not_all_vram";
      run["timings"] = "MEASURED";
      run["residency_method"] = "ESTIMATED from steady page bandwidth and the PCIe link rate";
      run["logical_base"] = base;
      Json mem = Json::object();
      mem["physical_aggregate_bytes"] = physical_total;
      mem["virtual_accessible_bytes"] = st.virtual_bytes;
      mem["allocated_bytes"] = alloc_total;
      mem["resident_vram_bytes"] = residency_known ? Json(resident_total) : Json();
      mem["replicated_bytes"] = 0;
      mem["paged_to_ram_bytes"] = residency_known ? Json(paged_total) : Json();
      mem["resident_exceeds_primary_physical_vram"] =
          residency_known ? Json(resident_total > gp[0]->dedicated_vram()) : Json();
      mem["process_commit_delta_bytes"] = (long long)(int64_t(commit1) - int64_t(commit0));
      mem["process_working_set_delta_bytes"] = (long long)(int64_t(ws1) - int64_t(ws0));
      mem["system_available_ram_delta_bytes"] = (long long)(int64_t(avail1) - int64_t(avail0));
      mem["exceeds_primary_physical_vram"] = alloc_total > gp[0]->dedicated_vram();
      run["memory"] = mem;
      run["per_gpu"] = per;
      run["gpu_verify_errors"] = gpu_errors;
      run["gpu_verify_words"] = checked_words;
      run["gpu_incomplete_page_passes"] = incomplete_passes;
      run["gpu_checksum_mismatches"] = checksum_mismatches;
      run["host_spot_check_errors"] = spot_errors;
      run["host_spot_check_bytes"] = spot_bytes;
      run["time_alloc_s"] = t_alloc;
      run["time_fill_verify_s"] = t_fill_verify;
      run["time_verify2_s"] = t_verify2;
      run["time_spot_s"] = t_spot;
      return {ok, residency_known, std::move(demoted)};
    };

    // Let deferred frees settle before taking another budget sample, including
    // after a failed allocation. The next sample still charges outstanding use.
    auto wait_for_release = [&](const std::vector<MemoryInfo>& before) {
      for (int w = 0; w < 200; ++w) {
        bool back = true;
        for (size_t g = 0; g < gp.size(); ++g) {
          const uint64_t usage = gp[g]->memory_info().local_usage;
          if (usage > before[g].local_usage && usage - before[g].local_usage >= kCapacityStep) back = false;
        }
        if (back) break;
        Sleep(50);
      }
    };

    bool verified = false, failed = false;
    for (size_t index = 0; index < requests.size(); ++index) {
      const bool maximum = !requests[index];
      std::optional<CapacitySearch> search;
      bool confirmed = false;
      const int attempts = maximum ? CapacitySearch::kMaxAttempts : 1;
      for (int attempt = 0; attempt < attempts; ++attempt) {
        std::vector<MemoryInfo> before;
        Limits budget, usage, start, ceiling;
        for (size_t g = 0; g < gp.size(); ++g) {
          const auto info = gp[g]->memory_info();
          before.push_back(info);
          budget.push_back(info.local_budget);
          usage.push_back(info.local_usage);
          const uint64_t physical = gp[g]->dedicated_vram();
          const uint64_t hard_limit = capacity_limit(physical, info.local_usage, reserve);
          uint64_t room = std::min(hard_limit, capacity_limit(info.local_budget, info.local_usage, reserve));
          if (g + 1 == gp.size()) room = add_capacity(room, overcommit);
          // Explicit numeric sizes can still exercise overcommit. A max
          // search must never certify more than the dedicated memory limit.
          if (maximum) room = std::min(hard_limit, room - room % kCapacityStep);
          start.push_back(room);
          ceiling.push_back(maximum && probe_physical ? hard_limit : room);
        }
        if (maximum && !search) search.emplace(start, ceiling);
        const Limits limits = maximum ? search->next(ceiling) : start;
        const uint64_t capacity = total_capacity(limits);
        const uint64_t target = maximum ? capacity : requests[index];
        std::printf("\n=== target %s (%s), attempt %d ===\n", sizes[index].c_str(), fmt_bytes(target).c_str(), attempt);
        Json run = Json::object();
        run["target"] = sizes[index];
        run["target_bytes"] = target;
        run["attempt"] = attempt;
        run["local_budget_before_bytes"] = byte_list(budget);
        run["local_usage_before_bytes"] = byte_list(usage);
        run["live_ceiling_bytes"] = byte_list(ceiling);
        run["placement_limits_bytes"] = byte_list(limits);
        if (!target || target > capacity) {
          std::printf("  SKIP: available capacity %s\n", fmt_bytes(capacity).c_str());
          run["status"] = target ? "skipped_exceeds_capacity" : "no_capacity";
          runs.push(run);
          break;
        }
        bool retry = false;
        try {
          const auto result = measure(target, limits, before, run);
          verified |= result.data_ok;
          failed |= !result.data_ok;
          if (maximum && result.data_ok && result.known) {
            confirmed = search->observe(result.slow_bytes);
            run["confirmed_max"] = confirmed;
            retry = !confirmed;
            if (confirmed) {
              std::printf("  Confirmed placement: %llu MiB (residency estimated from bandwidth)\n", target / MiB);
              for (size_t g = 0; g < limits.size(); ++g) std::printf("    gpu%zu: %llu MiB\n", g, limits[g] / MiB);
            } else if (run["status"].str() == "pass") {
              // Older readers collect all "pass" records as usable capacity.
              run["status"] = "provisional";
            }
          }
        } catch (const PageOutOfMemory& e) {
          std::printf("  ALLOCATION FAILED: %s\n", e.what());
          run["status"] = "out_of_memory";
          run["gpu"] = uint64_t(e.gpu);
          if (maximum) search->out_of_memory(e.gpu);
          retry = maximum;
          failed = !maximum;
        } catch (const std::exception& e) {
          std::fprintf(stderr, "VRAM probe failed: %s\n", e.what());
          run["status"] = "probe_failed";
          failed = true;
        }
        runs.push(std::move(run));
        if (failed) break;
        if (retry || index + 1 < requests.size()) wait_for_release(before);
        if (!retry) break;
      }
      if (maximum && !confirmed) {
        std::fprintf(stderr, "No repeatable all-local placement confirmed for max. Check the attempt log.\n");
        failed = true;
      }
      if (failed) break;
    }
    report["policy"] = policy == Placement::FillInOrder ? "fill" : policy == Placement::Proportional ? "prop" : "interleave";
    report["runs"] = runs;
    CreateDirectoryW(L"bench", nullptr);
    CreateDirectoryW(L"bench\\results", nullptr);
    if (!report.save(out)) fail("Could not save " + out);
    std::printf("\nSaved %s\n", out.c_str());
    if (failed || !verified) return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vyr_vram: %s\n", e.what());
    return 1;
  }
  return 0;
}
