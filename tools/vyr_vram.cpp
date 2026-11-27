// vyr_vram - real VRAM aggregation test.
//
// For each target size, allocates a single logical range in the VyrGPU
// logical space, distributed over the physical GPUs according to their DXGI
// budgets, then:
//   1. fills every page on its owning GPU with a deterministic pattern
//      (generated on the GPU, no host upload),
//   2. verifies every word on the GPU (mismatch counter + checksum),
//   3. spot-checks random ranges by reading them back to the host and
//      comparing against the CPU reference,
//   4. measures on-GPU read bandwidth per page with GPU timestamps. A page that
//      had been demoted to system memory would read at PCIe speed (<1 GB/s on
//      the RTX 2060, ~40 GB/s on the RTX 5070 Ti) instead of VRAM speed
//      (hundreds of GB/s) - this is the residency proof,
//   5. records DXGI local / non-local segment usage per GPU and the process
//      commit charge before/after, to separate VRAM residency from RAM paging.
//
// Usage: vyr_vram [--sizes 12,16,17,18,19,20,max] [--policy fill|prop|interleave]
//                 [--reserve-mb 256] [--overcommit-mb N] [--out path]
#include "core/compute.h"
#include "core/logical_space.h"

#include <psapi.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <sstream>

using namespace vyr;

namespace {

uint64_t process_commit() {
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
  return pmc.PrivateUsage;
}

uint64_t process_working_set() {
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
  return pmc.WorkingSetSize;
}

uint64_t available_phys() {
  MEMORYSTATUSEX ms{sizeof(ms)};
  GlobalMemoryStatusEx(&ms);
  return ms.ullAvailPhys;
}

struct PageResult {
  int gpu = -1;
  double read_gbps = 0;         // first pass (right after fill)
  double steady_read_gbps = 0;  // second, verify-only pass
  uint32_t errors = 0;
};

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> sizes = {"12", "16", "17", "18", "19", "20", "max"};
  Placement policy = Placement::FillInOrder;
  uint64_t reserve = 256 * MiB;
  uint64_t overcommit = 0;
  bool allow_busy = false;
  std::string out = "bench/results/vram_aggregation.json";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--sizes" && i + 1 < argc) {
      sizes.clear();
      std::stringstream ss(argv[++i]);
      std::string t;
      while (std::getline(ss, t, ',')) sizes.push_back(t);
    } else if (a == "--policy" && i + 1 < argc) {
      std::string p = argv[++i];
      policy = p == "prop" ? Placement::Proportional : p == "interleave" ? Placement::Interleave : Placement::FillInOrder;
    } else if (a == "--reserve-mb" && i + 1 < argc) reserve = std::stoull(argv[++i]) * MiB;
    else if (a == "--overcommit-mb" && i + 1 < argc) overcommit = std::stoull(argv[++i]) * MiB;
    else if (a == "--out" && i + 1 < argc) out = argv[++i];
    else if (a == "--allow-busy") allow_busy = true;
  }

  try {
    auto gpus = enumerate_gpus();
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
    for (auto* g : gp) physical_total += g->dedicated_vram();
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
    Json runs = Json::array();

    // Per-GPU placement limits: budget minus current usage minus a reserve.
    std::vector<uint64_t> limits;
    uint64_t max_effective = 0;
    for (size_t i = 0; i < gp.size(); ++i) {
      uint64_t free_b = idle[i].local_budget > idle[i].local_usage + reserve
                            ? idle[i].local_budget - idle[i].local_usage - reserve
                            : 0;
      free_b = free_b / (256 * MiB) * (256 * MiB) + (i == gp.size() - 1 ? overcommit : 0);
      limits.push_back(free_b);
      max_effective += free_b;
    }
    std::printf("Physical aggregate %s, placement limits:", fmt_bytes(physical_total).c_str());
    for (size_t i = 0; i < gp.size(); ++i) std::printf(" gpu%zu=%s", i, fmt_bytes(limits[i]).c_str());
    std::printf("  (max effective %s)\n", fmt_bytes(max_effective).c_str());

    int attempt = 0;
    for (size_t si = 0; si < sizes.size(); ++si) {
      const std::string sz = sizes[si];
      uint64_t target = sz == "max" ? max_effective : uint64_t(std::stod(sz) * double(GiB));
      std::printf("\n=== target %s (%s) ===\n", sz.c_str(), fmt_bytes(target).c_str());
      Json run = Json::object();
      run["target"] = sz;
      run["target_bytes"] = target;
      run["attempt"] = attempt;
      {
        Json lj = Json::array();
        for (auto l : limits) lj.push(l);
        run["placement_limits_bytes"] = lj;
      }
      if (target > max_effective) {
        std::printf("  SKIP: exceeds max effective capacity %s\n", fmt_bytes(max_effective).c_str());
        run["status"] = "skipped_exceeds_capacity";
        runs.push(run);
        continue;
      }
      const uint64_t commit0 = process_commit();
      const uint64_t ws0 = process_working_set();
      const uint64_t avail0 = available_phys();
      std::vector<MemoryInfo> before;
      for (auto* g : gp) before.push_back(g->memory_info());

      LogicalSpace space(gp, 256 * MiB);
      double t0 = now_sec();
      uint64_t base = 0;
      try {
        base = space.allocate(target, policy, limits);
      } catch (const std::exception& e) {
        std::printf("  ALLOCATION FAILED: %s\n", e.what());
        run["status"] = std::string("allocation_failed: ") + e.what();
        runs.push(run);
        continue;
      }
      double t_alloc = now_sec() - t0;
      const uint32_t seed = 0xC0FFEEu ^ static_cast<uint32_t>(target >> 20);

      // 1+2. Fill and verify every page on its owner GPU; time the verify
      // pass per page (read bandwidth). Pages are batched per GPU per list.
      std::vector<PageResult> pr(space.pages().size());
      auto run_pass = [&](bool do_fill) {
        std::vector<std::unique_ptr<CmdContext>> ctx;
        for (auto* g : gp) ctx.push_back(std::make_unique<CmdContext>(g->device(), g->direct()));
        std::vector<uint32_t> stamp(gp.size(), 0);
        std::vector<std::vector<std::pair<size_t, uint32_t>>> stamped(gp.size());
        auto flush = [&](size_t g) {
          if (stamp[g] == 0) return;
          timers[g]->resolve(ctx[g]->list(), stamp[g]);
          ctx[g]->list()->CopyBufferRegion(readbacks[g].Get(), 0, results[g].Get(), 0, 64 * KiB);
          ctx[g]->submit_and_wait();
          for (auto& [idx, s] : stamped[g]) {
            double sec = timers[g]->seconds(s, s + 1);
            (do_fill ? pr[idx].read_gbps : pr[idx].steady_read_gbps) = double(space.pages()[idx].size) / sec / 1e9;
          }
          // Per-page error counters live at results[g][page_slot * 8].
          uint32_t* m = nullptr;
          D3D12_RANGE r{0, 64 * KiB};
          VYR_CHECK(readbacks[g]->Map(0, &r, reinterpret_cast<void**>(&m)));
          for (size_t k = 0; k < stamped[g].size(); ++k) pr[stamped[g][k].first].errors += m[k * 2];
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
          auto b = uav_barrier();
          ctx[g]->list()->ResourceBarrier(1, &b);
        };
        for (size_t g = 0; g < gp.size(); ++g) reset_counters(g);
        for (size_t i = 0; i < space.pages().size(); ++i) {
          const Page& p = space.pages()[i];
          size_t g = size_t(p.gpu);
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
          kernels[g]->verify(l, p.res->GetGPUVirtualAddress(), results[g]->GetGPUVirtualAddress() + slot * 8, words,
                             base_word, seed);
          timers[g]->stamp(l, s + 1);
          stamped[g].push_back({i, s});
          stamp[g] += 2;
          if (stamped[g].size() >= 16) {
            flush(g);
            reset_counters(g);
          }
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
      for (auto* g : gp) after.push_back(g->memory_info());
      const uint64_t commit1 = process_commit();
      const uint64_t ws1 = process_working_set();
      const uint64_t avail1 = available_phys();

      // 3. Host spot checks: random 1 MiB windows from every page.
      t0 = now_sec();
      std::mt19937_64 rng(target);
      uint64_t spot_errors = 0, spot_bytes = 0;
      std::vector<uint32_t> buf(1 * MiB / 4);
      for (size_t i = 0; i < space.pages().size(); ++i) {
        const Page& p = space.pages()[i];
        uint64_t off = (rng() % (p.size / MiB)) * MiB;
        space.read(p.logical + off, buf.data(), MiB);
        uint64_t w0 = (p.logical + off) / 4;
        for (size_t k = 0; k < buf.size(); ++k)
          if (buf[k] != pattern_word(w0 + k, seed)) ++spot_errors;
        spot_bytes += MiB;
      }
      double t_spot = now_sec() - t0;

      // 4. Analyse per-GPU bandwidth and errors.
      auto st = space.stats();
      uint64_t gpu_errors = 0;
      Json per = Json::array();
      bool all_vram = true;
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
        // A page is considered VRAM-resident if it reads faster than 4x the
        // GPU's measured PCIe link (data paged to RAM must cross the link).
        double link = gp[g]->pci().theoretical_bw_effective() / 1e9;
        for (size_t i = 0; i < pr.size(); ++i)
          if (pr[i].gpu == int(g) && pr[i].steady_read_gbps < 4.0 * link) demoted[g] += space.pages()[i].size;
        bool vram = demoted[g] == 0;
        all_vram = all_vram && vram;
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
        o["first_pass_page_read_GBps_min"] = n ? mn_first : 0.0;
        o["page_read_GBps_min"] = n ? mn : 0.0;
        o["page_read_GBps_avg"] = n ? sum / n : 0.0;
        o["page_read_GBps_max"] = mx;
        o["pcie_link_GBps"] = link;
        o["all_pages_vram_resident"] = vram;
        o["demoted_bytes_detected_by_bandwidth"] = demoted[g];
        per.push(o);
        std::printf("  gpu%zu %-26s pages %3d  alloc %10s  local %+7.2f GiB  nonlocal %+6.2f GiB  read %6.1f..%6.1f GB/s  %s\n",
                    g, gp[g]->name().c_str(), n, fmt_bytes(st.allocated_per_gpu[g]).c_str(), double(local_delta) / GiB,
                    double(nonlocal_delta) / GiB, n ? mn : 0.0, mx, vram ? "VRAM-resident" : "SOME PAGES IN SYSTEM RAM");
        if (!vram) std::printf("       -> %s of gpu%zu pages read at PCIe speed: demoted to system memory by the OS\n",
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
      bool ok = gpu_errors == 0 && spot_errors == 0;
      std::printf("  allocated %s | resident(VRAM) %s | paged/non-local %s\n", fmt_bytes(alloc_total).c_str(),
                  fmt_bytes(resident_total).c_str(), fmt_bytes(paged_total).c_str());
      std::printf("  host: commit charge %+.2f GiB (backing-store reservation), working set %+.2f GiB, "
                  "available RAM %+.2f GiB\n",
                  (double(commit1) - double(commit0)) / GiB, (double(ws1) - double(ws0)) / GiB,
                  (double(avail1) - double(avail0)) / GiB);
      std::printf("  GPU verify errors %llu, host spot-check errors %llu over %s  ->  %s\n",
                  (unsigned long long)gpu_errors, (unsigned long long)spot_errors, fmt_bytes(spot_bytes).c_str(),
                  ok ? "DATA CORRECT" : "DATA CORRUPT");
      std::printf("  times: alloc %.2fs, fill+verify %.2fs, verify2 %.2fs, spot %.2fs\n", t_alloc, t_fill_verify,
                  t_verify2, t_spot);

      run["status"] = ok ? (all_vram ? "pass" : "pass_data_but_not_all_vram") : "fail";
      run["logical_base"] = base;
      Json mem = Json::object();
      mem["physical_aggregate_bytes"] = physical_total;
      mem["virtual_accessible_bytes"] = st.virtual_bytes;
      mem["allocated_bytes"] = alloc_total;
      mem["resident_vram_bytes"] = resident_total;
      mem["replicated_bytes"] = 0;
      mem["paged_to_ram_bytes"] = paged_total;
      mem["resident_exceeds_primary_physical_vram"] = resident_total > gp[0]->dedicated_vram();
      mem["process_commit_delta_bytes"] = (long long)(int64_t(commit1) - int64_t(commit0));
      mem["process_working_set_delta_bytes"] = (long long)(int64_t(ws1) - int64_t(ws0));
      mem["system_available_ram_delta_bytes"] = (long long)(int64_t(avail1) - int64_t(avail0));
      mem["exceeds_primary_physical_vram"] = alloc_total > gp[0]->dedicated_vram();
      run["memory"] = mem;
      run["per_gpu"] = per;
      run["gpu_verify_errors"] = gpu_errors;
      run["host_spot_check_errors"] = spot_errors;
      run["host_spot_check_bytes"] = spot_bytes;
      run["time_alloc_s"] = t_alloc;
      run["time_fill_verify_s"] = t_fill_verify;
      run["time_verify2_s"] = t_verify2;
      run["time_spot_s"] = t_spot;
      runs.push(run);
      space.release();
      // Wait until the OS has actually reclaimed the freed video memory, so
      // the next run starts from the idle budget (frees are deferred).
      for (int w = 0; w < 200; ++w) {
        bool back = true;
        for (size_t g = 0; g < gp.size(); ++g)
          if (gp[g]->memory_info().local_usage > idle[g].local_usage + 64 * MiB) back = false;
        if (back) break;
        Sleep(50);
      }
      // Automatic capacity calibration: for "max", shrink the limit of any GPU
      // whose pages were demoted and retry until everything stays in VRAM.
      if (sz == "max" && paged_total > 0 && attempt < 4) {
        max_effective = 0;
        for (size_t g = 0; g < gp.size(); ++g) {
          if (demoted[g]) limits[g] -= std::min(limits[g], align_up(demoted[g], 256 * MiB) + 256 * MiB);
          max_effective += limits[g];
        }
        std::printf("  -> recalibrating: new max effective %s\n", fmt_bytes(max_effective).c_str());
        ++attempt;
        --si;
      }
    }
    report["policy"] = policy == Placement::FillInOrder ? "fill" : policy == Placement::Proportional ? "prop" : "interleave";
    report["runs"] = runs;
    CreateDirectoryW(L"bench", nullptr);
    CreateDirectoryW(L"bench\\results", nullptr);
    report.save(out);
    std::printf("\nSaved %s\n", out.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vyr_vram: %s\n", e.what());
    return 1;
  }
  return 0;
}
