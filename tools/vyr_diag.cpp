// vyr_diag - isolates per-GPU concurrency behaviour that the cost model needs:
//   * DMA from host memory imported with OpenExistingHeapFromAddress vs a
//     driver-allocated system memory heap,
//   * kernel time alone vs kernel time while a copy queue transfers,
//   * full-duplex PCIe: H2D (copy queue) concurrent with D2H (direct queue),
//   * clock ramp: kernel time cold vs after warm-up.
// Usage: vyr_diag [--gpu N] [--out path]
#include "core/compute.h"
#include "core/host_memory.h"
#include "core/json.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>

using namespace vyr;

static double elapsed(double start) {
  const double seconds = now_sec() - start;
  if (!std::isfinite(seconds) || seconds <= 0) fail("Invalid diagnostic duration");
  return seconds;
}

static double run_copy(Gpu& g, Queue& q, ID3D12Resource* dst, ID3D12Resource* src, uint64_t bytes) {
  CmdContext c(g.device(), q);
  c->CopyBufferRegion(dst, 0, src, 0, bytes);
  double t0 = now_sec();
  c.submit_and_wait();
  return elapsed(t0);
}

int main(int argc, char** argv) {
  int only = -1;
  std::string out = "bench/results/diag.json";
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (i + 1 >= argc || !*argv[i + 1]) fail("Missing value for " + a);
      if (a == "--gpu") {
        const std::string value = argv[++i];
        const char* end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, only);
        if (result.ec != std::errc{} || result.ptr != end || only < 0) fail("Invalid --gpu index");
      } else if (a == "--out") out = argv[++i];
      else fail("Unknown argument " + a);
    }
    auto gpus = enumerate_gpus();
    if (gpus.empty() || (only >= 0 && size_t(only) >= gpus.size())) fail("No matching discrete GPU");
    if (!ensure_gpus_idle(gpus, false)) return 2;
    std::vector<Gpu*> gp;
    for (auto& g : gpus) gp.push_back(g.get());
    const uint64_t B = 32 * MiB;
    HostSharedBuffer host(gp, B * 2);
    std::memset(host.data(), 0x11, B * 2);
    Json report = Json::array();
    for (auto* gptr : gp) {
      Gpu& g = *gptr;
      if (only >= 0 && g.index() != only) continue;
      Json j = Json::object();
      j["timings"] = "MEASURED";
      j["gpu"] = g.index();
      j["name"] = g.name();
      ComputeKernels k(g);
      auto sys = g.create_sysmem_buffer(B * 2);
      auto d0 = g.create_buffer(B, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      auto d1 = g.create_buffer(B, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      auto d2 = g.create_buffer(B, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      ID3D12Resource* hr = host.resource(g.index());

      // 1. DMA source comparison.
      run_copy(g, g.copy(), d0.Get(), hr, B);  // first touch
      double t_sh = run_copy(g, g.copy(), d0.Get(), hr, B);
      double t_sys = run_copy(g, g.copy(), d0.Get(), sys.Get(), B);
      double t_sh_d2h = run_copy(g, g.copy(), hr, d0.Get(), B);
      double t_sys_d2h = run_copy(g, g.copy(), sys.Get(), d0.Get(), B);
      std::printf("gpu%d %s\n  H2D %s: shared-host-heap %.2f GB/s, sysmem-heap %.2f GB/s | D2H shared %.2f, sysmem %.2f GB/s\n",
                  g.index(), g.name().c_str(), fmt_bytes(B).c_str(), B / t_sh / 1e9, B / t_sys / 1e9, B / t_sh_d2h / 1e9,
                  B / t_sys_d2h / 1e9);
      j["h2d_shared_heap_GBps"] = B / t_sh / 1e9;
      j["h2d_sysmem_heap_GBps"] = B / t_sys / 1e9;
      j["d2h_shared_heap_GBps"] = B / t_sh_d2h / 1e9;
      j["d2h_sysmem_heap_GBps"] = B / t_sys_d2h / 1e9;

      // 2. Duplex: H2D on copy queue concurrent with D2H on direct queue.
      {
        CmdContext a(g.device(), g.copy()), b(g.device(), g.direct());
        a->CopyBufferRegion(d0.Get(), 0, hr, 0, B);
        b->CopyBufferRegion(sys.Get(), 0, d1.Get(), 0, B);
        double t0 = now_sec();
        uint64_t va = a.submit();
        uint64_t vb = b.submit();
        g.copy().wait_cpu(va);
        g.direct().wait_cpu(vb);
        double t = elapsed(t0);
        double serial = t_sh + t_sys_d2h;
        std::printf("  duplex: H2D||D2H %.2f ms vs serial %.2f ms  -> overlap factor %.2f (2.0 = full duplex)\n",
                    t * 1e3, serial * 1e3, serial / t);
        j["duplex_concurrent_ms"] = t * 1e3;
        j["duplex_serial_ms"] = serial * 1e3;
        j["duplex_speedup"] = serial / t;
      }
      // 2b. Duplex with both ends in the imported host heap (as vyr_compute does),
      // and with the D2H on a second copy queue instead of the direct queue.
      {
        auto duplex = [&](Queue& qa, Queue& qb, ID3D12Resource* d2h_dst, uint64_t d2h_off) {
          CmdContext a(g.device(), qa), b(g.device(), qb);
          a->CopyBufferRegion(d0.Get(), 0, hr, 0, B);
          b->CopyBufferRegion(d2h_dst, d2h_off, d1.Get(), 0, B);
          double t0 = now_sec();
          uint64_t va = a.submit();
          uint64_t vb = b.submit();
          qa.wait_cpu(va);
          qb.wait_cpu(vb);
          return elapsed(t0);
        };
        Queue copy2(g.device(), D3D12_COMMAND_LIST_TYPE_COPY, L"vyr.copy2");
        double t_shared = duplex(g.copy(), g.direct(), hr, B);
        double t_2copy = duplex(g.copy(), copy2, sys.Get(), 0);
        double t_2copy_sh = duplex(g.copy(), copy2, hr, B);
        double serial = t_sh + t_sh_d2h;
        std::printf("  duplex shared/shared (copy+direct) %.2f ms, sys (copy+copy2) %.2f ms, shared (copy+copy2) %.2f ms; serial %.2f ms\n",
                    t_shared * 1e3, t_2copy * 1e3, t_2copy_sh * 1e3, serial * 1e3);
        j["duplex_shared_both_ms"] = t_shared * 1e3;
        j["duplex_two_copy_queues_ms"] = t_2copy * 1e3;
        j["duplex_two_copy_queues_shared_ms"] = t_2copy_sh * 1e3;
      }

      // 2c. Power-state wake-up: idle, then a burst. NVML link state is sampled
      // before the burst and right after it.
      {
        Json wj = Json::array();
        for (int idle_ms : {0, 100, 500, 2000}) {
          Sleep(idle_ms);
          PciInfo before = g.pci();
          refresh_live_link(before, g.desc().VendorId);
          const uint64_t S = 8 * MiB;
          double t1 = run_copy(g, g.copy(), d0.Get(), hr, S);
          double t2 = run_copy(g, g.copy(), d0.Get(), hr, S);
          double t3 = run_copy(g, g.copy(), d0.Get(), hr, S);
          PciInfo after = g.pci();
          refresh_live_link(after, g.desc().VendorId);
          auto live = [](const PciInfo& p) {
            if (!p.has_live_link()) return std::string("unknown");
            return "Gen" + std::to_string(p.live_gen) + " x" + std::to_string(p.live_width);
          };
          std::printf("  wake after %4d ms idle: link %s -> %s, 8 MiB H2D #1 %.2f ms, #2 %.2f ms, #3 %.2f ms\n",
                      idle_ms, live(before).c_str(), live(after).c_str(), t1 * 1e3, t2 * 1e3, t3 * 1e3);
          Json o = Json::object();
          o["idle_ms"] = idle_ms;
          o["gen_before"] = before.has_live_link() ? Json(before.live_gen) : Json();
          o["gen_after"] = after.has_live_link() ? Json(after.live_gen) : Json();
          o["first_ms"] = t1 * 1e3;
          o["second_ms"] = t2 * 1e3;
          o["third_ms"] = t3 * 1e3;
          wj.push(o);
        }
        j["wake"] = wj;
        // Ramp-up: after a long idle, how long until 8 MiB copies run at full speed?
        Sleep(3000);
        const uint64_t S = 8 * MiB;
        double warm_ref = 1e30;
        // Include the first cold transfer and the gaps between submissions.
        // The sum of copy durations alone undercounts wall-clock recovery.
        const double t0 = now_sec();
        struct Sample { double duration, completed; };
        std::vector<Sample> trace;
        do {
          double t = run_copy(g, g.copy(), d0.Get(), hr, S);
          trace.push_back({t, elapsed(t0)});
          warm_ref = std::min(warm_ref, t);
        } while (trace.back().completed < 3.0);
        const auto first = std::find_if(trace.begin(), trace.end(),
                                        [&](const Sample& s) { return s.duration <= warm_ref * 1.15; });
        std::printf("  ramp-up after 3 s idle: within 15%% of best copy after %.0f ms (%zu copies)\n",
                    first->completed * 1e3, size_t(first - trace.begin()) + 1);
        j["rampup_ms"] = first->completed * 1e3;
        // Keep-alive: does a tiny 64 KiB copy every 200 ms keep the link up?
        auto tiny = g.create_buffer(64 * KiB, D3D12_HEAP_TYPE_DEFAULT);
        double ka0 = now_sec();
        while (now_sec() - ka0 < 3.0) {
          run_copy(g, g.copy(), tiny.Get(), hr, 64 * KiB);
          Sleep(200);
        }
        double tk = run_copy(g, g.copy(), d0.Get(), hr, S);
        std::printf("  with 64 KiB keep-alive every 200 ms for 3 s: 8 MiB H2D %.2f ms\n", tk * 1e3);
        j["keepalive_200ms_8MiB_ms"] = tk * 1e3;
      }

      // 3. Kernel cold vs warm, alone vs with a concurrent copy.
      const uint64_t n = 2 * 1024 * 1024;
      const uint32_t iters = 1024;
      GpuTimer tm(g, g.compute(), 8);
      auto kernel_time = [&](bool with_copy) {
        CmdContext c(g.device(), g.compute());
        tm.stamp(c.list(), 0);
        k.hash_work(c.list(), d2->GetGPUVirtualAddress(), d1->GetGPUVirtualAddress(), n, 0, iters);
        tm.stamp(c.list(), 1);
        tm.resolve(c.list(), 2);
        CmdContext cc(g.device(), g.copy());
        cc->CopyBufferRegion(d0.Get(), 0, hr, 0, B);
        double t0 = now_sec();
        uint64_t vc = 0;
        if (with_copy) vc = cc.submit();
        uint64_t v = c.submit();
        g.compute().wait_cpu(v);
        double wall = elapsed(t0);
        if (with_copy) g.copy().wait_cpu(vc);
        return std::make_pair(tm.seconds(0, 1), wall);
      };
      auto cold = kernel_time(false);
      // warm-up ~300 ms
      double tw = now_sec();
      while (now_sec() - tw < 0.3) kernel_time(false);
      auto warm = kernel_time(false);
      auto conc = kernel_time(true);
      std::printf("  kernel (2M items x %u iters): cold %.2f ms, warm %.2f ms, warm+concurrent-copy %.2f ms (wall %.2f)\n",
                  iters, cold.first * 1e3, warm.first * 1e3, conc.first * 1e3, conc.second * 1e3);
      j["kernel_cold_ms"] = cold.first * 1e3;
      j["kernel_warm_ms"] = warm.first * 1e3;
      j["kernel_with_copy_ms"] = conc.first * 1e3;

      // 4. Compute queue vs copy queue parallelism: copy time while kernel runs.
      {
        CmdContext c(g.device(), g.compute());
        for (int r = 0; r < 4; ++r)
          k.hash_work(c.list(), d2->GetGPUVirtualAddress(), d1->GetGPUVirtualAddress(), n, 0, iters);
        CmdContext cc(g.device(), g.copy());
        cc->CopyBufferRegion(d0.Get(), 0, hr, 0, B);
        double t0 = now_sec();
        uint64_t v = c.submit();
        Sleep(1);
        double tc0 = now_sec();
        uint64_t vc = cc.submit();
        g.copy().wait_cpu(vc);
        double tcopy = elapsed(tc0);
        g.compute().wait_cpu(v);
        double tall = elapsed(t0);
        std::printf("  copy during kernel: %.2f ms (alone %.2f ms), total %.2f ms\n", tcopy * 1e3, t_sh * 1e3, tall * 1e3);
        j["copy_during_kernel_ms"] = tcopy * 1e3;
        j["copy_alone_ms"] = t_sh * 1e3;
      }
      report.push(j);
    }
    if (out == "bench/results/diag.json") std::filesystem::create_directories("bench/results");
    if (!report.save(out)) fail("Cannot write " + out);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vyr_diag: %s\n", e.what());
    return 1;
  }
  return 0;
}
