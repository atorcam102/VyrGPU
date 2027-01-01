// vyr_compute - aggregated processing across physical GPUs.
//
// Workloads (all results verified against CPU references):
//   resident_hash : compute bound, data generated and kept on the GPUs, only a
//                   checksum returns to the host (no bulk PCIe traffic).
//   host_hash_iN  : input in host memory, output back to host memory; N mix
//                   iterations per 4-byte element set the compute/transfer ratio.
//   host_axpy     : pure bandwidth (y = 3x + y), host in/out.
//   dag_stencil   : two dependent stages; stage B of chunk i needs stage A of
//                   chunk i+1 (cross-GPU transfer when owners differ).
//
// Strategies: single0, single1, equal, proportional (compute power), dynamic
// (shared chunk queue, work stealing), bandwidth_aware (cost model with
// measured link + kernel throughput), and for the DAG dependency_aware.
//
// Every timing is wall clock from "host data ready" to "all results in host
// memory", i.e. it includes every transfer, synchronisation and scheduling cost.
//
// Usage: vyr_compute [--reps 3] [--only name] [--topology path] [--out path]
#include "core/compute.h"
#include "core/host_memory.h"
#include "core/scheduler.h"
#include "core/topology.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>

using namespace vyr;

namespace {

enum class Kind { ResidentHash, HostHash, HostAxpy };

struct Workload {
  std::string name;
  Kind kind;
  uint64_t n;
  uint32_t iters;
  double in_bytes, out_bytes;
  uint64_t chunk = 0;  // items per chunk, chosen adaptively (see main)
};

constexpr int kSlots = 3;
constexpr uint64_t kChunk = 2 * 1024 * 1024;  // max items per chunk (8 MiB of uint32)

// ---------------------------------------------------------------------------
// Pipelined executor for one GPU: copy queue (H2D) -> compute queue (kernel)
// -> direct queue (D2H), ring of kSlots device buffers, GPU-side fences.
struct Worker {
  Gpu& g;
  ComputeKernels& k;
  ComPtr<ID3D12Resource> dev_in[kSlots], dev_out[kSlots], counter, zero, counter_rb;
  ComPtr<ID3D12CommandAllocator> a_copy[kSlots], a_comp[kSlots], a_out[kSlots];
  ComPtr<ID3D12GraphicsCommandList> l_copy[kSlots], l_comp[kSlots], l_out[kSlots];
  uint64_t slot_done[kSlots] = {};
  Queue* slot_q[kSlots] = {};
  int local = 0;
  // statistics
  double host_s = 0, wait_s = 0, finish_s = 0;
  uint64_t chunks = 0, items = 0;

  Worker(Gpu& gpu, ComputeKernels& kern) : g(gpu), k(kern) {
    auto* d = g.device();
    for (int s = 0; s < kSlots; ++s) {
      dev_in[s] = g.create_buffer(kChunk * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      dev_out[s] = g.create_buffer(kChunk * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      auto mk = [&](D3D12_COMMAND_LIST_TYPE t, ComPtr<ID3D12CommandAllocator>& a, ComPtr<ID3D12GraphicsCommandList>& l) {
        VYR_CHECK(d->CreateCommandAllocator(t, IID_PPV_ARGS(&a)));
        VYR_CHECK(d->CreateCommandList(0, t, a.Get(), nullptr, IID_PPV_ARGS(&l)));
        VYR_CHECK(l->Close());
      };
      mk(D3D12_COMMAND_LIST_TYPE_COPY, a_copy[s], l_copy[s]);
      mk(D3D12_COMMAND_LIST_TYPE_COMPUTE, a_comp[s], l_comp[s]);
      mk(D3D12_COMMAND_LIST_TYPE_DIRECT, a_out[s], l_out[s]);
    }
    counter = g.create_buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    zero = g.create_buffer(256, D3D12_HEAP_TYPE_UPLOAD);
    void* m = nullptr;
    VYR_CHECK(zero->Map(0, nullptr, &m));
    std::memset(m, 0, 256);
    zero->Unmap(0, nullptr);
    counter_rb = g.create_buffer(256, D3D12_HEAP_TYPE_READBACK);
  }

  void reset_stats() {
    host_s = wait_s = finish_s = 0;
    chunks = items = 0;
    local = 0;
    CmdContext c(g.device(), g.direct());
    c->CopyBufferRegion(counter.Get(), 0, zero.Get(), 0, 256);
    c.submit_and_wait();
  }

  static void exec(Queue& q, ID3D12GraphicsCommandList* l) {
    VYR_CHECK(l->Close());
    ID3D12CommandList* ls[] = {l};
    q.get()->ExecuteCommandLists(1, ls);
  }

  void process(const Workload& w, uint64_t c, HostSharedBuffer* in, HostSharedBuffer* out) {
    const int s = local++ % kSlots;
    double t0 = now_sec();
    if (slot_done[s]) slot_q[s]->wait_cpu(slot_done[s]);
    double t1 = now_sec();
    wait_s += t1 - t0;
    const uint64_t off = c * w.chunk;
    const uint64_t n = std::min<uint64_t>(w.chunk, w.n - off);
    VYR_CHECK(a_comp[s]->Reset());
    VYR_CHECK(l_comp[s]->Reset(a_comp[s].Get(), nullptr));
    if (w.kind == Kind::ResidentHash) {
      k.hash_work(l_comp[s].Get(), dev_out[s]->GetGPUVirtualAddress(), 0, n, off, w.iters);
      auto b = uav_barrier();
      l_comp[s]->ResourceBarrier(1, &b);
      k.reduce_sum(l_comp[s].Get(), dev_out[s]->GetGPUVirtualAddress(), counter->GetGPUVirtualAddress(), n);
      exec(g.compute(), l_comp[s].Get());
      slot_done[s] = g.compute().signal();
      slot_q[s] = &g.compute();
    } else {
      VYR_CHECK(a_copy[s]->Reset());
      VYR_CHECK(l_copy[s]->Reset(a_copy[s].Get(), nullptr));
      VYR_CHECK(a_out[s]->Reset());
      VYR_CHECK(l_out[s]->Reset(a_out[s].Get(), nullptr));
      // in: x (or hash input) at [0, n), out: y / result at the same offsets
      l_copy[s]->CopyBufferRegion(dev_in[s].Get(), 0, in->resource(g.index()), off * 4, n * 4);
      if (w.kind == Kind::HostAxpy)
        l_copy[s]->CopyBufferRegion(dev_out[s].Get(), 0, out->resource(g.index()), off * 4, n * 4);
      exec(g.copy(), l_copy[s].Get());
      uint64_t v1 = g.copy().signal();
      g.compute().wait_gpu(g.copy().fence(), v1);
      if (w.kind == Kind::HostHash)
        k.hash_work(l_comp[s].Get(), dev_out[s]->GetGPUVirtualAddress(), dev_in[s]->GetGPUVirtualAddress(), n, 0,
                    w.iters);
      else
        k.axpy(l_comp[s].Get(), dev_out[s]->GetGPUVirtualAddress(), dev_in[s]->GetGPUVirtualAddress(), n);
      exec(g.compute(), l_comp[s].Get());
      uint64_t v2 = g.compute().signal();
      g.direct().wait_gpu(g.compute().fence(), v2);
      l_out[s]->CopyBufferRegion(out->resource(g.index()), off * 4, dev_out[s].Get(), 0, n * 4);
      exec(g.direct(), l_out[s].Get());
      slot_done[s] = g.direct().signal();
      slot_q[s] = &g.direct();
    }
    host_s += now_sec() - t1;
    ++chunks;
    items += n;
  }

  void drain() {
    double t0 = now_sec();
    for (int s = 0; s < kSlots; ++s)
      if (slot_done[s]) slot_q[s]->wait_cpu(slot_done[s]);
    wait_s += now_sec() - t0;
  }

  uint32_t read_counter() {
    CmdContext c(g.device(), g.direct());
    c->CopyBufferRegion(counter_rb.Get(), 0, counter.Get(), 0, 256);
    c.submit_and_wait();
    uint32_t* m = nullptr;
    D3D12_RANGE r{0, 4};
    VYR_CHECK(counter_rb->Map(0, &r, reinterpret_cast<void**>(&m)));
    uint32_t v = m[0];
    D3D12_RANGE wr{0, 0};
    counter_rb->Unmap(0, &wr);
    return v;
  }
};

// Kernel-only throughput (items/s) for a workload on one GPU, GPU timestamps.
double calibrate_rate(Worker& wk, const Workload& w) {
  Gpu& g = wk.g;
  GpuTimer t(g, g.compute(), 8);
  double best = 1e30;
  for (int r = 0; r < 3; ++r) {
    CmdContext c(g.device(), g.compute());
    t.stamp(c.list(), 0);
    if (w.kind == Kind::HostAxpy)
      wk.k.axpy(c.list(), wk.dev_out[0]->GetGPUVirtualAddress(), wk.dev_in[0]->GetGPUVirtualAddress(), kChunk);
    else
      wk.k.hash_work(c.list(), wk.dev_out[0]->GetGPUVirtualAddress(),
                     w.kind == Kind::HostHash ? wk.dev_in[0]->GetGPUVirtualAddress() : 0, kChunk, 0, w.iters);
    t.stamp(c.list(), 1);
    t.resolve(c.list(), 2);
    c.submit_and_wait();
    best = std::min(best, t.seconds(0, 1));
  }
  const double rate = double(kChunk) / best;
  if (!std::isfinite(rate) || rate <= 0) fail("Invalid GPU calibration interval");
  return rate;
}

// Propagate worker failures to the tool instead of terminating inside a
// thread. Join existing workers during unwinding if another launch fails.
class Jobs {
 public:
  template <typename F>
  void start(F fn) {
    pending_.emplace_back([this, fn = std::move(fn)] {
      try {
        fn();
      } catch (...) {
        std::lock_guard lock(mutex_);
        if (!error_) error_ = std::current_exception();
      }
    });
  }
  void finish() {
    pending_.clear();
    if (error_) std::rethrow_exception(error_);
  }

 private:
  std::mutex mutex_;
  std::exception_ptr error_;
  std::vector<std::jthread> pending_;
};

// Power-state governor (benchmark form): GPU drivers drop PCIe link speed and
// clocks after ~1-2 s idle and need ~300 ms of sustained traffic to recover
// (measured by vyr_diag). Before a timed run every GPU is kept busy with DMA
// and kernels for `ms` milliseconds so the run measures the warm state.
void warm_up(std::vector<std::unique_ptr<Worker>>& workers, HostSharedBuffer& host, double ms) {
  Jobs jobs;
  for (auto& wp : workers)
    jobs.start([&, w = wp.get()] {
      Gpu& g = w->g;
      CmdContext c(g.device(), g.copy());
      CmdContext k(g.device(), g.compute());
      double t0 = now_sec();
      while (now_sec() - t0 < ms * 1e-3) {
        c.begin();
        c->CopyBufferRegion(w->dev_in[0].Get(), 0, host.resource(g.index()), 0, 4 * MiB);
        uint64_t v = c.submit();
        k.begin();
        w->k.hash_work(k.list(), w->dev_out[1]->GetGPUVirtualAddress(), 0, 1 << 20, 0, 64);
        k.submit_and_wait();
        g.copy().wait_cpu(v);
      }
    });
  jobs.finish();
}

// ---------------------------------------------------------------------------
// CPU references (multi-threaded).
template <typename F>
void parallel_for(uint64_t n, F fn) {
  unsigned nt = std::max(1u, std::thread::hardware_concurrency());
  Jobs jobs;
  for (unsigned t = 0; t < nt; ++t)
    jobs.start([&, t] {
      uint64_t a = n * t / nt, b = n * (t + 1) / nt;
      fn(a, b, t);
    });
  jobs.finish();
}

uint32_t cpu_resident_sum(uint64_t n, uint32_t iters) {
  std::vector<uint32_t> part(std::max(1u, std::thread::hardware_concurrency()), 0);
  parallel_for(n, [&](uint64_t a, uint64_t b, unsigned t) {
    uint32_t s = 0;
    for (uint64_t i = a; i < b; ++i) s += hash_work_ref(uint32_t(i), iters);
    part[t] = s;
  });
  uint32_t s = 0;
  for (auto p : part) s += p;
  return s;
}

struct RunSample {
  double wall;
  Json per_gpu;
  std::string detail;
  double transfer = 0;
};

const RunSample& record_median(const std::vector<RunSample>& samples, Json& run) {
  // The upper median is an actual repetition even for an even sample
  // count. Preserve execution order and keep its work distribution intact.
  std::vector<size_t> order(samples.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return samples[a].wall < samples[b].wall;
  });
  const size_t index = order.at(order.size() / 2);
  Json times = Json::array();
  for (const auto& sample : samples) times.push(sample.wall * 1e3);
  run["wall_ms_all"] = std::move(times);
  run["median_repetition"] = index + 1;
  run["wall_ms_median"] = samples[index].wall * 1e3;
  return samples[index];
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int reps = 3;
    bool cold = false, allow_busy = false, explicit_topology = false;
    std::string only, out = "bench/results/compute_aggregation.json", topology = "bench/results/topology.json";
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--cold") cold = true;
      else if (a == "--allow-busy") allow_busy = true;
      else if (i + 1 >= argc || !*argv[i + 1]) fail("Missing value for " + a);
      else if (a == "--reps") {
        const std::string value = argv[++i];
        const char* end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, reps);
        if (result.ec != std::errc{} || result.ptr != end || reps < 1) fail("--reps must be a positive integer");
      } else if (a == "--only") only = argv[++i];
      else if (a == "--out") out = argv[++i];
      else if (a == "--topology") {
        topology = argv[++i];
        explicit_topology = true;
      } else fail("Unknown argument " + a);
    }
    std::vector<Workload> wls = {
        {"resident_hash", Kind::ResidentHash, 64ull << 20, 256, 0, 0},
        {"host_hash_i64", Kind::HostHash, 32ull << 20, 64, 4, 4},
        {"host_hash_i1024", Kind::HostHash, 32ull << 20, 1024, 4, 4},
        {"host_hash_i8192", Kind::HostHash, 8ull << 20, 8192, 4, 4},
        {"host_axpy", Kind::HostAxpy, 64ull << 20, 0, 8, 4},
    };
    std::erase_if(wls, [&](const Workload& w) { return w.name.find(only) == std::string::npos; });
    const bool stencil = only == "dag_stencil" || only == "stencil";
    const bool full = stencil || std::string("dag_full").find(only) != std::string::npos;
    const bool halo = stencil || std::string("dag_halo").find(only) != std::string::npos;
    if (wls.empty() && !full && !halo) fail("No workloads matched --only");
    require_separate_output(out, topology);

    const double warm_ms = cold ? 0.0 : 400.0;
    bool verified = true;
    auto gpus = enumerate_gpus();
    if (gpus.size() < 2) fail("need at least two discrete GPUs");
    if (!ensure_gpus_idle(gpus, allow_busy)) return 2;
    std::vector<Gpu*> gp;
    for (auto& g : gpus) gp.push_back(g.get());
    std::vector<std::unique_ptr<ComputeKernels>> kern;
    std::vector<std::unique_ptr<Worker>> workers;
    for (auto* g : gp) {
      kern.push_back(std::make_unique<ComputeKernels>(*g));
      workers.push_back(std::make_unique<Worker>(*g, *kern.back()));
    }

    // Link models from the topology probe (fallback: 80% of theoretical PCIe).
    TopologyProfile topo;
    const bool have_topo = explicit_topology || std::filesystem::exists(topology);
    if (have_topo) {
      const auto profile = Json::load(topology);
      topo = TopologyProfile::from_json(profile);
      if (topo.gpus.size() != gp.size()) fail("Topology GPU count changed. Run vyr_probe again");
      for (size_t i = 0; i < gp.size(); ++i) {
        const auto& g = profile["gpus"][i];
        const auto& pc = g["pcie"];
        const auto& current = gp[i]->pci();
        if (g["name"].str() != gp[i]->name() ||
            (current.valid && pc["valid"].boolean() &&
             (current.bus != pc.count("bus") || current.device != pc.count("device") ||
              current.function != pc.count("function"))))
          fail("Topology adapter or PCI address changed. Run vyr_probe again");
      }
    }
    std::vector<LinkModel> h2d(gp.size()), d2h(gp.size());
    std::vector<double> duplex(gp.size(), 1.5);
    for (size_t i = 0; i < gp.size(); ++i) {
      if (have_topo) {
        h2d[i] = topo.gpus[i].h2d;
        d2h[i] = topo.gpus[i].d2h;
        duplex[i] = topo.gpus[i].duplex_factor;
      } else {
        double bw = gp[i]->pci().theoretical_bw_effective() * 0.8;
        if (!std::isfinite(bw) || bw <= 0) fail("Missing PCIe bandwidth. Run vyr_probe first");
        h2d[i] = d2h[i] = LinkModel{50e-6, bw};
      }
      std::printf("gpu%zu link model: H2D %.2f GB/s (+%.0f us), D2H %.2f GB/s (+%.0f us)%s\n", i,
                  h2d[i].bandwidth / 1e9, h2d[i].latency_s * 1e6, d2h[i].bandwidth / 1e9, d2h[i].latency_s * 1e6,
                  have_topo ? "" : " [estimated, run vyr_probe]");
    }

    Json report = Json::object();
    report["link_source"] = have_topo ? "MEASURED by vyr_probe" : "ESTIMATED at 80% of the PCIe link rate";
    report["model_tag"] = "ESTIMATED";
    report["timings"] = "MEASURED";
    Json names = Json::array();
    for (auto* g : gp) names.push(g->name());
    report["gpu_names"] = names;
    report["mode"] = cold ? "cold (skip per-run warm-up, calibration still uses warm GPUs)"
                          : "warm (400 ms sustained load before each timed run)";
    Json jw = Json::array();
    uint64_t max_host = 4 * MiB;  // warm_up also runs for DAG-only selections
    for (auto& w : wls) max_host = std::max(max_host, w.n * 4);
    HostSharedBuffer hin(gp, max_host), hout(gp, max_host);
    std::printf("Shared host buffers: 2 x %s imported into %zu devices (OpenExistingHeapFromAddress)\n",
                fmt_bytes(max_host).c_str(), gp.size());

    for (auto& w : wls) {
      // Adaptive granularity: ~64 chunks so the slowest device can receive a
      // share as small as ~1.5% without a large fill/drain penalty.
      w.chunk = std::clamp<uint64_t>(w.n / 64, 256 * 1024, kChunk);
      const uint64_t nchunks = (w.n + w.chunk - 1) / w.chunk;
      std::printf("\n=== %s  (n=%llu, iters=%u, %llu chunks of %llu) ===\n", w.name.c_str(), (unsigned long long)w.n,
                  w.iters, (unsigned long long)nchunks, (unsigned long long)w.chunk);
      // Host data.
      uint32_t* xin = hin.as<uint32_t>();
      uint32_t* yout = hout.as<uint32_t>();
      parallel_for(w.n, [&](uint64_t a, uint64_t b, unsigned) {
        for (uint64_t i = a; i < b; ++i) xin[i] = pattern_word(i, 0x1234);
      });
      uint32_t ref_sum = 0;
      if (w.kind == Kind::ResidentHash) {
        double t0 = now_sec();
        ref_sum = cpu_resident_sum(w.n, w.iters);
        std::printf("  CPU reference checksum 0x%08x (%.2fs)\n", ref_sum, now_sec() - t0);
      }

      // Calibration and cost model.
      std::vector<DeviceCost> cost(gp.size());
      warm_up(workers, hin, 400.0);  // calibration always measures the warm state
      for (size_t i = 0; i < gp.size(); ++i) {
        cost[i].rate = calibrate_rate(*workers[i], w);
        cost[i].duplex = duplex[i];
        cost[i].h2d = h2d[i];
        cost[i].d2h = d2h[i];
        cost[i].fixed_s = 0.3e-3;
        std::printf("  gpu%zu kernel throughput %.3f G items/s\n", i, cost[i].rate / 1e9);
      }
      WorkProfile prof{w.n, w.in_bytes, w.out_bytes, w.chunk};
      auto bw_dec = split_bandwidth_aware(cost, prof);
      std::printf("  bandwidth-aware decision: %s\n", bw_dec.reason.c_str());

      // dynamic: 0 = static shares, 1 = greedy work queue, 2 = guarded work queue
      struct Strategy { std::string name; std::vector<double> shares; int dynamic; };
      std::vector<Strategy> strategies = {
          {"single0", {1.0, 0.0}, 0},
          {"single1", {0.0, 1.0}, 0},
          {"equal", split_equal(gp.size()), 0},
          {"proportional", split_proportional(cost), 0},
          {"dynamic_greedy", {}, 1},
          {"dynamic_guarded", {}, 2},
          {"bandwidth_aware", bw_dec.shares, 0},
      };
      for (auto& st : strategies)
        if (st.dynamic == 0) st.shares.resize(gp.size(), 0.0);

      Json jwl = Json::object();
      jwl["name"] = w.name;
      jwl["items"] = w.n;
      jwl["iters"] = w.iters;
      jwl["in_bytes_per_item"] = w.in_bytes;
      jwl["out_bytes_per_item"] = w.out_bytes;
      jwl["chunk_items"] = w.chunk;
      Json jc = Json::array();
      for (size_t i = 0; i < gp.size(); ++i) {
        Json o = Json::object();
        o["gpu"] = int(i);
        o["kernel_items_per_s"] = cost[i].rate;
        o["h2d_GBps"] = cost[i].h2d.bandwidth / 1e9;
        o["d2h_GBps"] = cost[i].d2h.bandwidth / 1e9;
        o["per_item_cost_ns"] = per_item_cost(cost[i], prof) * 1e9;
        jc.push(o);
      }
      jwl["cost_model"] = jc;
      jwl["bandwidth_aware_reason"] = bw_dec.reason;
      Json jruns = Json::array();
      double single0_wall = 0;

      for (auto& st : strategies) {
        std::vector<RunSample> samples;
        bool all_ok = true;
        std::string detail, first_error;
        for (int r = 0; r < reps; ++r) {
          if (w.kind == Kind::HostAxpy)
            parallel_for(w.n, [&](uint64_t a, uint64_t b, unsigned) {
              for (uint64_t i = a; i < b; ++i) yout[i] = pattern_word(i, 0x9876);
            });
          else if (w.kind == Kind::HostHash)
            std::memset(yout, 0, w.n * 4);
          for (auto& wk : workers) wk->reset_stats();

          // Chunk ranges for static strategies.
          std::vector<std::pair<uint64_t, uint64_t>> ranges(gp.size());
          if (st.dynamic == 0) {
            uint64_t start = 0;
            double acc = 0;
            for (size_t i = 0; i < gp.size(); ++i) {
              acc += st.shares[i];
              uint64_t end = i + 1 == gp.size() ? nchunks : uint64_t(acc * double(nchunks) + 0.5);
              end = std::min(end, nchunks);
              ranges[i] = {start, std::max(start, end)};
              start = std::max(start, end);
            }
          }
          std::atomic<uint64_t> next{0};
          // Keep the fastest worker eligible. With three or more GPUs the
          // combined rate of the others can outvote every worker at the tail.
          std::vector<double> chunk_cost(gp.size());
          for (size_t i = 0; i < gp.size(); ++i)
            chunk_cost[i] = per_item_cost(cost[i], prof) * double(w.chunk) + cost[i].h2d.latency_s;
          auto fastest = std::min_element(chunk_cost.begin(), chunk_cost.end());
          const auto finisher = size_t(fastest - chunk_cost.begin());
          if (warm_ms > 0) warm_up(workers, hin, warm_ms);
          double t0 = now_sec();
          Jobs jobs;
          for (size_t i = 0; i < gp.size(); ++i) {
            if (st.dynamic == 0 && ranges[i].first == ranges[i].second) continue;
            jobs.start([&, i] {
              Worker& wk = *workers[i];
              if (st.dynamic == 1) {
                for (uint64_t c; (c = next.fetch_add(1)) < nchunks;) wk.process(w, c, &hin, &hout);
              } else if (st.dynamic == 2) {
                // Take a chunk only if this GPU would finish it before the other
                // GPUs could drain everything that is left (avoids slow tails).
                for (;;) {
                  uint64_t cur = next.load();
                  if (cur >= nchunks) break;
                  double others = 0;
                  for (size_t h = 0; h < gp.size(); ++h)
                    if (h != i) others += 1.0 / chunk_cost[h];
                  double drain_others = others > 0 ? double(nchunks - cur) / others : 1e30;
                  if (i != finisher && chunk_cost[i] > drain_others) break;
                  if (!next.compare_exchange_weak(cur, cur + 1)) continue;
                  wk.process(w, cur, &hin, &hout);
                }
              } else {
                for (uint64_t c = ranges[i].first; c < ranges[i].second; ++c) wk.process(w, c, &hin, &hout);
              }
              wk.drain();
              wk.finish_s = now_sec() - t0;
            });
          }
          jobs.finish();
          double wall = now_sec() - t0;
          uint64_t processed = 0, submitted = 0;
          for (const auto& wk : workers) {
            processed += wk->items;
            submitted += wk->chunks;
          }
          if (submitted != nchunks || processed != w.n) fail("Incomplete compute coverage for " + st.name);
          if (!std::isfinite(wall) || wall <= 0) fail("Invalid compute duration");

          // Verify.
          bool ok = true;
          if (w.kind == Kind::ResidentHash) {
            uint32_t sum = 0;
            for (auto& wk : workers) sum += wk->read_counter();
            ok = sum == ref_sum;
            char b[96];
            std::snprintf(b, sizeof(b), "checksum 0x%08x vs ref 0x%08x", sum, ref_sum);
            detail = b;
          } else if (w.kind == Kind::HostHash) {
            std::mt19937_64 rng(r + 1);
            uint64_t bad = 0;
            for (int s = 0; s < (1 << 20); ++s) {
              uint64_t i = rng() % w.n;
              if (yout[i] != hash_work_ref(xin[i], w.iters)) ++bad;
            }
            uint64_t zeros = 0;  // coverage: any chunk left unwritten shows as zeros
            for (uint64_t c = 0; c < nchunks; ++c)
              if (yout[c * w.chunk] == 0 && hash_work_ref(xin[c * w.chunk], w.iters) != 0) ++zeros;
            ok = bad == 0 && zeros == 0;
            detail = "1M random samples: " + std::to_string(bad) + " mismatches, unwritten chunks " + std::to_string(zeros);
          } else {
            std::atomic<uint64_t> bad{0};
            parallel_for(w.n, [&](uint64_t a, uint64_t b, unsigned) {
              uint64_t lb = 0;
              for (uint64_t i = a; i < b; ++i)
                if (yout[i] != xin[i] * 3u + pattern_word(i, 0x9876)) ++lb;
              bad += lb;
            });
            ok = bad == 0;
            detail = "full check: " + std::to_string(bad.load()) + " mismatches";
          }
          if (!ok) {
            std::fprintf(stderr, "%s/%s repetition %d failed: %s\n", w.name.c_str(), st.name.c_str(),
                         r + 1, detail.c_str());
            if (all_ok) first_error = detail;
          }
          all_ok = all_ok && ok;
          Json per_gpu = Json::array();
          for (size_t i = 0; i < gp.size(); ++i) {
            auto& wk = *workers[i];
            Json o = Json::object();
            o["gpu"] = int(i);
            o["chunks"] = wk.chunks;
            o["items"] = wk.items;
            o["finish_ms"] = wk.finish_s * 1e3;
            o["host_record_submit_ms"] = wk.host_s * 1e3;
            o["host_wait_ms"] = wk.wait_s * 1e3;
            per_gpu.push(std::move(o));
          }
          samples.push_back({wall, std::move(per_gpu), std::move(detail)});
        }
        Json jr = Json::object();
        jr["strategy"] = st.name;
        const auto& median = record_median(samples, jr);
        const double wall = median.wall;
        const auto& per_gpu = median.per_gpu;
        if (st.name == "single0") single0_wall = wall;
        std::vector<double> eff_shares(gp.size(), 0.0);
        for (size_t i = 0; i < gp.size(); ++i) eff_shares[i] = per_gpu[i]["items"].num() / double(w.n);
        double predicted = predict_makespan(cost, prof, eff_shares);
        std::printf("  %-16s %9.2f ms  speedup %5.2fx  shares [", st.name.c_str(), wall * 1e3,
                    single0_wall > 0 ? single0_wall / wall : 1.0);
        for (size_t i = 0; i < gp.size(); ++i) std::printf("%s%.2f", i ? " " : "", eff_shares[i]);
        std::printf("]  model %8.2f ms  %s  (%s)\n", predicted * 1e3, all_ok ? "OK" : "FAIL",
                    (all_ok ? median.detail : first_error).c_str());
        jr["speedup_vs_single0"] = single0_wall > 0 ? single0_wall / wall : 1.0;
        jr["model_predicted_ms"] = predicted * 1e3;
        jr["verified"] = all_ok;
        jr["verification"] = all_ok ? median.detail : first_error;
        verified &= all_ok;
        jr["per_gpu"] = per_gpu;
        jruns.push(jr);
      }
      jwl["runs"] = jruns;
      jw.push(jwl);
    }
    report["workloads"] = jw;

    // -----------------------------------------------------------------------
    // Dependency tests: dag_full (B[i] needs all of A[i+1]) and dag_halo
    // (B[i] needs only the first H items of A[i+1], a stencil halo).
    if (full || halo) {
      const uint32_t K = 32, itA = 256, itB = 256;
      const uint64_t C = kChunk;
      std::vector<uint32_t> A(K * C);
      parallel_for(K * C, [&](uint64_t a, uint64_t b, unsigned) {
        for (uint64_t i = a; i < b; ++i) A[i] = hash_work_ref(uint32_t(i), itA);
      });
      auto cpu_ref = [&](uint64_t H) {
        std::vector<uint32_t> part(std::max(1u, std::thread::hardware_concurrency()), 0);
        parallel_for(K * C, [&](uint64_t a, uint64_t b, unsigned t) {
          uint32_t s = 0;
          for (uint64_t i = a; i < b; ++i) {
            uint64_t chunk = i / C, j = i % C;
            uint32_t nb = j < H ? A[((chunk + 1) % K) * C + j] : A[i];
            s += hash_work_ref(A[i] ^ nb, itB);
          }
          part[t] = s;
        });
        uint32_t r = 0;
        for (auto p : part) r += p;
        return r;
      };

      std::vector<std::vector<ComPtr<ID3D12Resource>>> abuf(gp.size()), nbuf(gp.size());
      std::vector<ComPtr<ID3D12Resource>> bbuf(gp.size());
      for (size_t g = 0; g < gp.size(); ++g) {
        for (uint32_t i = 0; i < K; ++i) {
          abuf[g].push_back(gp[g]->create_buffer(C * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
          nbuf[g].push_back(gp[g]->create_buffer(C * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
        }
        bbuf[g] = gp[g]->create_buffer(C * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      }
      CrossAdapterChannel ch01(*gp[0], *gp[1], 8 * MiB, 3), ch10(*gp[1], *gp[0], 8 * MiB, 3);

      Workload wa{"a", Kind::ResidentHash, C, itA, 0, 0};
      std::vector<double> rate(gp.size());
      warm_up(workers, hin, 400.0);
      for (size_t g = 0; g < gp.size(); ++g) rate[g] = calibrate_rate(*workers[g], wa);
      const PairProfile* p01 = have_topo ? topo.pair(0, 1) : nullptr;
      const PairProfile* p10 = have_topo ? topo.pair(1, 0) : nullptr;
      LinkModel x01 = p01 ? p01->cross_adapter : LinkModel{150e-6, h2d[1].bandwidth};
      LinkModel x10 = p10 ? p10->cross_adapter : LinkModel{150e-6, d2h[1].bandwidth};
      Json jdag = Json::array();

      for (uint64_t H : {C, uint64_t(16 * 1024)}) {
        if (H == C ? !full : !halo) continue;
        const uint32_t ref = cpu_ref(H);
        const std::string dname = H == C ? "dag_full" : "dag_halo";
        std::printf("\n=== %s (K=%u chunks x %llu items, A/B %u iters, B[i] needs %s of A[i+1]) ===\n", dname.c_str(),
                    K, (unsigned long long)C, itA, fmt_bytes(H * 4).c_str());
        auto model = [&](const std::vector<int>& own) {
          std::vector<double> t(gp.size(), 0.0);
          for (uint32_t i = 0; i < K; ++i) t[own[i]] += double(C) * 2.0 / rate[own[i]];
          double xfer = 0;
          for (uint32_t i = 0; i < K; ++i) {
            int o = own[i], n = own[(i + 1) % K];
            if (o != n) xfer += (n == 0 ? x01 : x10).cost(H * 4);
          }
          return *std::max_element(t.begin(), t.end()) + xfer;
        };
        auto contiguous = [&](uint32_t m) {
          std::vector<int> own(K);
          for (uint32_t i = 0; i < K; ++i) own[i] = i < m ? 0 : 1;
          return own;
        };
        std::vector<std::pair<std::string, std::vector<int>>> plans;
        plans.push_back({"warmup(single0)", contiguous(K)});
        plans.push_back({"single0", contiguous(K)});
        {
          std::vector<int> own(K);
          for (uint32_t i = 0; i < K; ++i) own[i] = int(i % 2);
          plans.push_back({"interleaved", own});
        }
        uint32_t mprop = uint32_t(double(K) * rate[0] / (rate[0] + rate[1]) + 0.5);
        plans.push_back({"contiguous_proportional", contiguous(mprop)});
        {
          std::vector<int> best = contiguous(K);
          double bt = model(best);
          for (uint32_t m = 0; m <= K; ++m) {
            double t = model(contiguous(m));
            if (t < bt * 0.97) { bt = t; best = contiguous(m); }
          }
          plans.push_back({"dependency_aware", best});
        }
        Json jd = Json::object();
        jd["name"] = dname;
        jd["chunks"] = K;
        jd["items_per_chunk"] = C;
        jd["dependency_bytes"] = H * 4;
        jd["iters"] = itA;
        jd["cpu_reference"] = ref;
        Json jdr = Json::array();
        double base_wall = 0;
        const int dreps = std::max(reps, 5);
        for (auto& [pname, own] : plans) {
          std::vector<RunSample> samples;
          bool ok = true;
          uint32_t crossings = 0;
          for (uint32_t i = 0; i < K; ++i) crossings += own[i] != own[(i + 1) % K];
          for (int r = 0; r < dreps; ++r) {
            for (auto& wk : workers) wk->reset_stats();
            if (warm_ms > 0) warm_up(workers, hin, warm_ms);
            double t0 = now_sec();
            Jobs jobs;
            for (size_t g = 0; g < gp.size(); ++g)
              jobs.start([&, g] {
                CmdContext c(gp[g]->device(), gp[g]->compute());
                bool any = false;
                for (uint32_t i = 0; i < K; ++i)
                  if (own[i] == int(g)) {
                    kern[g]->hash_work(c.list(), abuf[g][i]->GetGPUVirtualAddress(), 0, C, i * C, itA);
                    any = true;
                  }
                if (any) c.submit_and_wait();
              });
            jobs.finish();
            double tx0 = now_sec();
            for (size_t dir = 0; dir < 2; ++dir)
              jobs.start([&, dir] {
                for (uint32_t i = 0; i < K; ++i) {
                  int o = own[i], n = own[(i + 1) % K];
                  if (o == n || n != int(dir)) continue;
                  CrossAdapterChannel& ch = n == 0 ? ch01 : ch10;
                  ch.copy(abuf[n][(i + 1) % K].Get(), 0, nbuf[o][i].Get(), 0, H * 4);
                }
              });
            jobs.finish();
            const double transfer = now_sec() - tx0;
            for (size_t g = 0; g < gp.size(); ++g)
              jobs.start([&, g] {
                CmdContext c(gp[g]->device(), gp[g]->direct());
                bool any = false;
                // Every local A can be read both as a neighbor and as the
                // second UAV of its own hash. Establish one known state
                // before iterating, including the wrap from K-1 to zero.
                for (uint32_t i = 0; i < K; ++i) {
                  if (own[i] != int(g)) continue;
                  auto src = transition(abuf[g][i].Get(), D3D12_RESOURCE_STATE_COMMON,
                                        D3D12_RESOURCE_STATE_COPY_SOURCE);
                  c->ResourceBarrier(1, &src);
                }
                for (uint32_t i = 0; i < K; ++i) {
                  if (own[i] != int(g)) continue;
                  any = true;
                  ID3D12Resource* nb = own[(i + 1) % K] == int(g) ? abuf[g][(i + 1) % K].Get() : nbuf[g][i].Get();
                  // Copy each destination byte once. Only the suffix is local.
                  if (H < C) c->CopyBufferRegion(bbuf[g].Get(), H * 4, abuf[g][i].Get(), H * 4, (C - H) * 4);
                  c->CopyBufferRegion(bbuf[g].Get(), 0, nb, 0, H * 4);
                  D3D12_RESOURCE_BARRIER b[2] = {
                      transition(bbuf[g].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                      transition(abuf[g][i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
                  c->ResourceBarrier(2, b);
                  kern[g]->hash_pair(c.list(), bbuf[g]->GetGPUVirtualAddress(), abuf[g][i]->GetGPUVirtualAddress(), C,
                                     itB);
                  auto u = uav_barrier();
                  c->ResourceBarrier(1, &u);
                  kern[g]->reduce_sum(c.list(), bbuf[g]->GetGPUVirtualAddress(),
                                      workers[g]->counter->GetGPUVirtualAddress(), C);
                  D3D12_RESOURCE_BARRIER back[2] = {
                      transition(bbuf[g].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                 D3D12_RESOURCE_STATE_COPY_DEST),
                      transition(abuf[g][i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                 D3D12_RESOURCE_STATE_COPY_SOURCE)};
                  c->ResourceBarrier(2, back);
                }
                if (any) c.submit_and_wait();
              });
            jobs.finish();
            const double wall = now_sec() - t0;
            if (!std::isfinite(wall) || wall <= 0) fail("Invalid DAG duration");
            samples.push_back({wall, {}, {}, transfer});
            uint32_t sum = 0;
            for (auto& wk : workers) sum += wk->read_counter();
            ok = ok && sum == ref;
          }
          if (pname.rfind("warmup", 0) == 0) {
            if (!ok) fail("DAG warm-up verification failed");
            continue;
          }
          Json o = Json::object();
          o["strategy"] = pname;
          const auto& median = record_median(samples, o);
          const double wall = median.wall;
          if (pname == "single0") base_wall = wall;
          verified &= ok;
          uint32_t on1 = 0;
          for (int gpu : own) on1 += gpu == 1;
          std::printf("  %-24s %9.2f ms  speedup %5.2fx  chunks gpu0/gpu1 %2u/%2u  crossings %2u (xfer %.1f ms)  model %.2f ms  %s\n",
                      pname.c_str(), wall * 1e3, base_wall / wall, K - on1, on1, crossings, median.transfer * 1e3,
                      model(own) * 1e3, ok ? "OK" : "FAIL");
          o["speedup_vs_single0"] = base_wall / wall;
          o["chunks_gpu0"] = K - on1;
          o["chunks_gpu1"] = on1;
          o["crossings"] = crossings;
          o["transfer_phase_ms"] = median.transfer * 1e3;
          o["model_ms"] = model(own) * 1e3;
          o["verified"] = ok;
          jdr.push(o);
        }
        jd["runs"] = jdr;
        jdag.push(jd);
      }
      report["dag"] = jdag;
    }

    CreateDirectoryW(L"bench", nullptr);
    CreateDirectoryW(L"bench\\results", nullptr);
    report["all_verified"] = verified;
    if (!report.save(out)) fail("Cannot write " + out);
    std::printf("\nSaved %s\n", out.c_str());
    if (!verified) return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vyr_compute: %s\n", e.what());
    return 1;
  }
  return 0;
}
