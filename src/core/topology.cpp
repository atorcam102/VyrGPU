#include "core/topology.h"

#include "core/compute.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vyr {

Json LinkModel::to_json() const {
  Json j = Json::object();
  j["latency_us"] = latency_s * 1e6;
  j["bandwidth_GBps"] = bandwidth / 1e9;
  return j;
}

LinkModel LinkModel::from_json(const Json& j) {
  LinkModel m;
  m.latency_s = j.nonnegative("latency_us") * 1e-6;
  m.bandwidth = j.nonnegative("bandwidth_GBps") * 1e9;
  if (!std::isfinite(m.bandwidth) || m.bandwidth <= 0) fail("Invalid link bandwidth");
  return m;
}

LinkModel fit_link(const std::vector<TransferSample>& s) {
  LinkModel m;
  if (s.empty()) fail("Missing transfer samples");
  for (const auto& sample : s)
    if (!sample.bytes || !std::isfinite(sample.seconds) || sample.seconds <= 0) fail("Invalid transfer sample");
  // Latency: smallest transfer time. Bandwidth: slope between the largest
  // transfers (robust against the non-linear region of small sizes).
  auto by_size = s;
  std::sort(by_size.begin(), by_size.end(), [](auto& a, auto& b) { return a.bytes < b.bytes; });
  m.latency_s = by_size.front().seconds;
  const auto& big = by_size.back();
  m.bandwidth = big.seconds > m.latency_s ? double(big.bytes) / (big.seconds - m.latency_s) : double(big.bytes) / big.seconds;
  if (by_size.size() >= 2) {
    const auto& mid = by_size[by_size.size() - 2];
    if (big.seconds > mid.seconds && big.bytes > mid.bytes)
      m.bandwidth = double(big.bytes - mid.bytes) / (big.seconds - mid.seconds);
  }
  if (!std::isfinite(m.bandwidth) || m.bandwidth <= 0) fail("Invalid fitted bandwidth");
  return m;
}

// ---------------------------------------------------------------------------
CrossAdapterChannel::CrossAdapterChannel(Gpu& src, Gpu& dst, uint64_t slot_bytes, uint32_t slots)
    : src_(src), dst_(dst), slot_bytes_(align_up(slot_bytes, 64 * KiB)), slots_(slots) {
  D3D12_HEAP_DESC hd{};
  hd.SizeInBytes = slot_bytes_ * slots_;
  hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
  hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
  hd.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER;
  VYR_CHECK(src.device()->CreateHeap(&hd, IID_PPV_ARGS(&heap_src_)));
  HANDLE h = nullptr;
  VYR_CHECK(src.device()->CreateSharedHandle(heap_src_.Get(), nullptr, GENERIC_ALL, nullptr, &h));
  HRESULT hr = dst.device()->OpenSharedHandle(h, IID_PPV_ARGS(&heap_dst_));
  CloseHandle(h);
  VYR_CHECK(hr);

  auto rd = buffer_desc(slot_bytes_, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
  for (uint32_t i = 0; i < slots_; ++i) {
    ComPtr<ID3D12Resource> a, b;
    VYR_CHECK(src.device()->CreatePlacedResource(heap_src_.Get(), i * slot_bytes_, &rd, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, IID_PPV_ARGS(&a)));
    VYR_CHECK(dst.device()->CreatePlacedResource(heap_dst_.Get(), i * slot_bytes_, &rd, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, IID_PPV_ARGS(&b)));
    slot_src_.push_back(a);
    slot_dst_.push_back(b);
  }

  auto share_fence = [&](ComPtr<ID3D12Fence>& on_src, ComPtr<ID3D12Fence>& on_dst) {
    VYR_CHECK(src.device()->CreateFence(0, D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER,
                                        IID_PPV_ARGS(&on_src)));
    HANDLE fh = nullptr;
    VYR_CHECK(src.device()->CreateSharedHandle(on_src.Get(), nullptr, GENERIC_ALL, nullptr, &fh));
    HRESULT fhr = dst.device()->OpenSharedHandle(fh, IID_PPV_ARGS(&on_dst));
    CloseHandle(fh);
    VYR_CHECK(fhr);
  };
  share_fence(ready_src_, ready_dst_);
  share_fence(free_src_, free_dst_);
  VYR_CHECK(src.device()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&alloc_src_)));
  VYR_CHECK(dst.device()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&alloc_dst_)));
  event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
}

CrossAdapterChannel::~CrossAdapterChannel() {
  if (event_) CloseHandle(event_);
}

double CrossAdapterChannel::copy(ID3D12Resource* src_buf, uint64_t src_off, ID3D12Resource* dst_buf,
                                 uint64_t dst_off, uint64_t bytes) {
  const uint64_t n = (bytes + slot_bytes_ - 1) / slot_bytes_;
  VYR_CHECK(alloc_src_->Reset());
  VYR_CHECK(alloc_dst_->Reset());
  std::vector<ComPtr<ID3D12GraphicsCommandList>> ls(n), ld(n);
  for (uint64_t i = 0; i < n; ++i) {
    uint64_t off = i * slot_bytes_;
    uint64_t sz = std::min(slot_bytes_, bytes - off);
    uint32_t s = static_cast<uint32_t>(i % slots_);
    VYR_CHECK(src_.device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, alloc_src_.Get(), nullptr,
                                               IID_PPV_ARGS(&ls[i])));
    ls[i]->CopyBufferRegion(slot_src_[s].Get(), 0, src_buf, src_off + off, sz);
    VYR_CHECK(ls[i]->Close());
    VYR_CHECK(dst_.device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, alloc_dst_.Get(), nullptr,
                                               IID_PPV_ARGS(&ld[i])));
    ld[i]->CopyBufferRegion(dst_buf, dst_off + off, slot_dst_[s].Get(), 0, sz);
    VYR_CHECK(ld[i]->Close());
  }
  const uint64_t rb = ready_v_, fb = free_v_;
  auto* qs = src_.copy().get();
  auto* qd = dst_.copy().get();
  double t0 = now_sec();
  for (uint64_t i = 0; i < n; ++i) {
    if (i >= slots_) VYR_CHECK(qs->Wait(free_src_.Get(), fb + i - slots_ + 1));
    ID3D12CommandList* a[] = {ls[i].Get()};
    qs->ExecuteCommandLists(1, a);
    VYR_CHECK(qs->Signal(ready_src_.Get(), rb + i + 1));
    VYR_CHECK(qd->Wait(ready_dst_.Get(), rb + i + 1));
    ID3D12CommandList* b[] = {ld[i].Get()};
    qd->ExecuteCommandLists(1, b);
    VYR_CHECK(qd->Signal(free_dst_.Get(), fb + i + 1));
  }
  ready_v_ += n;
  free_v_ += n;
  VYR_CHECK(free_src_->SetEventOnCompletion(free_v_, event_));
  WaitForSingleObject(event_, INFINITE);
  return now_sec() - t0;
}

// ---------------------------------------------------------------------------
namespace {

double median(std::vector<double> v) {
  if (v.empty()) fail("Missing transfer timings");
  for (auto seconds : v)
    if (!std::isfinite(seconds) || seconds <= 0) fail("Invalid transfer timing");
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

double time_copy(Gpu& g, ID3D12Resource* dst, ID3D12Resource* src, uint64_t bytes, int reps) {
  CmdContext ctx(g.device(), g.copy());
  std::vector<double> t;
  for (int r = 0; r < reps; ++r) {
    ctx.begin();
    ctx->CopyBufferRegion(dst, 0, src, 0, bytes);
    double t0 = now_sec();
    ctx.submit_and_wait();
    t.push_back(now_sec() - t0);
  }
  return median(t);
}

// Fill each source with a distinct pattern. Only the verify dispatch is timed.
// Always read the mismatch counter before accepting a measurement.
double verify_buffer(Gpu& g, const ComputeKernels& k, ID3D12Resource* buffer, uint64_t bytes,
                     uint32_t seed, bool fill, const char* path) {
  constexpr uint64_t counter_bytes = D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT;
  auto zero = g.create_buffer(counter_bytes, D3D12_HEAP_TYPE_UPLOAD);
  auto result = g.create_buffer(counter_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto readback = g.create_buffer(counter_bytes, D3D12_HEAP_TYPE_READBACK);
  void* data = nullptr;
  D3D12_RANGE none{0, 0}, counters{0, counter_bytes};
  VYR_CHECK(zero->Map(0, &none, &data));
  std::memset(data, 0, counter_bytes);
  zero->Unmap(0, &counters);

  GpuTimer timer(g, g.direct(), 2);
  CmdContext ctx(g.device(), g.direct());
  ctx->CopyBufferRegion(result.Get(), 0, zero.Get(), 0, counter_bytes);
  auto to_uav = transition(result.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  ctx->ResourceBarrier(1, &to_uav);
  if (fill) {
    k.fill(ctx.list(), buffer->GetGPUVirtualAddress(), bytes / 4, 0, seed);
    auto barrier = uav_barrier();
    ctx->ResourceBarrier(1, &barrier);
  }
  timer.stamp(ctx.list(), 0);
  k.verify(ctx.list(), buffer->GetGPUVirtualAddress(), result->GetGPUVirtualAddress(), bytes / 4, 0, seed);
  timer.stamp(ctx.list(), 1);
  timer.resolve(ctx.list(), 2);
  auto to_copy = transition(result.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  ctx->ResourceBarrier(1, &to_copy);
  ctx->CopyBufferRegion(readback.Get(), 0, result.Get(), 0, counter_bytes);
  ctx.submit_and_wait();

  VYR_CHECK(readback->Map(0, &counters, &data));
  const uint32_t errors = *static_cast<const uint32_t*>(data);
  readback->Unmap(0, &none);
  if (errors)
    fail(std::string(path) + " verification on GPU" + std::to_string(g.index()) + " found " +
         std::to_string(errors) + " mismatched words");
  const double seconds = timer.seconds(0, 1);
  if (!std::isfinite(seconds) || seconds <= 0) fail("Invalid kernel timing");
  return seconds;
}

}  // namespace

TopologyProfile probe_topology(std::vector<std::unique_ptr<Gpu>>& gpus, bool quick, Json* details) {
  TopologyProfile prof;
  const uint64_t max_bytes = quick ? 64 * MiB : 256 * MiB;
  std::vector<uint64_t> sizes = {4 * KiB, 64 * KiB, 1 * MiB, 8 * MiB, 64 * MiB};
  if (!quick) sizes.push_back(256 * MiB);
  const int reps = quick ? 3 : 5;

  std::vector<ComPtr<ID3D12Resource>> dev_a(gpus.size()), dev_b(gpus.size());
  std::vector<std::unique_ptr<ComputeKernels>> kernels(gpus.size());
  for (auto& gp : gpus) {
    Gpu& g = *gp;
    GpuLinkProfile p;
    p.gpu = g.index();
    // True system-memory endpoints (see Gpu::create_sysmem_buffer).
    auto up = g.create_sysmem_buffer(max_bytes);
    auto rb = g.create_sysmem_buffer(max_bytes);
    dev_a[g.index()] = g.create_buffer(max_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    dev_b[g.index()] = g.create_buffer(max_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    {  // touch upload memory so first-use paging is not measured
      void* m = nullptr;
      VYR_CHECK(up->Map(0, nullptr, &m));
      std::memset(m, 0x5A, max_bytes);
      up->Unmap(0, nullptr);
    }
    for (uint64_t s : sizes) {
      double th = time_copy(g, dev_a[g.index()].Get(), up.Get(), s, reps);
      double td = time_copy(g, rb.Get(), dev_a[g.index()].Get(), s, reps);
      p.h2d_samples.push_back({s, th});
      p.d2h_samples.push_back({s, td});
      std::printf("  gpu%d  %10s  H2D %8.3f ms (%6.2f GB/s)   D2H %8.3f ms (%6.2f GB/s)\n", g.index(),
                  fmt_bytes(s).c_str(), th * 1e3, s / th / 1e9, td * 1e3, s / td / 1e9);
    }
    p.h2d = fit_link(p.h2d_samples);
    p.d2h = fit_link(p.d2h_samples);
    refresh_live_link(g.pci(), g.desc().VendorId);  // link is awake right after the transfers

    // Observation: where does the driver place an UPLOAD heap? Measure the
    // local-segment usage delta and the copy speed from it.
    {
      auto before = g.memory_info();
      auto uh = g.create_buffer(max_bytes, D3D12_HEAP_TYPE_UPLOAD);
      auto after = g.memory_info();
      void* m = nullptr;
      VYR_CHECK(uh->Map(0, nullptr, &m));
      std::memset(m, 0x3C, max_bytes);
      uh->Unmap(0, nullptr);
      double tu = time_copy(g, dev_a[g.index()].Get(), uh.Get(), max_bytes, reps);
      p.upload_heap_local_delta = int64_t(after.local_usage) - int64_t(before.local_usage);
      p.upload_heap_copy_bw = double(max_bytes) / tu;
      std::printf("  gpu%d  UPLOAD heap: local-segment delta %+lld MiB, copy %.1f GB/s\n", g.index(),
                  (long long)(p.upload_heap_local_delta / int64_t(MiB)), p.upload_heap_copy_bw / 1e9);
    }
    {  // Full-duplex factor: H2D on the copy queue concurrently with D2H on the direct queue.
      const uint64_t S = std::min<uint64_t>(max_bytes, 32 * MiB);
      double th = time_copy(g, dev_a[g.index()].Get(), up.Get(), S, reps);
      CmdContext cd(g.device(), g.direct());
      cd->CopyBufferRegion(rb.Get(), 0, dev_b[g.index()].Get(), 0, S);
      double t0 = now_sec();
      cd.submit_and_wait();
      double td = now_sec() - t0;
      if (!std::isfinite(td) || td <= 0) fail("Invalid duplex baseline");
      std::vector<double> tc;
      for (int r = 0; r < reps; ++r) {
        CmdContext a(g.device(), g.copy()), b(g.device(), g.direct());
        a->CopyBufferRegion(dev_a[g.index()].Get(), 0, up.Get(), 0, S);
        b->CopyBufferRegion(rb.Get(), 0, dev_b[g.index()].Get(), 0, S);
        double c0 = now_sec();
        uint64_t va = a.submit(), vb = b.submit();
        g.copy().wait_cpu(va);
        g.direct().wait_cpu(vb);
        tc.push_back(now_sec() - c0);
      }
      p.duplex_factor = (th + td) / median(tc);
      std::printf("  gpu%d  duplex factor %.2f (H2D||D2H vs serial)\n", g.index(), p.duplex_factor);
    }
    double tl = time_copy(g, dev_b[g.index()].Get(), dev_a[g.index()].Get(), max_bytes, reps);
    p.local_copy = {0, double(max_bytes) / tl};

    // On-GPU read bandwidth with the verify kernel (GPU timestamps).
    kernels[g.index()] = std::make_unique<ComputeKernels>(g);
    const double seconds = verify_buffer(g, *kernels[g.index()], dev_a[g.index()].Get(), max_bytes,
                                         g.index() + 1, true, "Local kernel");
    p.local_read_bw = double(max_bytes) / seconds;
    std::printf("  gpu%d  local copy %.1f GB/s, kernel read %.1f GB/s\n", g.index(), p.local_copy.bandwidth / 1e9,
                p.local_read_bw / 1e9);
    prof.gpus.push_back(p);
  }

  // Cross-adapter paths for every ordered pair.
  for (auto& sp : gpus)
    for (auto& dp : gpus) {
      if (sp == dp) continue;
      Gpu& s = *sp;
      Gpu& d = *dp;
      PairProfile pp;
      pp.src = s.index();
      pp.dst = d.index();
      CrossAdapterChannel ch(s, d, 16 * MiB, 3);
      for (uint64_t sz : sizes) {
        std::vector<double> t;
        for (int r = 0; r < reps; ++r)
          t.push_back(ch.copy(dev_a[s.index()].Get(), 0, dev_b[d.index()].Get(), 0, sz));
        pp.cross_samples.push_back({sz, median(t)});
      }
      pp.cross_adapter = fit_link(pp.cross_samples);
      verify_buffer(d, *kernels[d.index()], dev_b[d.index()].Get(), max_bytes, s.index() + 1, false, "Cross-adapter");

      // CPU staged: src D2H -> memcpy -> dst H2D.
      // Restore a different pattern so a missing transfer cannot inherit
      // a successful result from the cross-adapter path.
      CmdContext reset(d.device(), d.copy());
      reset->CopyBufferRegion(dev_b[d.index()].Get(), 0, dev_a[d.index()].Get(), 0, max_bytes);
      reset.submit_and_wait();
      auto rb = s.create_buffer(max_bytes, D3D12_HEAP_TYPE_READBACK);
      auto up = d.create_buffer(max_bytes, D3D12_HEAP_TYPE_UPLOAD);
      CmdContext cs(s.device(), s.copy()), cd(d.device(), d.copy());
      for (uint64_t sz : sizes) {
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
          cs.begin();
          cd.begin();
          double t0 = now_sec();
          cs->CopyBufferRegion(rb.Get(), 0, dev_a[s.index()].Get(), 0, sz);
          cs.submit_and_wait();
          void *pr = nullptr, *pu = nullptr;
          D3D12_RANGE rr{0, sz};
          VYR_CHECK(rb->Map(0, &rr, &pr));
          VYR_CHECK(up->Map(0, nullptr, &pu));
          std::memcpy(pu, pr, sz);
          up->Unmap(0, nullptr);
          D3D12_RANGE nr{0, 0};
          rb->Unmap(0, &nr);
          cd->CopyBufferRegion(dev_b[d.index()].Get(), 0, up.Get(), 0, sz);
          cd.submit_and_wait();
          t.push_back(now_sec() - t0);
        }
        pp.cpu_samples.push_back({sz, median(t)});
      }
      pp.cpu_staged = fit_link(pp.cpu_samples);
      verify_buffer(d, *kernels[d.index()], dev_b[d.index()].Get(), max_bytes, s.index() + 1, false, "CPU staged");
      for (size_t i = 0; i < sizes.size(); ++i)
        std::printf("  gpu%d->gpu%d %10s  cross-adapter %8.3f ms (%6.2f GB/s)   cpu-staged %8.3f ms (%6.2f GB/s)\n",
                    s.index(), d.index(), fmt_bytes(sizes[i]).c_str(), pp.cross_samples[i].seconds * 1e3,
                    sizes[i] / pp.cross_samples[i].seconds / 1e9, pp.cpu_samples[i].seconds * 1e3,
                    sizes[i] / pp.cpu_samples[i].seconds / 1e9);
      prof.pairs.push_back(pp);
    }
  if (details) {
    *details = prof.to_json(gpus);
    (*details)["timings"] = "MEASURED";
    (*details)["verification"] = "Local kernel and final buffers of each cross-adapter and CPU-staged series";
    (*details)["verified_bytes_per_buffer"] = max_bytes;
  }
  return prof;
}

// ---------------------------------------------------------------------------
static Json samples_json(const std::vector<TransferSample>& s) {
  Json a = Json::array();
  for (auto& x : s) {
    Json o = Json::object();
    o["bytes"] = x.bytes;
    o["ms"] = x.seconds * 1e3;
    o["GBps"] = double(x.bytes) / x.seconds / 1e9;
    a.push(o);
  }
  return a;
}

Json TopologyProfile::to_json(const std::vector<std::unique_ptr<Gpu>>& info) const {
  Json j = Json::object();
  Json ga = Json::array();
  for (auto& p : gpus) {
    Json o = Json::object();
    o["index"] = p.gpu;
    if (p.gpu < static_cast<int>(info.size())) {
      const Gpu& g = *info[p.gpu];
      o["name"] = g.name();
      o["dedicated_vram_bytes"] = g.dedicated_vram();
      const PciInfo& pci = g.pci();
      Json pj = Json::object();
      pj["valid"] = pci.valid;
      pj["bus"] = pci.bus;
      pj["device"] = pci.device;
      pj["function"] = pci.function;
      pj["gen_current"] = pci.gen_current;
      pj["gen_max"] = pci.gen_max;
      pj["width_current"] = pci.width_current;
      pj["width_max"] = pci.width_max;
      pj["theoretical_GBps_current"] = pci.theoretical_bw_current() / 1e9;
      pj["theoretical_GBps_max"] = pci.theoretical_bw_max() / 1e9;
      pj["instance_id"] = pci.instance_id;
      Json up = Json::array();
      for (auto& n : pci.upstream) up.push(n.description + " [" + n.instance_id + "]");
      pj["upstream"] = up;
      o["pcie"] = pj;
    }
    if (p.gpu < static_cast<int>(info.size())) {
      const PciInfo& pci = info[p.gpu]->pci();
      o["pcie"]["live_gen"] = pci.live_gen;
      o["pcie"]["live_width"] = pci.live_width;
      o["pcie"]["live_source"] = pci.live_source;
      o["pcie"]["theoretical_GBps_effective"] = pci.theoretical_bw_effective() / 1e9;
      double th = pci.theoretical_bw_effective();
      o["pcie"]["h2d_efficiency"] = th > 0 ? Json(p.h2d.bandwidth / th) : Json();
      o["pcie"]["d2h_efficiency"] = th > 0 ? Json(p.d2h.bandwidth / th) : Json();
    }
    o["upload_heap_local_delta_bytes"] = (long long)p.upload_heap_local_delta;
    o["upload_heap_copy_GBps"] = p.upload_heap_copy_bw / 1e9;
    o["h2d"] = p.h2d.to_json();
    o["d2h"] = p.d2h.to_json();
    o["local_copy_GBps"] = p.local_copy.bandwidth / 1e9;
    o["duplex_factor"] = p.duplex_factor;
    o["kernel_read_GBps"] = p.local_read_bw / 1e9;
    o["h2d_samples"] = samples_json(p.h2d_samples);
    o["d2h_samples"] = samples_json(p.d2h_samples);
    ga.push(o);
  }
  j["gpus"] = ga;
  Json pa = Json::array();
  for (auto& p : pairs) {
    Json o = Json::object();
    o["src"] = p.src;
    o["dst"] = p.dst;
    o["cross_adapter"] = p.cross_adapter.to_json();
    o["cpu_staged"] = p.cpu_staged.to_json();
    o["cross_samples"] = samples_json(p.cross_samples);
    o["cpu_samples"] = samples_json(p.cpu_samples);
    pa.push(o);
  }
  j["pairs"] = pa;
  return j;
}

TopologyProfile TopologyProfile::from_json(const Json& j) {
  auto samples = [](const Json& list) {
    std::vector<TransferSample> result;
    for (const auto& s : list.items()) {
      const auto bytes = s.count("bytes");
      const double seconds = s.nonnegative("ms") * 1e-3;
      if (!bytes || seconds <= 0) fail("Invalid transfer sample in topology");
      result.push_back({bytes, seconds});
    }
    return result;
  };

  TopologyProfile p;
  if (j["gpus"].items().empty()) fail("Missing GPUs in topology");
  for (const auto& g : j["gpus"].items()) {
    GpuLinkProfile gp;
    gp.gpu = int(g.count("index", INT_MAX));
    if (size_t(gp.gpu) != p.gpus.size()) fail("Topology GPUs must be in index order starting at zero");
    gp.h2d = LinkModel::from_json(g["h2d"]);
    gp.d2h = LinkModel::from_json(g["d2h"]);
    gp.local_copy.bandwidth = g["local_copy_GBps"].num() * 1e9;
    gp.local_read_bw = g["kernel_read_GBps"].num() * 1e9;
    gp.duplex_factor = g.nonnegative("duplex_factor");
    if (gp.duplex_factor <= 0) fail("Invalid GPU duplex factor");
    gp.h2d_samples = samples(g["h2d_samples"]);
    gp.d2h_samples = samples(g["d2h_samples"]);
    p.gpus.push_back(std::move(gp));
  }
  for (const auto& q : j["pairs"].items()) {
    PairProfile pp;
    pp.src = int(q.count("src", p.gpus.size() - 1));
    pp.dst = int(q.count("dst", p.gpus.size() - 1));
    if (pp.src == pp.dst || p.pair(pp.src, pp.dst)) fail("Invalid or duplicate GPU pair in topology");
    pp.cross_adapter = LinkModel::from_json(q["cross_adapter"]);
    if (q.has("cpu_staged")) pp.cpu_staged = LinkModel::from_json(q["cpu_staged"]);
    pp.cross_samples = samples(q["cross_samples"]);
    pp.cpu_samples = samples(q["cpu_samples"]);
    p.pairs.push_back(std::move(pp));
  }
  return p;
}

const PairProfile* TopologyProfile::pair(int s, int d) const {
  for (auto& p : pairs)
    if (p.src == s && p.dst == d) return &p;
  return nullptr;
}

}  // namespace vyr
