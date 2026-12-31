// VyrGPU - transfer engine and topology / bandwidth probing.
//
// Every transfer path between memory pools is measured, then summarised by a
// linear cost model t(bytes) = latency + bytes / bandwidth that the scheduler
// uses to place resources and work. Nothing here assumes a specific link
// width: the model is rebuilt from measurements on every machine.
#pragma once

#include "core/gpu.h"
#include "core/json.h"

namespace vyr {

struct LinkModel {
  double latency_s = 0;     // fixed cost per transfer (submission + DMA setup + sync)
  double bandwidth = 0;     // bytes/s for large transfers
  double cost(uint64_t bytes) const { return bandwidth > 0 ? latency_s + double(bytes) / bandwidth : 1e30; }
  Json to_json() const;
  static LinkModel from_json(const Json& j);
};

struct TransferSample {
  uint64_t bytes;
  double seconds;
};

// Fits latency/bandwidth on samples (least squares on t = a + b * bytes).
LinkModel fit_link(const std::vector<TransferSample>& s);

// Cross-adapter staging channel from GPU `src` to GPU `dst` using a D3D12
// cross-adapter shared heap (resides in system memory) and shared fences.
// Transfers are chunked and pipelined: while `dst` drains slot k, `src`
// fills slot k+1, so both PCIe links work concurrently.
class CrossAdapterChannel {
 public:
  CrossAdapterChannel(Gpu& src, Gpu& dst, uint64_t slot_bytes = 32 * MiB, uint32_t slots = 3);
  CrossAdapterChannel(const CrossAdapterChannel&) = delete;
  CrossAdapterChannel& operator=(const CrossAdapterChannel&) = delete;
  bool connects(const Gpu& src, const Gpu& dst) const { return &src == &src_ && &dst == &dst_; }

  // Copies `bytes` from src_buf (on src GPU, COMMON/COPY_SOURCE state, buffer)
  // to dst_buf (on dst GPU, COMMON/COPY_DEST). Blocking. Returns seconds.
  double copy(ID3D12Resource* src_buf, uint64_t src_off, ID3D12Resource* dst_buf, uint64_t dst_off, uint64_t bytes);

  uint64_t slot_bytes() const { return slot_bytes_; }

 private:
  Gpu& src_;
  Gpu& dst_;
  uint64_t slot_bytes_;
  uint32_t slots_;
  ComPtr<ID3D12Heap> heap_src_, heap_dst_;
  std::vector<ComPtr<ID3D12Resource>> slot_src_, slot_dst_;
  ComPtr<ID3D12Fence> ready_src_, ready_dst_;  // same fence opened on both devices
  ComPtr<ID3D12Fence> free_src_, free_dst_;
  uint64_t completed_ = 0;
  bool failed_ = false;
  ComPtr<ID3D12CommandAllocator> alloc_src_, alloc_dst_;
  std::mutex mu_;
};

struct GpuLinkProfile {
  int gpu = 0;
  LinkModel h2d, d2h, local_copy;
  std::vector<TransferSample> h2d_samples, d2h_samples;
  double local_read_bw = 0;  // on-GPU read bandwidth (verify kernel)
  int64_t upload_heap_local_delta = 0;  // >0: driver placed UPLOAD heap in VRAM (BAR)
  double upload_heap_copy_bw = 0;
  // Concurrent H2D (copy queue) + D2H (direct queue) speed-up over running
  // them back to back: 2.0 = ideal full duplex, 1.0 = fully serialised.
  double duplex_factor = 1.0;
};

struct PairProfile {
  int src = 0, dst = 0;
  LinkModel cross_adapter;  // pipelined GPU->sysmem->GPU via shared heap
  LinkModel cpu_staged;     // readback -> CPU memcpy -> upload
  std::vector<TransferSample> cross_samples, cpu_samples;
};

struct TopologyProfile {
  std::vector<GpuLinkProfile> gpus;
  std::vector<PairProfile> pairs;
  Json to_json(const std::vector<std::unique_ptr<Gpu>>& gpus_info) const;
  static TopologyProfile from_json(const Json& j);
  const PairProfile* pair(int s, int d) const;
};

// Runs every probe. quick=true uses fewer sizes / repetitions.
TopologyProfile probe_topology(std::vector<std::unique_ptr<Gpu>>& gpus, bool quick, Json* details);

}  // namespace vyr
