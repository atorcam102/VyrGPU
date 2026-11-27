#include "core/logical_space.h"

#include <algorithm>
#include <cstring>

namespace vyr {

LogicalSpace::LogicalSpace(std::vector<Gpu*> gpus, uint64_t page_bytes)
    : gpus_(std::move(gpus)), page_bytes_(align_up(page_bytes, 64 * KiB)), used_(gpus_.size(), 0) {}

uint64_t LogicalSpace::allocate(uint64_t size, Placement policy, const std::vector<uint64_t>& limit) {
  const uint64_t base = end_;
  uint64_t remaining = align_up(size, 64 * KiB);
  size_t rr = 0;
  double total_limit = 0;
  for (size_t g = 0; g < gpus_.size(); ++g) total_limit += double(limit[g]);
  std::vector<uint64_t> placed_now(gpus_.size(), 0);
  const uint64_t requested = remaining;

  while (remaining > 0) {
    uint64_t sz = std::min(page_bytes_, remaining);
    int target = -1;
    auto fits = [&](size_t g) { return used_[g] + sz <= limit[g]; };
    switch (policy) {
      case Placement::FillInOrder:
        for (size_t g = 0; g < gpus_.size() && target < 0; ++g)
          if (fits(g)) target = int(g);
        break;
      case Placement::Interleave:
        for (size_t k = 0; k < gpus_.size() && target < 0; ++k) {
          size_t g = (rr + k) % gpus_.size();
          if (fits(g)) { target = int(g); rr = g + 1; }
        }
        break;
      case Placement::Proportional: {
        double best = 1e30;
        for (size_t g = 0; g < gpus_.size(); ++g) {
          if (!fits(g)) continue;
          double share = total_limit > 0 ? double(limit[g]) / total_limit : 1.0;
          double deficit = double(placed_now[g] + sz) / (share * double(requested));
          if (deficit < best) { best = deficit; target = int(g); }
        }
        break;
      }
    }
    if (target < 0) fail("LogicalSpace::allocate: request does not fit in the per-GPU limits");
    Page p;
    p.logical = end_;
    p.size = sz;
    p.gpu = target;
    HRESULT hr = S_OK;
    p.res = gpus_[target]->create_buffer(sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                         D3D12_RESOURCE_STATE_COMMON, &hr);
    if (FAILED(hr)) fail("LogicalSpace::allocate: CreateCommittedResource failed on gpu" + std::to_string(target) +
                         " (" + hr_to_string(hr) + ") after " + fmt_bytes(used_[target]));
    wchar_t name[64];
    swprintf_s(name, L"vyr.page[%zu]", pages_.size());
    p.res->SetName(name);
    used_[target] += sz;
    placed_now[target] += sz;
    pages_.push_back(std::move(p));
    end_ += sz;
    remaining -= sz;
  }
  return base;
}

void LogicalSpace::for_each_segment(uint64_t addr, uint64_t size, const std::function<void(const Segment&)>& fn) const {
  // Pages are contiguous and sorted by logical address: binary search start.
  auto it = std::upper_bound(pages_.begin(), pages_.end(), addr,
                             [](uint64_t a, const Page& p) { return a < p.logical; });
  if (it == pages_.begin()) fail("for_each_segment: address before space");
  size_t idx = size_t(it - pages_.begin()) - 1;
  uint64_t cur = addr, end = addr + size;
  while (cur < end) {
    if (idx >= pages_.size()) fail("for_each_segment: range beyond space");
    const Page& p = pages_[idx];
    uint64_t off = cur - p.logical;
    uint64_t len = std::min(p.size - off, end - cur);
    fn(Segment{cur, len, p.gpu, p.res.Get(), off, idx});
    cur += len;
    ++idx;
  }
}

void LogicalSpace::write(uint64_t addr, const void* src, uint64_t size) {
  const uint64_t stage = 64 * MiB;
  for_each_segment(addr, size, [&](const Segment& s) {
    Gpu& g = *gpus_[s.gpu];
    auto up = g.create_buffer(std::min(stage, s.length), D3D12_HEAP_TYPE_UPLOAD);
    CmdContext ctx(g.device(), g.copy());
    for (uint64_t done = 0; done < s.length;) {
      uint64_t n = std::min(stage, s.length - done);
      void* m = nullptr;
      VYR_CHECK(up->Map(0, nullptr, &m));
      std::memcpy(m, static_cast<const uint8_t*>(src) + (s.logical - addr) + done, n);
      up->Unmap(0, nullptr);
      ctx.begin();
      ctx->CopyBufferRegion(s.res, s.offset + done, up.Get(), 0, n);
      ctx.submit_and_wait();
      done += n;
    }
  });
}

void LogicalSpace::read(uint64_t addr, void* dst, uint64_t size) {
  const uint64_t stage = 64 * MiB;
  for_each_segment(addr, size, [&](const Segment& s) {
    Gpu& g = *gpus_[s.gpu];
    auto rb = g.create_buffer(std::min(stage, s.length), D3D12_HEAP_TYPE_READBACK);
    CmdContext ctx(g.device(), g.copy());
    for (uint64_t done = 0; done < s.length;) {
      uint64_t n = std::min(stage, s.length - done);
      ctx.begin();
      ctx->CopyBufferRegion(rb.Get(), 0, s.res, s.offset + done, n);
      ctx.submit_and_wait();
      void* m = nullptr;
      D3D12_RANGE r{0, n};
      VYR_CHECK(rb->Map(0, &r, &m));
      std::memcpy(static_cast<uint8_t*>(dst) + (s.logical - addr) + done, m, n);
      D3D12_RANGE w{0, 0};
      rb->Unmap(0, &w);
      done += n;
    }
  });
}

void LogicalSpace::replicate(size_t idx, int gpu, CrossAdapterChannel& ch) {
  Page& p = pages_.at(idx);
  auto r = gpus_[gpu]->create_buffer(p.size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  ch.copy(p.res.Get(), 0, r.Get(), 0, p.size);
  p.replicas.emplace_back(gpu, r);
}

SpaceStats LogicalSpace::stats() const {
  SpaceStats s;
  s.virtual_bytes = end_;
  s.allocated_per_gpu.assign(gpus_.size(), 0);
  s.replicated_per_gpu.assign(gpus_.size(), 0);
  for (auto& p : pages_) {
    s.allocated_per_gpu[p.gpu] += p.size;
    for (auto& r : p.replicas) s.replicated_per_gpu[r.first] += p.size;
  }
  return s;
}

void LogicalSpace::release() {
  pages_.clear();
  std::fill(used_.begin(), used_.end(), 0);
  end_ = 0;
}

}  // namespace vyr
