#include "core/logical_space.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

namespace vyr {

namespace {
constexpr uint64_t kAlignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
}  // namespace

LogicalSpace::LogicalSpace(std::vector<Gpu*> gpus, uint64_t page_bytes)
    : gpus_(std::move(gpus)), page_bytes_(align_up(page_bytes, kAlignment)), used_(gpus_.size(), 0) {
  if (!page_bytes_ || gpus_.empty()) fail("LogicalSpace: a page size and at least one GPU are required");
  for (size_t i = 0; i < gpus_.size(); ++i) {
    if (!gpus_[i]) fail("LogicalSpace: null GPU");
    for (size_t j = 0; j < i; ++j) {
      LUID a = gpus_[i]->luid(), b = gpus_[j]->luid();
      if (a.LowPart == b.LowPart && a.HighPart == b.HighPart) fail("LogicalSpace: duplicate adapter");
    }
  }
}

uint64_t LogicalSpace::allocate(uint64_t size, Placement policy, const std::vector<uint64_t>& limit) {
  if (limit.size() != gpus_.size()) fail("LogicalSpace::allocate: expected one limit per GPU");
  const uint64_t base = end_;
  uint64_t remaining = align_up(size, kAlignment);
  if (!remaining) return base;
  if (remaining > UINT64_MAX - base) fail("LogicalSpace::allocate: logical address overflow");

  // Subtract capacity from the request. The sum of the limits need not fit
  // in a uint64_t and each GPU's tail must fit at least one aligned block.
  uint64_t uncovered = remaining;
  std::vector<uint64_t> room(gpus_.size());
  for (size_t g = 0; g < gpus_.size(); ++g) {
    if (used_[g] > limit[g]) fail("LogicalSpace::allocate: limit below existing allocation");
    room[g] = (limit[g] - used_[g]) / kAlignment * kAlignment;
    uncovered -= std::min(uncovered, room[g]);
  }
  if (uncovered) fail("LogicalSpace::allocate: request does not fit in the per-GPU limits");

  // Hold all new resources locally until the last allocation and all host
  // allocations have succeeded. A retry sees the original base and budgets.
  std::vector<Page> pending;
  std::vector<uint64_t> next_used = used_, next_limits = limit;
  size_t rr = pages_.empty() ? 0 : (size_t(pages_.back().gpu) + 1) % gpus_.size();
  uint64_t cursor = base;
  while (remaining) {
    const uint64_t requested = std::min(page_bytes_, remaining);
    size_t target = gpus_.size();
    switch (policy) {
      case Placement::FillInOrder:
        for (size_t g = 0; g < gpus_.size(); ++g)
          if (room[g]) { target = g; break; }
        break;
      case Placement::Interleave:
        for (size_t k = 0; k < gpus_.size(); ++k) {
          size_t g = (rr + k) % gpus_.size();
          if (room[g]) { target = g; rr = g + 1; break; }
        }
        break;
      case Placement::Proportional: {
        const uint64_t sz = std::min(requested, *std::max_element(room.begin(), room.end()));
        double best = 2.0;
        for (size_t g = 0; g < gpus_.size(); ++g) {
          if (!sz || room[g] < sz) continue;
          // Previously committed pages and replicas also occupy the budget.
          const double fraction = double(next_used[g] + sz) / double(limit[g]);
          if (fraction < best) { best = fraction; target = g; }
        }
        break;
      }
    }
    if (target == gpus_.size()) fail("LogicalSpace::allocate: invalid placement");
    // Fill and interleave must respect the selected GPU even if only an
    // aligned tail fits there and a different member can fit a full page.
    const uint64_t sz = std::min(requested, room[target]);
    Page p;
    p.logical = cursor;
    p.size = sz;
    p.gpu = int(target);
    HRESULT hr = S_OK;
    p.res = gpus_[target]->create_buffer(sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                         D3D12_RESOURCE_STATE_COMMON, &hr);
    if (FAILED(hr)) {
      const auto message = "LogicalSpace::allocate: CreateCommittedResource failed on gpu" + std::to_string(target) +
                           " (" + hr_to_string(hr) + ") after " + fmt_bytes(next_used[target]);
      if (hr == E_OUTOFMEMORY) throw PageOutOfMemory(target, message);
      fail(message);
    }
    wchar_t name[64];
    swprintf_s(name, L"vyr.page[%zu]", pages_.size() + pending.size());
    VYR_CHECK(p.res->SetName(name));
    pending.push_back(std::move(p));
    next_used[target] += sz;
    room[target] -= sz;
    cursor += sz;
    remaining -= sz;
  }

  static_assert(std::is_nothrow_move_constructible_v<Page>);
  pages_.reserve(pages_.size() + pending.size());
  for (auto& p : pending) pages_.push_back(std::move(p));
  used_.swap(next_used);
  limits_.swap(next_limits);
  end_ = cursor;
  return base;
}

void LogicalSpace::for_each_segment(uint64_t addr, uint64_t size, const std::function<void(const Segment&)>& fn) const {
  // Validate the entire range before the first callback can modify a page.
  if (addr > end_ || size > end_ - addr) fail("for_each_segment: range beyond space");
  if (!size) return;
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
  if (size && !src) fail("LogicalSpace::write: null source");
  const uint64_t stage = 64 * MiB;
  for_each_segment(addr, size, [&](const Segment& s) {
    Gpu& g = *gpus_[s.gpu];
    auto up = g.create_buffer(std::min(stage, s.length), D3D12_HEAP_TYPE_UPLOAD);
    CmdContext ctx(g.device(), g.copy());
    // Drop replicas before submitting a write. Even a partially completed
    // transfer would make these pages unsafe for subsequent reads.
    Page& page = pages_[s.page_index];
    for (const auto& replica : page.replicas) used_[replica.first] -= page.size;
    page.replicas.clear();
    for (uint64_t done = 0; done < s.length;) {
      uint64_t n = std::min(stage, s.length - done);
      void* m = nullptr;
      D3D12_RANGE none{0, 0}, written{0, n};
      VYR_CHECK(up->Map(0, &none, &m));
      std::memcpy(m, static_cast<const uint8_t*>(src) + (s.logical - addr) + done, n);
      up->Unmap(0, &written);
      ctx.begin();
      ctx->CopyBufferRegion(s.res, s.offset + done, up.Get(), 0, n);
      ctx.submit_and_wait();
      done += n;
    }
  });
}

void LogicalSpace::read(uint64_t addr, void* dst, uint64_t size) {
  if (size && !dst) fail("LogicalSpace::read: null destination");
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
  if (idx >= pages_.size() || gpu < 0 || size_t(gpu) >= gpus_.size())
    fail("LogicalSpace::replicate: invalid page or GPU");
  Page& p = pages_[idx];
  if (gpu == p.gpu || !ch.connects(*gpus_[p.gpu], *gpus_[gpu]))
    fail("LogicalSpace::replicate: expected a channel from the owner to a different GPU");
  for (auto it = p.replicas.begin(); it != p.replicas.end(); ++it) {
    if (it->first != gpu) continue;
    try {
      ch.copy(p.res.Get(), 0, it->second.Get(), 0, p.size);
    } catch (...) {
      p.replicas.erase(it);
      used_[gpu] -= p.size;
      throw;
    }
    return;
  }
  if (p.size > limits_[gpu] - used_[gpu]) fail("LogicalSpace::replicate: insufficient destination capacity");
  auto r = gpus_[gpu]->create_buffer(p.size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  ch.copy(p.res.Get(), 0, r.Get(), 0, p.size);
  p.replicas.emplace_back(gpu, std::move(r));
  used_[gpu] += p.size;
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
  limits_.clear();
  std::fill(used_.begin(), used_.end(), 0);
  end_ = 0;
}

}  // namespace vyr
