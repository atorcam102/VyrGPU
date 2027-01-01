#include "vdevice.h"

#include "vlist.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <iterator>
#include <memory>

namespace vyrl {

#define FOR_G for (int g = 0; g < n_; ++g)

static inline ID3D12Resource* R(ID3D12Resource* r, int g) { return r ? V_<VResource>(r)->r[g].Get() : nullptr; }

// ===========================================================================
// VResource
VResource::VResource(VDevice* d, const D3D12_RESOURCE_DESC& desc, const D3D12_HEAP_PROPERTIES& hp, D3D12_HEAP_FLAGS hf)
    : VChild(d), desc_(desc), heap_props_(hp), heap_flags_(hf) {}

HRESULT VResource::finish_init() {
  if (desc_.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) return S_OK;
  const int n = dev_->n();
  D3D12_HEAP_TYPE t = heap_props_.Type;
  bool cpu_write = t == D3D12_HEAP_TYPE_UPLOAD || t == D3D12_HEAP_TYPE_GPU_UPLOAD ||
                   (t == D3D12_HEAP_TYPE_CUSTOM && heap_props_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE);
  bool cpu_read = t == D3D12_HEAP_TYPE_READBACK ||
                  (t == D3D12_HEAP_TYPE_CUSTOM && heap_props_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
  // When the CPU always consumes GPU0, preserve native persistent mappings.
  if (t == D3D12_HEAP_TYPE_READBACK && (n == 1 || config().mode != Mode::AFR)) cpu_read = false;
  if (cpu_write || cpu_read) {
    shadow_size_ = static_cast<size_t>(desc_.Width);
    D3D12_RANGE none{0, 0};
    for (int g = 0; g < n; ++g) {
      HRESULT hr = r[g]->Map(0, cpu_write ? &none : nullptr, &mapped_[g]);
      if (FAILED(hr)) return hr;
      if (!mapped_[g]) return E_FAIL;
    }
    // Never fall back to GPU0's pointer when a shadow allocation fails.
    // The application would silently update only one of the buffers.
    DWORD flags = MEM_RESERVE | MEM_COMMIT | (cpu_write ? MEM_WRITE_WATCH : 0);
    shadow_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, shadow_size_, flags, PAGE_READWRITE));
    if (!shadow_) return E_OUTOFMEMORY;
    upload_ = cpu_write;
    readback_ = cpu_read;
  }
  for (int g = 0; g < n; ++g) va_[g] = r[g]->GetGPUVirtualAddress();
  try {
    dev_->register_va(this);
    if (upload_) dev_->register_upload(this);
  } catch (const std::bad_alloc&) {
    return E_OUTOFMEMORY;
  }
  return S_OK;
}

VResource::~VResource() {
  if (desc_.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) dev_->unregister_va(this);
  if (upload_) dev_->unregister_upload(this);
  for (int g = 0; g < dev_->n(); ++g)
    if (mapped_[g] && r[g]) r[g]->Unmap(0, nullptr);
  if (shadow_) VirtualFree(shadow_, 0, MEM_RELEASE);
}

void VResource::on_name() {
  ID3D12Resource* a[kMaxGpus];
  for (int g = 0; g < dev_->n(); ++g) a[g] = r[g].Get();
  name_all(name_, a, dev_->n());
}

HRESULT VResource::sync_upload(uint64_t& bytes) {
  // Unmap can race a submission on another thread. Keep the write-watch
  // reset and the resulting copies together so neither misses the upload.
  std::lock_guard lk(shadow_mu_);
  const size_t max_pages = shadow_size_ / 4096 + 2;
  static thread_local std::vector<void*> addrs;
  try {
    if (addrs.size() < max_pages) addrs.resize(max_pages);
  } catch (const std::bad_alloc&) {
    return E_OUTOFMEMORY;
  }
  ULONG_PTR count = max_pages;
  DWORD gran = 4096;
  if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, shadow_, shadow_size_, addrs.data(), &count, &gran) != 0) return E_FAIL;
  for (ULONG_PTR i = 0; i < count;) {
    // Coalesce contiguous dirty pages into a single copy.
    uint8_t* start = static_cast<uint8_t*>(addrs[i]);
    uint8_t* end = start + gran;
    ULONG_PTR j = i + 1;
    while (j < count && static_cast<uint8_t*>(addrs[j]) == end) { end += gran; ++j; }
    size_t off = size_t(start - shadow_);
    size_t len = std::min<size_t>(size_t(end - start), shadow_size_ - off);
    for (int g = 0; g < dev_->n(); ++g)
      if (mapped_[g]) std::memcpy(static_cast<uint8_t*>(mapped_[g]) + off, start, len);
    bytes += len;
    i = j;
  }
  return S_OK;
}

bool VResource::WriteRange::fits(UINT64 capacity) const {
  if (!rows || !slices || offset > capacity || bytes > capacity - offset) return false;
  UINT64 room = capacity - offset - bytes;
  if (rows > 1) {
    if (row_pitch < bytes || row_pitch > room / (rows - 1)) return false;
    room -= row_pitch * (rows - 1);
  }
  return slices == 1 || (slice_pitch >= (rows - 1) * row_pitch + bytes && slice_pitch <= room / (slices - 1));
}

HRESULT VResource::mark_readback(const WriteRange& range, int gpu) try {
  if (!range.fits(shadow_size_)) return E_INVALIDARG;
  if (!range.bytes) return S_OK;
  std::lock_guard lk(shadow_mu_);
  auto& owners = readback_owners_;
  auto assign = [&](UINT64 start, UINT64 end) {
    auto first = owners.lower_bound(start);
    auto last = owners.upper_bound(end);
    const int left = first == owners.begin() ? 0 : std::prev(first)->second;
    const int right = last == owners.begin() ? 0 : std::prev(last)->second;
    if (first == last && left == gpu) return;
    // Install both ends before removing interior changes. An overwritten
    // subrange must restore the previous owner immediately after its end.
    const bool keep_end = end < shadow_size_ && right != gpu;
    if (keep_end) owners.try_emplace(end, right);
    if (left != gpu) owners.insert_or_assign(start, gpu);
    owners.erase(left == gpu ? owners.lower_bound(start) : owners.upper_bound(start),
                 keep_end ? owners.lower_bound(end) : owners.upper_bound(end));
  };
  for (UINT z = 0; z < range.slices; ++z) {
    const UINT64 start = range.offset + z * range.slice_pitch;
    if (range.rows == 1 || range.row_pitch == range.bytes) {
      assign(start, start + range.rows * range.bytes);
    } else {
      for (UINT y = 0; y < range.rows; ++y) {
        const UINT64 row = start + y * range.row_pitch;
        assign(row, row + range.bytes);
      }
    }
  }
  return S_OK;
} catch (const std::bad_alloc&) {
  return E_OUTOFMEMORY;
}

HRESULT VResource::Map(UINT sub, const D3D12_RANGE* read, void** data) {
  if (!shadow_) {
    // Textures, default heaps and native single-source readbacks.
    return r[0]->Map(sub, read, data);
  }
  if (data) *data = nullptr;
  if (sub != 0) return E_INVALIDARG;
  if (readback_ && (!read || read->End > read->Begin)) {
    std::lock_guard lk(shadow_mu_);
    size_t b = read ? read->Begin : 0;
    const size_t end = read ? read->End : shadow_size_;
    if (end > shadow_size_) return E_INVALIDARG;
    auto it = readback_owners_.upper_bound(b);
    int gpu = it == readback_owners_.begin() ? 0 : std::prev(it)->second;
    while (b < end) {
      const size_t e = it == readback_owners_.end() ? end : std::min<size_t>(it->first, end);
      std::memcpy(shadow_ + b, static_cast<uint8_t*>(mapped_[gpu]) + b, e - b);
      b = e;
      if (b < end) gpu = (it++)->second;
    }
  }
  if (data) *data = shadow_;
  return S_OK;
}

void VResource::Unmap(UINT sub, const D3D12_RANGE* written) {
  if (!shadow_) { r[0]->Unmap(sub, written); return; }
  if (upload_) {
    uint64_t bytes = 0;
    if (FAILED(sync_upload(bytes))) VLOG("upload sync failed on unmap, will retry before submission");
    stats().upload_sync_bytes += bytes;
  }
}

HRESULT VResource::WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) {
  VLOG("WriteToSubresource not supported by the VyrGPU prototype");
  return E_NOTIMPL;
}
HRESULT VResource::ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) {
  VLOG("ReadFromSubresource not supported by the VyrGPU prototype");
  return E_NOTIMPL;
}
HRESULT VResource::GetHeapProperties(D3D12_HEAP_PROPERTIES* p, D3D12_HEAP_FLAGS* f) {
  if (swapchain_buffer_) return r[0]->GetHeapProperties(p, f);
  if (p) *p = heap_props_;
  if (f) *f = heap_flags_;
  return S_OK;
}

// ===========================================================================
VDescHeap::~VDescHeap() { dev_->unregister_heap(this); }

HRESULT VAllocator::Reset() {
  HRESULT hr = S_OK;
  for (int g = 0; g < dev_->n(); ++g) {
    HRESULT h = a[g]->Reset();
    if (FAILED(h)) hr = h;
  }
  return hr;
}

// ===========================================================================
// VFence
UINT64 VFence::GetCompletedValue() {
  UINT64 v = UINT64_MAX;
  for (int g = 0; g < dev_->n(); ++g) {
    UINT64 member = f[g]->GetCompletedValue();
    if (member == UINT64_MAX) return UINT64_MAX;  // device removal on any member
    v = std::min(v, member);
  }
  return v;
}

HRESULT VFence::SetEventOnCompletion(UINT64 v, HANDLE e) {
  if (dev_->n() == 1) return f[0]->SetEventOnCompletion(v, e);
  if (!e) {
    for (int g = 0; g < dev_->n(); ++g) {
      HRESULT hr = f[g]->SetEventOnCompletion(v, nullptr);
      if (FAILED(hr)) return hr;
    }
    return S_OK;
  }
  ID3D12Fence* self = this;
  return dev_->SetEventOnMultipleFenceCompletion(&self, &v, 1, D3D12_MULTIPLE_FENCE_WAIT_FLAG_ALL, e);
}

HRESULT VFence::Signal(UINT64 v) {
  HRESULT hr = S_OK;
  for (int g = 0; g < dev_->n(); ++g) {
    HRESULT h = f[g]->Signal(v);
    if (FAILED(h)) hr = h;
  }
  return hr;
}

// ===========================================================================
// VQueue
VQueue::VQueue(VDevice* d, const D3D12_COMMAND_QUEUE_DESC& desc) : VChild(d), desc_(desc) {}

void VQueue::on_name() {
  ID3D12CommandQueue* a[kMaxGpus];
  for (int g = 0; g < dev_->n(); ++g) a[g] = q[g].Get();
  name_all(name_, a, dev_->n());
}

HRESULT VQueue::enable_presentation() {
  std::lock_guard<std::mutex> lk(mu);
  if (present_q) return S_OK;
  if (desc_.Type != D3D12_COMMAND_LIST_TYPE_DIRECT) return DXGI_ERROR_INVALID_CALL;
  char v[8] = {};
  bool separate = !(GetEnvironmentVariableA("VYR_PRESENTQ", v, sizeof(v)) && v[0] == '0');
  separate_present = separate;
  if (separate) {
    D3D12_COMMAND_QUEUE_DESC pd{};
    pd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    pd.Priority = desc_.Priority;
    ComPtr<ID3D12CommandQueue> pq;
    HRESULT hr = dev_->d(0)->CreateCommandQueue(&pd, IID_PPV_ARGS(&pq));
    if (FAILED(hr)) return hr;
    hr = dev_->d(0)->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&progress));
    if (FAILED(hr)) return hr;
    if (FAILED(pq->SetName(L"VyrGPU present queue [gpu0]"))) VLOG("could not name present queue");
    present_q = std::move(pq);
  } else {
    present_q = q[0];  // swap chain owned by the application's GPU0 queue
  }
  if (config().mode == Mode::AFR && config().afr_auto) {
    bool ok = true;
    for (int g = 0; g < dev_->n() && ok; ++g) {
      FrameTimer& t = timer[g];
      ID3D12Device* d = dev_->d(g);
      D3D12_QUERY_HEAP_DESC qh{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kTimerRing * 2, 0};
      ok = SUCCEEDED(d->CreateQueryHeap(&qh, IID_PPV_ARGS(&t.heap)));
      D3D12_HEAP_PROPERTIES hp{};
      hp.Type = D3D12_HEAP_TYPE_READBACK;
      D3D12_RESOURCE_DESC rd{};
      rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
      rd.Width = kTimerRing * 2 * sizeof(UINT64);
      rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
      rd.SampleDesc.Count = 1;
      rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
      ok = ok && SUCCEEDED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                      nullptr, IID_PPV_ARGS(&t.rb)));
      ok = ok && SUCCEEDED(t.rb->Map(0, nullptr, reinterpret_cast<void**>(&t.rbp))) && t.rbp;
      for (int i = 0; ok && i < kTimerRing * 2; ++i) {
        ok = SUCCEEDED(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&t.alloc[i]))) &&
             SUCCEEDED(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, t.alloc[i].Get(), nullptr,
                                            IID_PPV_ARGS(&t.list[i])));
        if (ok) ok = SUCCEEDED(t.list[i]->Close());
      }
      ok = ok && SUCCEEDED(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&t.fence)));
      UINT64 f = 0;
      ok = ok && SUCCEEDED(q[g]->GetTimestampFrequency(&f)) && f != 0;
      t.freq = double(f);
    }
    timers_ready = ok;
    if (!ok) VLOG("frame timers unavailable: adaptive AFR will have no timing samples from this queue");
  }
  VLOG("presentation enabled: %s GPU0 queue", separate ? "dedicated" : "application");
  return S_OK;
}

HRESULT VQueue::order_present() {
  if (!separate_present) return S_OK;
  HRESULT hr = q[0]->Signal(progress.Get(), ++progress_v);
  if (FAILED(hr)) return hr;
  return present_q->Wait(progress.Get(), progress_v);
}

void VQueue::timer_begin(int g) {
  if (!timers_ready || !dev_->presented_once() || !config().afr_auto || !dev_->timing_wanted()) return;
  FrameTimer& t = timer[g];
  if (t.open_slot >= 0) return;  // frame already stamped on this GPU
  int s = int(t.next % kTimerRing);
  if (t.slot_pending[s]) return;  // ring full: skip timing this frame rather than block
  if (FAILED(t.alloc[2 * s]->Reset()) || FAILED(t.list[2 * s]->Reset(t.alloc[2 * s].Get(), nullptr))) {
    timers_ready = false;
    return;
  }
  t.list[2 * s]->EndQuery(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * s);
  if (FAILED(t.list[2 * s]->Close())) {
    timers_ready = false;
    return;
  }
  ID3D12CommandList* l[] = {t.list[2 * s].Get()};
  q[g]->ExecuteCommandLists(1, l);
  t.open_slot = s;
  ++t.next;
}

void VQueue::timer_end(int g) {
  if (!timers_ready) return;
  FrameTimer& t = timer[g];
  int s = t.open_slot;
  if (s < 0) return;
  ID3D12GraphicsCommandList* l = t.list[2 * s + 1].Get();
  if (FAILED(t.alloc[2 * s + 1]->Reset()) || FAILED(l->Reset(t.alloc[2 * s + 1].Get(), nullptr))) {
    timers_ready = false;
    return;
  }
  l->EndQuery(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * s + 1);
  l->ResolveQueryData(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * s, 2, t.rb.Get(), 2 * s * sizeof(UINT64));
  if (FAILED(l->Close())) {
    timers_ready = false;
    return;
  }
  ID3D12CommandList* ls[] = {l};
  q[g]->ExecuteCommandLists(1, ls);
  if (FAILED(q[g]->Signal(t.fence.Get(), ++t.fence_v))) {
    timers_ready = false;
    return;
  }
  t.slot_fence[s] = t.fence_v;
  t.slot_pending[s] = true;
  t.open_slot = -1;
}

void VQueue::timer_poll() {
  if (!timers_ready) return;
  for (int g = 0; g < dev_->n(); ++g) {
    FrameTimer& t = timer[g];
    UINT64 done = t.fence->GetCompletedValue();
    if (done == UINT64_MAX) {
      timers_ready = false;
      return;
    }
    for (int s = 0; s < kTimerRing; ++s) {
      if (!t.slot_pending[s] || t.slot_fence[s] > done) continue;
      UINT64 a = t.rbp[2 * s], b = t.rbp[2 * s + 1];
      if (b > a && t.freq > 0) dev_->report_frame_cost(g, double(b - a) / t.freq);
      t.slot_pending[s] = false;
    }
  }
}

void VQueue::ExecuteCommandLists(UINT n, ID3D12CommandList* const* lists) {
  // A concurrent Signal or Wait must not split a single logical submission
  // between the executing GPU and the replay on another device.
  std::lock_guard lk(mu);
  if (FAILED(submission_error) || !n) return;
  ID3D12CommandList* inline_lists[64];
  std::unique_ptr<ID3D12CommandList*[]> large;
  if (n > std::size(inline_lists)) {
    // Preserve the application's batch boundary. Splitting it into multiple
    // calls would change resource decay and execution ordering.
    large.reset(new (std::nothrow) ID3D12CommandList*[n]);
    if (!large) {
      submission_error = E_OUTOFMEMORY;
      VLOG("could not translate a batch of %u command lists", n);
      return;
    }
  }
  ID3D12CommandList** physical = large ? large.get() : inline_lists;
  submission_error = dev_->sync_uploads();
  if (FAILED(submission_error)) {
    VLOG("upload synchronization failed: 0x%08lx", (unsigned long)submission_error);
    return;
  }
  uint32_t mask = dev_->targets();
  const int frame_gpu = std::countr_zero(mask);
  int writer = frame_gpu;
  bool data_only = true, copies = false, queries = false, replay = false;
  for (UINT i = 0; i < n; ++i) {
    auto* list = static_cast<VList*>(lists[i]);
    data_only &= !list->gpu_work_;
    copies |= list->has_copy_;
    queries |= !list->queries_.empty();
    replay |= !list->replay_[0].empty();
  }
  // An isolated readback in AFR still belongs to the GPU that rendered
  // this frame, even when the copy commands themselves run on every GPU.
  const bool afr = config().mode == Mode::AFR;
  if (queries) {
    // Never broadcast a resolve to heaps where the query was not issued.
    submission_error = dev_->route_queries(n, lists, data_only && !copies && !replay, mask);
    if (FAILED(submission_error)) {
      VLOG("cannot resolve this query batch on a common GPU: 0x%08lx", (unsigned long)submission_error);
      return;
    }
    writer = std::countr_zero(mask);
  } else if (afr && data_only && mask != dev_->all_gpus()) {
    mask = dev_->all_gpus();
    stats().broadcast_data_lists += n;
  }
  for (UINT i = 0; i < n; ++i) {
    auto* list = static_cast<VList*>(lists[i]);
    for (const auto& write : list->readback_writes) {
      submission_error = write.resource->mark_readback(write.range, writer);
      if (FAILED(submission_error)) return;
    }
    for (auto va : list->immediate_writes) {
      submission_error = dev_->mark_address_writer(va, writer);
      if (FAILED(submission_error)) return;
    }
  }
  for (int g = 0; g < dev_->n(); ++g) {
    if (!(mask & (1u << g))) continue;
    if (afr && present_q && g == frame_gpu) timer_begin(g);
    for (UINT i = 0; i < n; ++i) physical[i] = static_cast<VList*>(lists[i])->l[g].Get();
    q[g]->ExecuteCommandLists(n, physical);
    stats().lists_on[g] += n;
  }
  if (afr && copies && mask != dev_->all_gpus()) {
    for (int g = 0; g < dev_->n(); ++g) {
      if (mask & (1u << g)) continue;
      submission_error = replay_data(g, n, lists);
      if (FAILED(submission_error)) {
        VLOG("AFR replay failed on GPU%d: 0x%08lx", g, (unsigned long)submission_error);
        return;
      }
    }
  }
}

// Runs under mu on each GPU that did not execute the original submission.
// Recycle a slot only after its physical queue has finished consuming it.
HRESULT VQueue::replay_data(int g, UINT n, ID3D12CommandList* const* lists) {
  size_t ops = 0;
  for (UINT i = 0; i < n; ++i) ops += static_cast<VList*>(lists[i])->replay_[g].size();
  if (!ops) return S_OK;
  ID3D12Device* d = dev_->d(g);
  HRESULT hr;
  if (!replay_fence[g]) {
    hr = d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&replay_fence[g]));
    if (FAILED(hr)) return hr;
  }
  auto& pool = replay_pool[g];
  const UINT64 done = replay_fence[g]->GetCompletedValue();
  if (done == UINT64_MAX) return DXGI_ERROR_DEVICE_REMOVED;
  size_t slot = pool.size();
  for (size_t i = 0; i < pool.size(); ++i)
    if (pool[i].done_at <= done) {
      slot = i;
      break;
    }
  if (slot == pool.size() && pool.size() >= 64) {
    slot = 0;
    for (size_t i = 1; i < pool.size(); ++i)
      if (pool[i].done_at < pool[slot].done_at) slot = i;
    hr = replay_fence[g]->SetEventOnCompletion(pool[slot].done_at, nullptr);
    if (FAILED(hr)) return hr;
  }
  if (slot == pool.size()) {
    ReplaySlot s;
    hr = d->CreateCommandAllocator(desc_.Type, IID_PPV_ARGS(&s.alloc));
    if (FAILED(hr)) return hr;
    hr = d->CreateCommandList(0, desc_.Type, s.alloc.Get(), nullptr, IID_PPV_ARGS(&s.list));
    if (FAILED(hr)) return hr;
    try {
      pool.push_back(std::move(s));
    } catch (const std::bad_alloc&) {
      return E_OUTOFMEMORY;
    }
  } else {
    hr = pool[slot].alloc->Reset();
    if (FAILED(hr)) return hr;
    hr = pool[slot].list->Reset(pool[slot].alloc.Get(), nullptr);
    if (FAILED(hr)) return hr;
  }
  ReplaySlot& s = pool[slot];
  for (UINT i = 0; i < n; ++i) {
    for (auto& op : static_cast<VList*>(lists[i])->replay_[g]) {
      hr = op(s.list.Get());
      if (FAILED(hr)) return hr;
    }
  }
  hr = s.list->Close();
  if (FAILED(hr)) return hr;
  ID3D12CommandList* cl = s.list.Get();
  q[g]->ExecuteCommandLists(1, &cl);
  hr = q[g]->Signal(replay_fence[g].Get(), ++replay_v[g]);
  if (FAILED(hr)) return hr;
  s.done_at = replay_v[g];
  stats().replay_lists++;
  stats().replay_ops += ops;
  return S_OK;
}

void VQueue::SetMarker(UINT m, const void* d, UINT s) {
  for (int g = 0; g < dev_->n(); ++g) q[g]->SetMarker(m, d, s);
}
void VQueue::BeginEvent(UINT m, const void* d, UINT s) {
  for (int g = 0; g < dev_->n(); ++g) q[g]->BeginEvent(m, d, s);
}
void VQueue::EndEvent() {
  for (int g = 0; g < dev_->n(); ++g) q[g]->EndEvent();
}

HRESULT VQueue::Signal(ID3D12Fence* f, UINT64 v) {
  VFence* vf = V_<VFence>(f);
  std::lock_guard<std::mutex> lk(mu);
  if (FAILED(submission_error)) return submission_error;
  HRESULT hr = S_OK;
  for (int g = 0; g < dev_->n(); ++g) {
    HRESULT h;
    if (g == 0 && present_q) {
      // The GPU0 copy of the fence is advanced by the present queue so that a
      // completed value also implies every earlier Present was processed.
      h = order_present();
      if (FAILED(h)) return submission_error = h;
      h = present_q->Signal(vf->f[0].Get(), v);
    } else {
      h = q[g]->Signal(vf->f[g].Get(), v);
    }
    if (FAILED(h)) hr = h;
  }
  return submission_error = hr;
}

HRESULT VQueue::Wait(ID3D12Fence* f, UINT64 v) {
  VFence* vf = V_<VFence>(f);
  std::lock_guard lk(mu);
  if (FAILED(submission_error)) return submission_error;
  HRESULT hr = S_OK;
  for (int g = 0; g < dev_->n(); ++g) {
    HRESULT h = q[g]->Wait(vf->f[g].Get(), v);
    if (FAILED(h)) hr = h;
  }
  return submission_error = hr;
}

void VQueue::UpdateTileMappings(ID3D12Resource*, UINT, const D3D12_TILED_RESOURCE_COORDINATE*, const D3D12_TILE_REGION_SIZE*,
                                ID3D12Heap*, UINT, const D3D12_TILE_RANGE_FLAGS*, const UINT*, const UINT*,
                                D3D12_TILE_MAPPING_FLAGS) {
  VLOG("UpdateTileMappings not supported by the VyrGPU prototype");
}
void VQueue::CopyTileMappings(ID3D12Resource*, const D3D12_TILED_RESOURCE_COORDINATE*, ID3D12Resource*,
                              const D3D12_TILED_RESOURCE_COORDINATE*, const D3D12_TILE_REGION_SIZE*, D3D12_TILE_MAPPING_FLAGS) {
  VLOG("CopyTileMappings not supported by the VyrGPU prototype");
}

// ===========================================================================
// VDevice
void init_device_versions(int n, const std::vector<ComPtr<ID3D12Device>>& dev, ComPtr<IUnknown> (&ver)[15][kMaxGpus],
                          int& max_ver);

VDevice::VDevice(std::vector<ComPtr<ID3D12Device>> devs) : n_(int(devs.size())), dev_(std::move(devs)) {
  init_device_versions(n_, dev_, ver_, max_ver_);
  VLOG("VDevice created over %d physical devices (mode=%s, interfaces up to ID3D12Device%d)", n_,
       config().mode == Mode::AFR ? "afr" : config().mode == Mode::Broadcast ? "broadcast" : "primary", max_ver_);
}

VDevice::~VDevice() {
  VLOG("VDevice destroyed after %llu frames", (unsigned long long)frame_.load());
  write_stats_file();
}

void VDevice::register_va(VResource* r) {
  if (!r->va_[0]) return;
  std::unique_lock lk(va_mu_);
  va_map_.emplace(r->va_[0], r);
  largest_buffer_ = std::max(largest_buffer_, r->desc_.Width);
}
void VDevice::unregister_va(VResource* r) {
  std::unique_lock lk(va_mu_);
  auto [first, last] = va_map_.equal_range(r->va_[0]);
  for (auto it = first; it != last; ++it) {
    if (it->second != r) continue;
    va_map_.erase(it);
    break;
  }
}

// Placed buffers may overlap partially or start at the very same address.
// Keep the lock across use of the resource, including aliases the caller
// did not reference directly and can therefore release on another thread.
template <class Visit>
void VDevice::visit_address(D3D12_GPU_VIRTUAL_ADDRESS va0, Visit visit) {
  std::shared_lock lk(va_mu_);
  auto it = va_map_.upper_bound(va0);
  while (it != va_map_.begin()) {
    --it;
    const UINT64 offset = va0 - it->first;
    if (offset >= largest_buffer_) break;
    VResource* r = it->second;
    if (offset < r->desc_.Width && visit(r, offset)) break;
  }
}
HRESULT VDevice::mark_address_writer(D3D12_GPU_VIRTUAL_ADDRESS va0, int writer) {
  HRESULT hr = S_OK;
  visit_address(va0, [&](VResource* r, UINT64 offset) {
    if (r->readback_ && r->desc_.Width - offset >= sizeof(UINT))
      hr = r->mark_readback({offset, sizeof(UINT)}, writer);
    return FAILED(hr);
  });
  return hr;
}
D3D12_GPU_VIRTUAL_ADDRESS VDevice::xlate_va(D3D12_GPU_VIRTUAL_ADDRESS va0, int g) {
  if (g == 0 || !va0) return va0;
  D3D12_GPU_VIRTUAL_ADDRESS translated = 0;
  visit_address(va0, [&](VResource* r, UINT64 offset) {
    translated = r->va_[g] + offset;
    return true;
  });
  if (translated) return translated;
  if (logged_unsupported_++ < 10) VLOG("xlate_va: unknown GPU VA 0x%llx", (unsigned long long)va0);
  return va0;
}

void VDevice::register_heap(VDescHeap* h) {
  std::unique_lock lk(heap_mu_);
  cpu_map_[h->cpu_[0]] = h;
  if (h->gpu_[0]) gpu_map_[h->gpu_[0]] = h;
}
void VDevice::unregister_heap(VDescHeap* h) {
  std::unique_lock lk(heap_mu_);
  auto it = cpu_map_.find(h->cpu_[0]);
  if (it != cpu_map_.end() && it->second == h) cpu_map_.erase(it);
  if (h->gpu_[0]) {
    auto jt = gpu_map_.find(h->gpu_[0]);
    if (jt != gpu_map_.end() && jt->second == h) gpu_map_.erase(jt);
  }
}
D3D12_CPU_DESCRIPTOR_HANDLE VDevice::xlate_cpu(D3D12_CPU_DESCRIPTOR_HANDLE h0, int g) {
  if (g == 0 || h0.ptr == 0) return h0;
  std::shared_lock lk(heap_mu_);
  auto it = cpu_map_.upper_bound(h0.ptr);
  if (it != cpu_map_.begin()) {
    --it;
    VDescHeap* h = it->second;
    SIZE_T idx = (h0.ptr - h->cpu_[0]) / h->inc_[0];
    if (idx < h->desc_.NumDescriptors) return {h->cpu_[g] + idx * h->inc_[g]};
  }
  if (logged_unsupported_++ < 10) VLOG("xlate_cpu: unknown descriptor 0x%llx", (unsigned long long)h0.ptr);
  return h0;
}
D3D12_GPU_DESCRIPTOR_HANDLE VDevice::xlate_gpu(D3D12_GPU_DESCRIPTOR_HANDLE h0, int g) {
  if (g == 0 || h0.ptr == 0) return h0;
  std::shared_lock lk(heap_mu_);
  auto it = gpu_map_.upper_bound(h0.ptr);
  if (it != gpu_map_.begin()) {
    --it;
    VDescHeap* h = it->second;
    UINT64 idx = (h0.ptr - h->gpu_[0]) / h->inc_[0];
    if (idx < h->desc_.NumDescriptors) return {h->gpu_[g] + idx * h->inc_[g]};
  }
  if (logged_unsupported_++ < 10) VLOG("xlate_gpu: unknown descriptor 0x%llx", (unsigned long long)h0.ptr);
  return h0;
}

void VDevice::register_upload(VResource* r) {
  std::lock_guard lk(upload_mu_);
  uploads_.insert(r);
}
void VDevice::unregister_upload(VResource* r) {
  std::lock_guard lk(upload_mu_);
  uploads_.erase(r);
}
HRESULT VDevice::sync_uploads() {
  std::lock_guard lk(upload_mu_);
  uint64_t b = 0;
  for (VResource* r : uploads_) {
    HRESULT hr = r->sync_upload(b);
    if (FAILED(hr)) return hr;
  }
  stats().upload_sync_bytes += b;
  return S_OK;
}

void VDevice::report_frame_cost(int g, double s) {
  std::lock_guard lk(afr_mu_);
  // Exponential moving average; the first samples initialise directly.
  cost_[g] = samples_[g] == 0 ? s : 0.8 * cost_[g] + 0.2 * s;
  ++samples_[g];
}

int VDevice::frame_gpu() {
  std::lock_guard lk(afr_mu_);
  if (config().afr_auto) return std::clamp(cur_gpu_, 0, n_ - 1);
  const auto& p = config().afr_pattern;
  int g = p.empty() ? 0 : p[frame_ % p.size()];
  return std::clamp(g, 0, n_ - 1);
}

uint32_t VDevice::targets() {
  switch (config().mode) {
    case Mode::Primary: return 1u;
    case Mode::Broadcast: return (1u << n_) - 1;
    case Mode::AFR:
    default:
      if (!presented_once_) return (1u << n_) - 1;  // initialisation: keep every copy in sync
      return 1u << frame_gpu();
  }
}

// Query heaps hold GPU-specific data. Track submission order, not recording
// order, since lists can be reused or recorded concurrently for later frames.
HRESULT VDevice::route_queries(UINT count, ID3D12CommandList* const* lists, bool readback_only, uint32_t& mask) try {
  std::lock_guard lk(query_mu_);
  uint32_t available = all_gpus();
  std::unordered_set<uint32_t*> ended;
  for (UINT i = 0; i < count; ++i) {
    for (const auto& op : static_cast<VList*>(lists[i])->queries_) {
      auto& slots = op.heap->submitted_on;
      if (op.first > slots.size() || op.count > slots.size() - op.first) return E_INVALIDARG;
      if (!op.resolve) {
        ended.insert(&slots[op.first]);
        continue;
      }
      for (UINT j = 0; j < op.count; ++j) {
        auto* slot = &slots[op.first + j];
        if (!ended.contains(slot)) available &= *slot;
      }
    }
  }
  if ((available & mask) != mask) {
    // A standalone CPU readback can follow its producer across Present.
    // Moving a draw or a resource transition would change its semantics.
    if (!available || !readback_only) return DXGI_ERROR_UNSUPPORTED;
    mask = 1u << std::countr_zero(available);
  }
  // Publish only after validating the complete batch, including any
  // resolves of queries ended by an earlier list in this same submission.
  for (auto* slot : ended) *slot = mask;
  return S_OK;
} catch (const std::bad_alloc&) {
  return E_OUTOFMEMORY;
}

void VDevice::advance_frame(int g) {
  std::lock_guard lk(afr_mu_);
  stats().frames++;
  stats().frames_on[g]++;
  uint64_t f = ++frame_;
  if (config().mode == Mode::AFR && config().afr_auto) {
    // Each GPU gets frames in proportion to its measured frame throughput
    // (1 / GPU time per frame, cross-adapter copy included), spread with
    // error diffusion. GPUs below 4% share are left out but re-probed
    // every 240 frames so a changing workload is noticed.
    bool warm = true;
    for (int i = 0; i < n_; ++i) warm = warm && samples_[i] >= 4;
    if (!warm) {
      cur_gpu_ = int(f % uint64_t(n_));
    } else if (f % 240 == 0) {
      cur_gpu_ = int((f / 240) % uint64_t(n_));
    } else {
      // Feedback window: present rate over kWin frames.
      constexpr uint64_t kWin = 48;
      LARGE_INTEGER qf, qc;
      QueryPerformanceFrequency(&qf);
      QueryPerformanceCounter(&qc);
      double now = double(qc.QuadPart) / double(qf.QuadPart);
      if (win_frames_ == 0) win_t0_ = now;
      if (++win_frames_ > kWin) {
        double fps = double(win_frames_ - 1) / (now - win_t0_);
        if (best_fps_ == 0) {
          best_fps_ = fps;
          best_alpha_ = alpha_;
        } else if (fps > best_fps_ * 1.005) {
          best_fps_ = fps;
          best_alpha_ = alpha_;
        } else {
          dir_ = -dir_;
          step_ = std::max(0.02, step_ * 0.5);
          alpha_ = best_alpha_;
        }
        alpha_ = std::clamp(alpha_ + dir_ * step_, 0.0, 2.0);
        win_frames_ = 0;
      }
      double inv[kMaxGpus] = {}, sum = 0;
      for (int i = 0; i < n_; ++i) sum += inv[i] = cost_[i] > 0 ? 1.0 / cost_[i] : 0.0;
      double wv[kMaxGpus] = {}, secondary = 0;
      for (int i = 1; i < n_; ++i) {
        wv[i] = sum > 0 ? alpha_ * inv[i] / sum : 0.0;
        if (wv[i] < 0.04) wv[i] = 0.0;
        secondary += wv[i];
      }
      if (secondary > 0.95) {
        for (int i = 1; i < n_; ++i) wv[i] *= 0.95 / secondary;
        secondary = 0.95;
      }
      wv[0] = 1.0 - secondary;
      int best = 0;
      for (int i = 0; i < n_; ++i) {
        double w = wv[i];
        acc_[i] += w;
        if (acc_[i] > acc_[best]) best = i;
      }
      acc_[best] -= 1.0;
      cur_gpu_ = best;
      if (f % 240 == 1) {
        char buf[256];
        int o = snprintf(buf, sizeof(buf), "adaptive AFR:");
        for (int i = 0; i < n_ && o >= 0 && o < int(sizeof(buf)); ++i)
          o += snprintf(buf + o, sizeof(buf) - o, " gpu%d %.2f ms/frame share %.0f%%", i, cost_[i] * 1e3,
                        100.0 * wv[i]);
        if (o >= 0 && o < int(sizeof(buf)))
          snprintf(buf + o, sizeof(buf) - o, " (alpha %.2f, best %.1f fps)", alpha_, best_fps_);
        VLOG("%s", buf);
      }
    }
  }
  presented_once_ = true;
  if (f % 240 == 0) write_stats_file();
}

// ---- object creation ------------------------------------------------------
template <class V>
static HRESULT finish(V* obj, HRESULT hr, REFIID riid, void** ppv) {
  if (FAILED(hr)) {
    obj->Release();
    return hr;
  }
  if (!ppv) {
    obj->Release();
    return S_FALSE;
  }
  hr = obj->QueryInterface(riid, ppv);
  if (FAILED(hr)) VLOG("QueryInterface for %s on a VyrGPU object failed (unsupported interface version)", guid_str(riid).c_str());
  obj->Release();
  return hr;
}

HRESULT VDevice::CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID riid, void** ppv) {
  auto* o = new VQueue(this, *desc);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateCommandQueue(desc, IID_PPV_ARGS(&o->q[g]));
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE t, REFIID riid, void** ppv) {
  auto* o = new VAllocator(this);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateCommandAllocator(t, IID_PPV_ARGS(&o->a[g]));
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::CreateGraphicsPipelineState(const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc, REFIID riid, void** ppv) {
  auto* o = new VPipeline(this);
  HRESULT hr = S_OK;
  FOR_G {
    if (FAILED(hr)) break;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = *desc;
    d.pRootSignature = desc->pRootSignature ? V_<VRootSig>(desc->pRootSignature)->r[g].Get() : nullptr;
    if (g > 0) d.CachedPSO = {};  // cached blobs are device specific
    hr = dev_[g]->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&o->p[g]));
  }
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** ppv) {
  auto* o = new VPipeline(this);
  HRESULT hr = S_OK;
  FOR_G {
    if (FAILED(hr)) break;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = *desc;
    d.pRootSignature = desc->pRootSignature ? V_<VRootSig>(desc->pRootSignature)->r[g].Get() : nullptr;
    if (g > 0) d.CachedPSO = {};
    hr = dev_[g]->CreateComputePipelineState(&d, IID_PPV_ARGS(&o->p[g]));
  }
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::CreateCommandList(UINT mask, D3D12_COMMAND_LIST_TYPE t, ID3D12CommandAllocator* a,
                                   ID3D12PipelineState* p, REFIID riid, void** ppv) {
  auto* o = new VList(this, t);
  HRESULT hr = S_OK;
  FOR_G {
    if (FAILED(hr)) break;
    hr = dev_[g]->CreateCommandList(mask, t, V_<VAllocator>(a)->a[g].Get(), p ? V_<VPipeline>(p)->p[g].Get() : nullptr,
                                    IID_PPV_ARGS(&o->l[g]));
  }
  if (SUCCEEDED(hr)) o->init_versions();
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::CheckFeatureSupport(D3D12_FEATURE f, void* data, UINT size) {
  // Report the capabilities common to every physical GPU: each device is
  // queried in turn; the last (secondary, typically less capable) answer is
  // returned, and any failure is propagated.
  HRESULT hr = S_OK;
  FOR_G {
    HRESULT h = dev_[g]->CheckFeatureSupport(f, data, size);
    if (FAILED(h)) return h;
    hr = h;
  }
  // Features the virtual device cannot mirror are reported as unsupported,
  // so applications use their documented fallback paths.
  switch (f) {
    case D3D12_FEATURE_D3D12_OPTIONS:
      if (size >= sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS))
        static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS*>(data)->TiledResourcesTier = D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED;
      break;
    case D3D12_FEATURE_D3D12_OPTIONS5:
      if (size >= sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS5))
        static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS5*>(data)->RaytracingTier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
      break;
    case D3D12_FEATURE_D3D12_OPTIONS7:
      if (size >= sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS7))
        static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS7*>(data)->SamplerFeedbackTier = D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED;
      break;
    case D3D12_FEATURE_D3D12_OPTIONS21:
      if (size >= sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS21))
        static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS21*>(data)->WorkGraphsTier = D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED;
      break;
    case D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_SUPPORT:
      if (size >= sizeof(D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT))
        static_cast<D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT*>(data)->Support =
            D3D12_PROTECTED_RESOURCE_SESSION_SUPPORT_FLAG_NONE;
      break;
    default:
      break;
  }
  return hr;
}

HRESULT VDevice::CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid, void** ppv) {
  auto* o = new VDescHeap(this);
  o->desc_ = *desc;
  HRESULT hr = S_OK;
  FOR_G {
    if (FAILED(hr)) break;
    hr = dev_[g]->CreateDescriptorHeap(desc, IID_PPV_ARGS(&o->h[g]));
    if (FAILED(hr)) break;
    o->cpu_[g] = o->h[g]->GetCPUDescriptorHandleForHeapStart().ptr;
    if (desc->Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) o->gpu_[g] = o->h[g]->GetGPUDescriptorHandleForHeapStart().ptr;
    o->inc_[g] = dev_[g]->GetDescriptorHandleIncrementSize(desc->Type);
  }
  if (SUCCEEDED(hr)) register_heap(o);
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::CreateRootSignature(UINT mask, const void* blob, SIZE_T len, REFIID riid, void** ppv) {
  auto* o = new VRootSig(this);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateRootSignature(mask, blob, len, IID_PPV_ARGS(&o->r[g]));
  return finish(o, hr, riid, ppv);
}

void VDevice::CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE h) {
  FOR_G {
    if (!desc) { dev_[g]->CreateConstantBufferView(nullptr, xlate_cpu(h, g)); continue; }
    D3D12_CONSTANT_BUFFER_VIEW_DESC d = *desc;
    d.BufferLocation = xlate_va(desc->BufferLocation, g);
    dev_[g]->CreateConstantBufferView(&d, xlate_cpu(h, g));
  }
}

void VDevice::CreateShaderResourceView(ID3D12Resource* r, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                       D3D12_CPU_DESCRIPTOR_HANDLE h) {
  FOR_G {
    if (desc && desc->ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE) {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = *desc;
      d.RaytracingAccelerationStructure.Location = xlate_va(desc->RaytracingAccelerationStructure.Location, g);
      dev_[g]->CreateShaderResourceView(nullptr, &d, xlate_cpu(h, g));
    } else {
      dev_[g]->CreateShaderResourceView(R(r, g), desc, xlate_cpu(h, g));
    }
  }
}

void VDevice::CreateUnorderedAccessView(ID3D12Resource* r, ID3D12Resource* c, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                                        D3D12_CPU_DESCRIPTOR_HANDLE h) {
  FOR_G dev_[g]->CreateUnorderedAccessView(R(r, g), R(c, g), desc, xlate_cpu(h, g));
}
void VDevice::CreateRenderTargetView(ID3D12Resource* r, const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                                     D3D12_CPU_DESCRIPTOR_HANDLE h) {
  FOR_G dev_[g]->CreateRenderTargetView(R(r, g), desc, xlate_cpu(h, g));
}
void VDevice::CreateDepthStencilView(ID3D12Resource* r, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                                     D3D12_CPU_DESCRIPTOR_HANDLE h) {
  FOR_G dev_[g]->CreateDepthStencilView(R(r, g), desc, xlate_cpu(h, g));
}
void VDevice::CreateSampler(const D3D12_SAMPLER_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE h) {
  FOR_G dev_[g]->CreateSampler(desc, xlate_cpu(h, g));
}

void VDevice::CopyDescriptors(UINT nd, const D3D12_CPU_DESCRIPTOR_HANDLE* ds, const UINT* dsz, UINT ns,
                              const D3D12_CPU_DESCRIPTOR_HANDLE* ss, const UINT* ssz, D3D12_DESCRIPTOR_HEAP_TYPE t) {
  std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> d(nd), s(ns);
  FOR_G {
    for (UINT i = 0; i < nd; ++i) d[i] = xlate_cpu(ds[i], g);
    for (UINT i = 0; i < ns; ++i) s[i] = xlate_cpu(ss[i], g);
    dev_[g]->CopyDescriptors(nd, d.data(), dsz, ns, s.data(), ssz, t);
  }
}

void VDevice::CopyDescriptorsSimple(UINT n, D3D12_CPU_DESCRIPTOR_HANDLE d, D3D12_CPU_DESCRIPTOR_HANDLE s,
                                    D3D12_DESCRIPTOR_HEAP_TYPE t) {
  FOR_G dev_[g]->CopyDescriptorsSimple(n, xlate_cpu(d, g), xlate_cpu(s, g), t);
}

D3D12_HEAP_PROPERTIES VDevice::GetCustomHeapProperties(UINT mask, D3D12_HEAP_TYPE t) {
  return dev_[0]->GetCustomHeapProperties(mask, t);
}

HRESULT VDevice::CreateCommittedResource(const D3D12_HEAP_PROPERTIES* hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC* desc,
                                         D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE* cv, REFIID riid, void** ppv) {
  auto* o = new VResource(this, *desc, *hp, hf);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateCommittedResource(hp, hf, desc, st, cv, IID_PPV_ARGS(&o->r[g]));
  return finish_resource(o, hr, riid, ppv);
}

HRESULT VDevice::CreateHeap(const D3D12_HEAP_DESC* desc, REFIID riid, void** ppv) {
  auto* o = new VHeap(this);
  o->desc_ = *desc;
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateHeap(desc, IID_PPV_ARGS(&o->h[g]));
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::CreatePlacedResource(ID3D12Heap* heap, UINT64 off, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES st,
                                      const D3D12_CLEAR_VALUE* cv, REFIID riid, void** ppv) {
  VHeap* vh = V_<VHeap>(heap);
  auto* o = new VResource(this, *desc, vh->desc_.Properties, vh->desc_.Flags);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreatePlacedResource(vh->h[g].Get(), off, desc, st, cv, IID_PPV_ARGS(&o->r[g]));
  return finish_resource(o, hr, riid, ppv);
}

HRESULT VDevice::CreateReservedResource(const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID,
                                        void**) {
  VLOG("CreateReservedResource (tiled resources) not supported by the VyrGPU prototype");
  return E_NOTIMPL;
}
HRESULT VDevice::CreateSharedHandle(ID3D12DeviceChild*, const SECURITY_ATTRIBUTES*, DWORD, LPCWSTR, HANDLE*) {
  VLOG("CreateSharedHandle not supported by the VyrGPU prototype");
  return E_NOTIMPL;
}
HRESULT VDevice::OpenSharedHandle(HANDLE, REFIID, void**) {
  VLOG("OpenSharedHandle not supported by the VyrGPU prototype");
  return E_NOTIMPL;
}
HRESULT VDevice::OpenSharedHandleByName(LPCWSTR, DWORD, HANDLE*) { return E_NOTIMPL; }

static ID3D12Pageable* phys_pageable(ID3D12Pageable* p, int g) {
  if (auto* r = dynamic_cast<VResource*>(p)) return r->r[g].Get();
  if (auto* h = dynamic_cast<VHeap*>(p)) return h->h[g].Get();
  if (auto* d = dynamic_cast<VDescHeap*>(p)) return d->h[g].Get();
  if (auto* q = dynamic_cast<VQueryHeap*>(p)) return q->q[g].Get();
  return nullptr;
}

HRESULT VDevice::MakeResident(UINT n, ID3D12Pageable* const* objs) {
  std::vector<ID3D12Pageable*> t;
  FOR_G {
    t.clear();
    for (UINT i = 0; i < n; ++i)
      if (auto* p = phys_pageable(objs[i], g)) t.push_back(p);
    if (!t.empty()) dev_[g]->MakeResident(UINT(t.size()), t.data());
  }
  return S_OK;
}
HRESULT VDevice::Evict(UINT n, ID3D12Pageable* const* objs) {
  std::vector<ID3D12Pageable*> t;
  FOR_G {
    t.clear();
    for (UINT i = 0; i < n; ++i)
      if (auto* p = phys_pageable(objs[i], g)) t.push_back(p);
    if (!t.empty()) dev_[g]->Evict(UINT(t.size()), t.data());
  }
  return S_OK;
}

HRESULT VDevice::CreateFence(UINT64 init, D3D12_FENCE_FLAGS flags, REFIID riid, void** ppv) {
  auto* o = new VFence(this);
  o->flags_ = flags;
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateFence(init, flags, IID_PPV_ARGS(&o->f[g]));
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::GetDeviceRemovedReason() {
  FOR_G {
    HRESULT h = dev_[g]->GetDeviceRemovedReason();
    if (FAILED(h)) {
      VLOG("physical device %d removed: 0x%08lx", g, (unsigned long)h);
      return h;
    }
  }
  return S_OK;
}

void VDevice::GetCopyableFootprints(const D3D12_RESOURCE_DESC* d, UINT first, UINT num, UINT64 base,
                                    D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows, UINT64* row_size, UINT64* total) {
  dev_[0]->GetCopyableFootprints(d, first, num, base, layouts, rows, row_size, total);
}

HRESULT VDevice::CreateQueryHeap(const D3D12_QUERY_HEAP_DESC* desc, REFIID riid, void** ppv) {
  if (ppv) *ppv = nullptr;
  if (!desc) return E_INVALIDARG;
  auto* o = new (std::nothrow) VQueryHeap(this);
  if (!o) return E_OUTOFMEMORY;
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateQueryHeap(desc, IID_PPV_ARGS(&o->q[g]));
  if (SUCCEEDED(hr) && config().mode == Mode::AFR && n_ > 1) {
    try {
      o->submitted_on.resize(desc->Count);
    } catch (const std::bad_alloc&) {
      hr = E_OUTOFMEMORY;
    }
  }
  return finish(o, hr, riid, ppv);
}

HRESULT VDevice::SetStablePowerState(BOOL e) {
  HRESULT hr = S_OK;
  FOR_G hr = dev_[g]->SetStablePowerState(e);
  return hr;
}

HRESULT VDevice::CreateCommandSignature(const D3D12_COMMAND_SIGNATURE_DESC* desc, ID3D12RootSignature* rs, REFIID riid,
                                        void** ppv) {
  auto* o = new VCmdSig(this);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateCommandSignature(desc, rs ? V_<VRootSig>(rs)->r[g].Get() : nullptr,
                                                                IID_PPV_ARGS(&o->s[g]));
  return finish(o, hr, riid, ppv);
}

void VDevice::GetResourceTiling(ID3D12Resource* r, UINT* a, D3D12_PACKED_MIP_INFO* b, D3D12_TILE_SHAPE* c, UINT* d, UINT e,
                                D3D12_SUBRESOURCE_TILING* f) {
  dev_[0]->GetResourceTiling(R(r, 0), a, b, c, d, e, f);
}

LUID VDevice::GetAdapterLuid() { return physical().virtual_luid; }

HRESULT VDevice::wrap_backbuffer(ComPtr<ID3D12Resource> real, bool offscreen_gpu0, VResource** out) {
  *out = nullptr;
  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = D3D12_HEAP_TYPE_DEFAULT;
  ComPtr<VResource> o;
  o.Attach(new VResource(this, real->GetDesc(), hp, D3D12_HEAP_FLAG_NONE));
  o->swapchain_buffer_ = true;
  if (offscreen_gpu0) o->real_bb_ = real;
  else o->r[0] = real;
  D3D12_RESOURCE_DESC d = o->desc_;
  d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  for (int g = offscreen_gpu0 ? 0 : 1; g < n_; ++g) {
    HRESULT hr = dev_[g]->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_PRESENT, nullptr,
                                                  IID_PPV_ARGS(&o->r[g]));
    if (FAILED(hr)) {
      VLOG("failed to create GPU%d back buffer copy: 0x%08lx", g, (unsigned long)hr);
      return hr;
    }
    if (FAILED(o->r[g]->SetName((L"VyrGPU back buffer copy [gpu" + std::to_wstring(g) + L"]").c_str())))
      VLOG("could not name GPU%d back buffer", g);
  }
  *out = o.Detach();
  return S_OK;
}

void VDevice::report_removal(const char* where) {
  static std::atomic<int> once{0};
  if (once++) return;
  FOR_G {
    HRESULT h = dev_[g]->GetDeviceRemovedReason();
    VLOG("[%s] physical device %d removed reason: 0x%08lx", where, g, (unsigned long)h);
    if (SUCCEEDED(h)) continue;
    ComPtr<ID3D12DeviceRemovedExtendedData> dred;
    if (FAILED(dev_[g]->QueryInterface(IID_PPV_ARGS(&dred)))) {
      VLOG("  DRED not available (set VYR_DRED=1)");
      continue;
    }
    D3D12_DRED_PAGE_FAULT_OUTPUT pf{};
    if (SUCCEEDED(dred->GetPageFaultAllocationOutput(&pf))) {
      VLOG("  page fault VA 0x%llx", (unsigned long long)pf.PageFaultVA);
      for (auto* n = pf.pHeadExistingAllocationNode; n; n = n->pNext)
        VLOG("    existing allocation: %ls (type %d)", n->ObjectNameW ? n->ObjectNameW : L"?", int(n->AllocationType));
      for (auto* n = pf.pHeadRecentFreedAllocationNode; n; n = n->pNext)
        VLOG("    recently freed: %ls (type %d)", n->ObjectNameW ? n->ObjectNameW : L"?", int(n->AllocationType));
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT bc{};
    if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput(&bc))) {
      int nodes = 0;
      for (auto* n = bc.pHeadAutoBreadcrumbNode; n && nodes < 16; n = n->pNext, ++nodes) {
        UINT done = n->pLastBreadcrumbValue ? *n->pLastBreadcrumbValue : 0;
        VLOG("  breadcrumbs list=%ls queue=%ls completed %u/%u", n->pCommandListDebugNameW ? n->pCommandListDebugNameW : L"?",
             n->pCommandQueueDebugNameW ? n->pCommandQueueDebugNameW : L"?", done, n->BreadcrumbCount);
        if (done < n->BreadcrumbCount)
          for (UINT i = done; i < n->BreadcrumbCount && i < done + 4; ++i)
            VLOG("    pending op %u: %d", i, int(n->pCommandHistory[i]));
      }
    }
  }
}

// ===========================================================================
HRESULT create_vdevice(IUnknown* /*vadapter*/, D3D_FEATURE_LEVEL fl, REFIID riid, void** ppv,
                       ID3D12DeviceFactory* factory) {
  auto& ps = physical();
  if (ps.adapters.empty()) return DXGI_ERROR_UNSUPPORTED;
  static bool dred_once = [] {
    char v[8] = {};
    if (GetEnvironmentVariableA("VYR_DRED", v, sizeof(v)) && v[0] == '1') {
      ComPtr<ID3D12DeviceRemovedExtendedDataSettings> s;
      using PFN = HRESULT(WINAPI*)(REFIID, void**);
      auto get = reinterpret_cast<PFN>(real_proc(backend().d3d12, "D3D12GetDebugInterface"));
      if (get && SUCCEEDED(get(IID_PPV_ARGS(&s)))) {
        s->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        s->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        VLOG("DRED enabled (auto breadcrumbs + page faults)");
      }
    }
    return true;
  }();
  (void)dred_once;
  std::vector<ComPtr<ID3D12Device>> devs;
  for (auto& a : ps.adapters) {
    ComPtr<ID3D12Device> d;
    HRESULT hr = factory ? factory->CreateDevice(a.Get(), fl, IID_PPV_ARGS(&d))
                         : backend().D3D12CreateDevice(a.Get(), fl, IID_PPV_ARGS(&d));
    if (FAILED(hr)) {
      VLOG("physical D3D12CreateDevice failed on %ls: 0x%08lx", ps.descs[devs.size()].Description, (unsigned long)hr);
      return hr;
    }
    devs.push_back(d);
  }
  if (!ppv) return S_FALSE;
  auto* vd = new VDevice(std::move(devs));
  HRESULT hr = vd->QueryInterface(riid, ppv);
  if (FAILED(hr)) VLOG("D3D12CreateDevice requested unsupported interface %s", guid_str(riid).c_str());
  vd->Release();
  return hr;
}

}  // namespace vyrl
