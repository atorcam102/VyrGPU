#include "vdevice.h"

#include "vlist.h"

#include <algorithm>
#include <cstring>

namespace vyrl {

#define FOR_G for (int g = 0; g < n_; ++g)

static inline ID3D12Resource* R(ID3D12Resource* r, int g) { return r ? V_<VResource>(r)->r[g].Get() : nullptr; }

// ===========================================================================
// VResource
VResource::VResource(VDevice* d, const D3D12_RESOURCE_DESC& desc, const D3D12_HEAP_PROPERTIES& hp, D3D12_HEAP_FLAGS hf)
    : VChild(d), desc_(desc), heap_props_(hp), heap_flags_(hf) {}

void VResource::finish_init() {
  const int n = dev_->n();
  if (desc_.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
    for (int g = 0; g < n; ++g) va_[g] = r[g]->GetGPUVirtualAddress();
    dev_->register_va(this);
  }
  D3D12_HEAP_TYPE t = heap_props_.Type;
  bool cpu_write = t == D3D12_HEAP_TYPE_UPLOAD ||
                   (t == D3D12_HEAP_TYPE_CUSTOM && heap_props_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE);
  bool cpu_read = t == D3D12_HEAP_TYPE_READBACK ||
                  (t == D3D12_HEAP_TYPE_CUSTOM && heap_props_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
  if (desc_.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) cpu_write = cpu_read = false;
  if (cpu_write || cpu_read) {
    shadow_size_ = static_cast<size_t>(desc_.Width);
    D3D12_RANGE none{0, 0};
    for (int g = 0; g < n; ++g) r[g]->Map(0, cpu_write ? &none : nullptr, &mapped_[g]);
    if (cpu_write) {
      upload_ = true;
      // Write-watched shadow: the application writes here; dirty pages are
      // propagated to every GPU's copy before each submission.
      shadow_ = static_cast<uint8_t*>(
          VirtualAlloc(nullptr, shadow_size_, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE));
      dev_->register_upload(this);
    } else {
      readback_ = true;
      shadow_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, shadow_size_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    }
  }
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

uint64_t VResource::sync_upload() {
  if (!upload_ || !shadow_) return 0;
  const size_t max_pages = shadow_size_ / 4096 + 2;
  static thread_local std::vector<void*> addrs;
  if (addrs.size() < max_pages) addrs.resize(max_pages);
  ULONG_PTR count = max_pages;
  DWORD gran = 4096;
  if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, shadow_, shadow_size_, addrs.data(), &count, &gran) != 0) return 0;
  uint64_t bytes = 0;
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
  return bytes;
}

HRESULT VResource::Map(UINT sub, const D3D12_RANGE* read, void** data) {
  if (!shadow_) {
    // Not CPU visible through the shadow path (textures, default heap): let
    // the primary copy answer (this matches D3D12 error behaviour).
    return r[0]->Map(sub, read, data);
  }
  if (readback_) {
    int w = last_writer_.load();
    if (w < 0) w = 0;
    size_t b = 0, e = shadow_size_;
    if (read && read->End > read->Begin) { b = read->Begin; e = std::min<size_t>(read->End, shadow_size_); }
    if (e > b) std::memcpy(shadow_ + b, static_cast<uint8_t*>(mapped_[w]) + b, e - b);
  }
  if (data) *data = shadow_;
  return S_OK;
}

void VResource::Unmap(UINT sub, const D3D12_RANGE* written) {
  if (!shadow_) { r[0]->Unmap(sub, written); return; }
  if (upload_) stats().upload_sync_bytes += sync_upload();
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
  for (int g = 0; g < dev_->n(); ++g) v = std::min(v, f[g]->GetCompletedValue());
  return v;
}

namespace {
struct MultiWait {
  HANDLE ev[kMaxGpus];
  int n;
  HANDLE user;
};
void CALLBACK multi_wait_cb(PTP_CALLBACK_INSTANCE, void* ctx) {
  auto* m = static_cast<MultiWait*>(ctx);
  WaitForMultipleObjects(m->n, m->ev, TRUE, INFINITE);
  SetEvent(m->user);
  for (int i = 0; i < m->n; ++i) CloseHandle(m->ev[i]);
  delete m;
}
}  // namespace

HRESULT VFence::SetEventOnCompletion(UINT64 v, HANDLE e) {
  const int n = dev_->n();
  if (n == 1) return f[0]->SetEventOnCompletion(v, e);
  if (!e) {
    for (int g = 0; g < n; ++g) {
      if (f[g]->GetCompletedValue() >= v) continue;
      HANDLE h = CreateEventW(nullptr, FALSE, FALSE, nullptr);
      f[g]->SetEventOnCompletion(v, h);
      WaitForSingleObject(h, INFINITE);
      CloseHandle(h);
    }
    return S_OK;
  }
  if (GetCompletedValue() >= v) { SetEvent(e); return S_OK; }
  auto* m = new MultiWait{{}, n, e};
  for (int g = 0; g < n; ++g) {
    m->ev[g] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HRESULT hr = f[g]->SetEventOnCompletion(v, m->ev[g]);
    if (FAILED(hr)) return hr;
  }
  if (!TrySubmitThreadpoolCallback(multi_wait_cb, m, nullptr)) {
    multi_wait_cb(nullptr, m);
  }
  return S_OK;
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

void VQueue::enable_presentation() {
  std::lock_guard<std::mutex> lk(mu);
  if (present_q) return;
  char v[8] = {};
  bool separate = !(GetEnvironmentVariableA("VYR_PRESENTQ", v, sizeof(v)) && v[0] == '0');
  separate_present = separate;
  if (separate) {
    D3D12_COMMAND_QUEUE_DESC pd{};
    pd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    pd.Priority = desc_.Priority;
    dev_->d(0)->CreateCommandQueue(&pd, IID_PPV_ARGS(&present_q));
    present_q->SetName(L"VyrGPU present queue [gpu0]");
  } else {
    present_q = q[0];  // swap chain owned by the application's GPU0 queue
  }
  for (int g = 0; g < dev_->n(); ++g) dev_->d(g)->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&progress[g]));
  dev_->d(0)->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&present_progress));
  // Frame timers (one per GPU, direct queues only).
  if (desc_.Type == D3D12_COMMAND_LIST_TYPE_DIRECT) {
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
      ok = ok && SUCCEEDED(t.rb->Map(0, nullptr, reinterpret_cast<void**>(&t.rbp)));
      for (int i = 0; ok && i < kTimerRing * 2; ++i) {
        ok = SUCCEEDED(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&t.alloc[i]))) &&
             SUCCEEDED(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, t.alloc[i].Get(), nullptr,
                                            IID_PPV_ARGS(&t.list[i])));
        if (ok) t.list[i]->Close();
      }
      ok = ok && SUCCEEDED(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&t.fence)));
      UINT64 f = 0;
      ok = ok && SUCCEEDED(q[g]->GetTimestampFrequency(&f));
      t.freq = double(f);
    }
    timers_ready = ok;
    if (!ok) VLOG("frame timers unavailable: adaptive AFR falls back to the fixed pattern");
  }
  VLOG("presentation enabled: dedicated GPU0 present queue created (parallel AFR)");
}

void VQueue::timer_begin(int g) {
  if (!timers_ready || !dev_->presented_once() || !config().afr_auto || !dev_->timing_wanted()) return;
  std::lock_guard<std::mutex> lk(timer_mu);
  FrameTimer& t = timer[g];
  if (t.open_slot >= 0) return;  // frame already stamped on this GPU
  int s = int(t.next % kTimerRing);
  if (t.slot_pending[s]) return;  // ring full: skip timing this frame rather than block
  t.alloc[2 * s]->Reset();
  t.list[2 * s]->Reset(t.alloc[2 * s].Get(), nullptr);
  t.list[2 * s]->EndQuery(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * s);
  t.list[2 * s]->Close();
  ID3D12CommandList* l[] = {t.list[2 * s].Get()};
  q[g]->ExecuteCommandLists(1, l);
  t.open_slot = s;
  ++t.next;
}

void VQueue::timer_end(int g) {
  if (!timers_ready) return;
  std::lock_guard<std::mutex> lk(timer_mu);
  FrameTimer& t = timer[g];
  int s = t.open_slot;
  if (s < 0) return;
  ID3D12GraphicsCommandList* l = t.list[2 * s + 1].Get();
  t.alloc[2 * s + 1]->Reset();
  l->Reset(t.alloc[2 * s + 1].Get(), nullptr);
  l->EndQuery(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * s + 1);
  l->ResolveQueryData(t.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * s, 2, t.rb.Get(), 2 * s * sizeof(UINT64));
  l->Close();
  ID3D12CommandList* ls[] = {l};
  q[g]->ExecuteCommandLists(1, ls);
  q[g]->Signal(t.fence.Get(), ++t.fence_v);
  t.slot_fence[s] = t.fence_v;
  t.slot_pending[s] = true;
  t.open_slot = -1;
}

void VQueue::timer_poll() {
  if (!timers_ready) return;
  std::lock_guard<std::mutex> lk(timer_mu);
  for (int g = 0; g < dev_->n(); ++g) {
    FrameTimer& t = timer[g];
    UINT64 done = t.fence->GetCompletedValue();
    for (int s = 0; s < kTimerRing; ++s) {
      if (!t.slot_pending[s] || t.slot_fence[s] > done) continue;
      UINT64 a = t.rbp[2 * s], b = t.rbp[2 * s + 1];
      if (b > a && t.freq > 0) dev_->report_frame_cost(g, double(b - a) / t.freq);
      t.slot_pending[s] = false;
    }
  }
}

void VQueue::ExecuteCommandLists(UINT n, ID3D12CommandList* const* lists) {
  dev_->sync_uploads();
  uint32_t mask = dev_->targets();
  bool data_only = n > 0;
  for (UINT i = 0; i < n; ++i) data_only = data_only && !static_cast<VList*>(lists[i])->gpu_work_;
  if (data_only && mask != dev_->all_gpus()) {
    mask = dev_->all_gpus();
    stats().broadcast_data_lists += n;
  }
  ID3D12CommandList* pl[64];
  int writer = -1;
  for (int g = 0; g < dev_->n(); ++g) {
    if (!(mask & (1u << g))) continue;
    if (writer < 0) writer = g;
    if (present_q) timer_begin(g);
    for (UINT i = 0; i < n && i < 64; ++i) pl[i] = static_cast<VList*>(lists[i])->l[g].Get();
    q[g]->ExecuteCommandLists(std::min<UINT>(n, 64), pl);
    stats().lists_on[g] += n;
  }
  for (UINT i = 0; i < n; ++i)
    for (VResource* r : static_cast<VList*>(lists[i])->readback_writes) r->last_writer_ = writer;
  if (mask != dev_->all_gpus()) {
    bool copies = false;
    for (UINT i = 0; i < n; ++i) copies = copies || static_cast<VList*>(lists[i])->has_copy_;
    if (copies)
      for (int g = 0; g < dev_->n(); ++g)
        if (!(mask & (1u << g))) replay_data(g, n, lists);
  }
}

// Runs the copies and barriers of a submission on GPU g, which did not
// execute it. Ordered on the same physical queue, before any later Signal,
// so the application's fences also cover this work.
void VQueue::replay_data(int g, UINT n, ID3D12CommandList* const* lists) {
  size_t ops = 0;
  for (UINT i = 0; i < n; ++i) ops += static_cast<VList*>(lists[i])->replay_[g].size();
  if (!ops) return;
  std::lock_guard lk(replay_mu);
  ID3D12Device* d = dev_->d(g);
  if (!replay_fence[g] && FAILED(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&replay_fence[g])))) return;
  auto& pool = replay_pool[g];
  const UINT64 done = replay_fence[g]->GetCompletedValue();
  size_t slot = pool.size();
  for (size_t i = 0; i < pool.size(); ++i)
    if (pool[i].done_at <= done) {
      slot = i;
      break;
    }
  if (slot == pool.size()) {
    if (pool.size() >= 64) {
      slot = 0;
      for (size_t i = 1; i < pool.size(); ++i)
        if (pool[i].done_at < pool[slot].done_at) slot = i;
      replay_fence[g]->SetEventOnCompletion(pool[slot].done_at, nullptr);  // blocks until that list is done
    } else {
      ReplaySlot s;
      if (FAILED(d->CreateCommandAllocator(desc_.Type, IID_PPV_ARGS(&s.alloc))) ||
          FAILED(d->CreateCommandList(0, desc_.Type, s.alloc.Get(), nullptr, IID_PPV_ARGS(&s.list))))
        return;
      s.list->Close();
      pool.push_back(s);
    }
  }
  ReplaySlot& s = pool[slot];
  if (FAILED(s.alloc->Reset()) || FAILED(s.list->Reset(s.alloc.Get(), nullptr))) return;
  for (UINT i = 0; i < n; ++i)
    for (auto& op : static_cast<VList*>(lists[i])->replay_[g]) op(s.list.Get());
  if (FAILED(s.list->Close())) return;
  ID3D12CommandList* cl = s.list.Get();
  q[g]->ExecuteCommandLists(1, &cl);
  q[g]->Signal(replay_fence[g].Get(), ++replay_v[g]);
  s.done_at = replay_v[g];
  stats().replay_lists++;
  stats().replay_ops += ops;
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
  HRESULT hr = S_OK;
  for (int g = 0; g < dev_->n(); ++g) {
    HRESULT h;
    if (g == 0 && present_q) {
      // The GPU0 copy of the fence is advanced by the present queue so that a
      // completed value also implies every earlier Present was processed.
      q[0]->Signal(progress[0].Get(), ++progress_v[0]);
      present_q->Wait(progress[0].Get(), progress_v[0]);
      h = present_q->Signal(vf->f[0].Get(), v);
    } else {
      h = q[g]->Signal(vf->f[g].Get(), v);
    }
    if (FAILED(h)) hr = h;
  }
  return hr;
}

HRESULT VQueue::Wait(ID3D12Fence* f, UINT64 v) {
  VFence* vf = V_<VFence>(f);
  HRESULT hr = S_OK;
  for (int g = 0; g < dev_->n(); ++g) {
    HRESULT h = q[g]->Wait(vf->f[g].Get(), v);
    if (FAILED(h)) hr = h;
  }
  return hr;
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
  std::unique_lock lk(va_mu_);
  if (r->va_[0]) va_map_[r->va_[0]] = r;
}
void VDevice::unregister_va(VResource* r) {
  std::unique_lock lk(va_mu_);
  auto it = va_map_.find(r->va_[0]);
  if (it != va_map_.end() && it->second == r) va_map_.erase(it);
}
D3D12_GPU_VIRTUAL_ADDRESS VDevice::xlate_va(D3D12_GPU_VIRTUAL_ADDRESS va0, int g) {
  if (g == 0 || va0 == 0) return va0;
  std::shared_lock lk(va_mu_);
  auto it = va_map_.upper_bound(va0);
  if (it != va_map_.begin()) {
    --it;
    VResource* r = it->second;
    UINT64 off = va0 - r->va_[0];
    if (off < r->desc_.Width) return r->va_[g] + off;
  }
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
void VDevice::sync_uploads() {
  std::lock_guard lk(upload_mu_);
  uint64_t b = 0;
  for (VResource* r : uploads_) b += r->sync_upload();
  stats().upload_sync_bytes += b;
}

void VDevice::report_frame_cost(int g, double s) {
  // Exponential moving average; the first samples initialise directly.
  cost_[g] = samples_[g] == 0 ? s : 0.8 * cost_[g] + 0.2 * s;
  ++samples_[g];
}

int VDevice::frame_gpu() {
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

void VDevice::advance_frame(int g) {
  stats().frames++;
  stats().frames_on[g]++;
  presented_once_ = true;
  uint64_t f = ++frame_;
  if (config().afr_auto) {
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
        for (int i = 0; i < n_ && o < int(sizeof(buf)); ++i)
          o += snprintf(buf + o, sizeof(buf) - o, " gpu%d %.2f ms/frame share %.0f%%", i, cost_[i] * 1e3,
                        100.0 * wv[i]);
        o += snprintf(buf + o, sizeof(buf) - o, " (alpha %.2f, best %.1f fps)", alpha_, best_fps_);
        VLOG("%s", buf);
      }
    }
  }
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

D3D12_RESOURCE_ALLOCATION_INFO VDevice::GetResourceAllocationInfo(UINT mask, UINT n, const D3D12_RESOURCE_DESC* d) {
  // Placement must satisfy every GPU: take the maximum size and alignment.
  D3D12_RESOURCE_ALLOCATION_INFO r = dev_[0]->GetResourceAllocationInfo(mask, n, d);
  for (int g = 1; g < n_; ++g) {
    auto o = dev_[g]->GetResourceAllocationInfo(mask, n, d);
    r.SizeInBytes = std::max(r.SizeInBytes, o.SizeInBytes);
    r.Alignment = std::max(r.Alignment, o.Alignment);
  }
  return r;
}

D3D12_HEAP_PROPERTIES VDevice::GetCustomHeapProperties(UINT mask, D3D12_HEAP_TYPE t) {
  return dev_[0]->GetCustomHeapProperties(mask, t);
}

HRESULT VDevice::CreateCommittedResource(const D3D12_HEAP_PROPERTIES* hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC* desc,
                                         D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE* cv, REFIID riid, void** ppv) {
  auto* o = new VResource(this, *desc, *hp, hf);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateCommittedResource(hp, hf, desc, st, cv, IID_PPV_ARGS(&o->r[g]));
  if (SUCCEEDED(hr)) o->desc_ = o->r[0]->GetDesc(), o->finish_init();
  return finish(o, hr, riid, ppv);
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
  if (SUCCEEDED(hr)) o->desc_ = o->r[0]->GetDesc(), o->finish_init();
  return finish(o, hr, riid, ppv);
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
  auto* o = new VQueryHeap(this);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dev_[g]->CreateQueryHeap(desc, IID_PPV_ARGS(&o->q[g]));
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

VResource* VDevice::wrap_backbuffer(ComPtr<ID3D12Resource> real, bool offscreen_gpu0) {
  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = D3D12_HEAP_TYPE_DEFAULT;
  auto* o = new VResource(this, real->GetDesc(), hp, D3D12_HEAP_FLAG_NONE);
  o->swapchain_buffer_ = true;
  o->r[0] = real;
  D3D12_RESOURCE_DESC d = o->desc_;
  d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  if (offscreen_gpu0) {
    o->real_bb_ = real;
    o->r[0].Reset();
    dev_[0]->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_PRESENT, nullptr,
                                     IID_PPV_ARGS(&o->r[0]));
    o->r[0]->SetName(L"VyrGPU back buffer offscreen [gpu0]");
  }
  for (int g = 1; g < n_; ++g) {
    HRESULT hr = dev_[g]->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_PRESENT, nullptr,
                                                  IID_PPV_ARGS(&o->r[g]));
    if (FAILED(hr)) VLOG("failed to create GPU%d back buffer copy: 0x%08lx", g, (unsigned long)hr);
    o->r[g]->SetName((L"VyrGPU back buffer copy [gpu" + std::to_wstring(g) + L"]").c_str());
  }
  return o;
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
