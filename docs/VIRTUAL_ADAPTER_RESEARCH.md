# Transparent virtual GPU: research and technical route

This document records what was investigated (WDDM, DXGI, D3D12, UMD/KMD,
virtual adapters, cross-adapter resources) and what was proven experimentally
on this machine. "Proven" means demonstrated by code in this repository;
everything else is labelled as analysis.

## 1. How a GPU reaches a D3D12 application on Windows

```
application ──► d3d12.dll / D3D12Core.dll (runtime) ──► vendor UMD (e.g. nvwgf2umx.dll)
      │                                                     │  private command format
      └─► dxgi.dll (adapters, swap chains)                  ▼
                                    dxgkrnl.sys (WDDM scheduler, VidMm) ──► vendor KMD (nvlddmkm.sys)
```

* Each adapter enumerated by DXGI is a WDDM adapter backed by one KMD; the
  D3D runtime loads the UMD named in that adapter's registry key.
* The UMD ↔ KMD contract (allocation private data, command buffer format,
  submission, residency, paging) is **private to each vendor**.

**Consequence (analysis, not assumable away):** a new WDDM adapter cannot
"forward" its UMD/KMD traffic to NVIDIA's drivers. NVIDIA's UMD only works on
top of NVIDIA's KMD and its private data formats. Reusing the official NVIDIA
driver as the physical backend is therefore only possible **above** the
driver: through the public D3D12 API of each physical adapter. That is
exactly the architecture VyrGPU implements.

## 2. Options evaluated for "one logical device"

| Option | Aggregates heterogeneous GPUs? | Transparent to apps? | Needs a signed driver? | Verdict |
|---|---|---|---|---|
| D3D12 linked-node adapter (SLI-style, `GetNodeCount()>1`) | only if the vendor driver links them | yes | vendor | **Not available**: measured `node_count = 1`, `CrossNodeSharingTier = 0` on both GPUs; GeForce RTX 2060 has no SLI |
| D3D12 explicit multi-adapter (cross-adapter heaps, shared fences) | yes, any vendor | no (the app has to be written for it) | no | **Used internally** by VyrGPU as transport |
| CUDA peer-to-peer | — | no | — | **Unavailable**: `cuDeviceCanAccessPeer = 0` both ways (WDDM GeForce) |
| Indirect Display Driver (IddCx) | no: it adds monitors; rendering is done by an existing render adapter chosen by the OS (`IddCxAdapterSetRenderAdapter`) | — | yes (UMDF) | Not a 3D adapter, insufficient |
| GPU paravirtualization (GPU-P, Hyper-V) | no: it partitions one GPU | — | — | Opposite of the goal |
| **User-mode API virtualization layer** (app-local `dxgi.dll`/`d3d12.dll`) | **yes** | **yes, per application, no code changes** | **no** | **Implemented and working** (section 3) |
| WDDM render-only virtual adapter (own KMD + own UMD that executes on physical adapters through D3D12) | yes | yes, system wide, real DXGI enumeration | **yes** (kernel driver signing) | Technically plausible next stage (section 4) |

## 3. What is implemented and proven: VyrGPU layer (user mode)

Files: `layer/` (`vyrgpu.dll` + forwarders `dxgi.dll`, `d3d12.dll`).

* **Deployment:** the three DLLs are copied next to an unmodified `.exe`.
  Windows' standard DLL search order makes that process load them. The layer
  loads the real System32 DLLs by full path. Nothing in the OS is modified;
  no driver is installed; no security mechanism is disabled.
* **Runtime coexistence:** `D3D12Core.dll` itself imports
  `CreateDXGIFactory2` from `dxgi.dll` (verified with `dumpbin /imports`).
  The layer inspects the caller's module and passes calls that come from
  System32 straight to the real DXGI. Only calls coming from the application
  see the virtual adapter. All other dxgi/d3d12 exports are forwarded through
  assembly trampolines with identical names and ordinals.
* **Enumeration:** the application's factory lists
  `VyrGPU Virtual Graphics Adapter` first, with dedicated memory equal to the
  sum of the physical GPUs (21950 MiB). The physical adapters stay listed
  after it, or are hidden with `VYR_HIDE=1`. Its LUID is unique, and
  `QueryVideoMemoryInfo` sums every GPU.
* **Device:** `D3D12CreateDevice` on that adapter returns a `VDevice` that
  owns one real `ID3D12Device` per physical GPU, created through NVIDIA's
  official drivers. Every object is mirrored on every GPU:
  queues, allocators, lists, root signatures, PSOs, heaps, resources,
  descriptor heaps, query heaps and fences.
* **Recording:** each command is recorded into one physical list per GPU, with
  the following translated per GPU: resources, CPU/GPU descriptor handles
  (range maps on descriptor heaps) and GPU virtual addresses (range map on
  buffers).
* **CPU-visible memory:** upload heaps are backed by a write-watched
  (`MEM_WRITE_WATCH`) shadow. Only dirty pages are propagated to every GPU's
  copy before each submission. Readback maps return the data of the GPU that
  executed the last write.
* **Execution / scheduling:** `VYR_MODE=afr` (alternate frame rendering with
  a weighted pattern `VYR_AFR=0,0,1`), `broadcast` (every GPU executes
  everything) or `primary` (virtualization only). Everything submitted before
  the first Present goes to all GPUs, so initial uploads land everywhere.
* **Presentation:** the real swap chain is owned by a dedicated GPU0 present
  queue. GPU0 renders into an offscreen copy, which is copied to the real back
  buffer on present. A frame rendered by GPU *g* is copied through a
  cross-adapter shared heap: the source GPU copies the texture into a
  row-major footprint buffer, GPU0 copies that buffer into the real back
  buffer. The two sides are ordered by cross-adapter shared fences.
* **Fences:** a virtual fence is one physical fence per GPU; its completed
  value is the minimum over GPUs. The GPU0 copy is advanced by the present
  queue, so a completed value also means "presented".

### Experimental findings that shaped the design

1. **Swap-chain buffers must be touched only by the swap chain's queue.**
   Rendering into a real back buffer from a different direct queue of the same
   device removed the device: `GetDeviceRemovedReason = 0x887A002B`
   (`DXGI_ERROR_ACCESS_DENIED`). That is why GPU0 renders offscreen and the
   present queue alone writes the real buffers.
2. **Cross-adapter row-major textures are not supported** on either GPU
   (`CrossAdapterRowMajorTextureSupported = false`), so frames travel as
   buffers with a placed footprint.
3. **Two copy queues on one GPU share one copy engine** (no overlap). H2D on
   the copy queue plus D2H on the direct queue overlap: the duplex factor is
   1.5 on the RTX 2060.
4. **Power management dominates short bursts:** after about 2 s idle the
   drivers drop the 2060 link to Gen1 (a measured 8 MiB copy runs at
   0.19 GB/s) and the 5070 Ti link to Gen2. Recovery needs about 300 ms of
   sustained traffic. NVML still reports Gen3 for the 2060 in that state.
   A 64 KiB keep-alive every 200 ms keeps the 5070 Ti awake but not the 2060.

5. **Agility SDK apps carry their own runtime.** `<app>\D3D12\D3D12Core.dll`
   calls `CreateDXGIFactory2` from outside System32, so runtime modules must
   be recognised by name as well as by path.
6. **Delay-loaded `d3d12.dll` bypassed the forwarder.** The loader binds a
   delay-load to an already-loaded module with the same name, so the layer
   loads the app-local forwarders before the real System32 DLLs.

7. **Engines also talk to D3D11 and D3D11On12.**
   - Unity creates a D3D11On12 device on its D3D12 device. The D3D11 runtime
     queries the adapter for private interfaces.
   - The layer answers those private queries with the GPU0 physical object,
     but only for runtime callers.
   - A `d3d11.dll` forwarder builds D3D11On12 on GPU0. That keeps
     virtualization strict for the application while staying compatible
     with the runtime.

### Proven results (see RESULTS.md)

* An unmodified D3D12 program that knows nothing about VyrGPU (`dx12_spin`,
  plain public API) selects the virtual adapter through normal DXGI
  enumeration and renders through it.
* In AFR mode, 120 of 240 frames were executed by the RTX 2060 and 120 by the
  RTX 5070 Ti; all 120 cross-adapter composites were counted
  (`vyrgpu_stats.json`).
* The frame captured by the application itself (frame 201, rendered by the
  RTX 2060) is **pixel-identical** to the native run on the RTX 5070 Ti
  (hash `22b42c91625f54d0`) in native, primary, AFR, all-on-GPU1 and broadcast
  modes.

### Limitations of the current layer (honest list)

* Only the `ID3D12Device` / `ID3D12GraphicsCommandList` v0 interfaces are
  implemented. Applications that `QueryInterface` for `ID3D12Device1+`,
  `ID3D12GraphicsCommandList1+` (DXR, mesh shaders, enhanced barriers, ...)
  get `E_NOINTERFACE`, which is logged.
* AFR, like SLI/CrossFire AFR, assumes no resource written in frame N is
  read in frame N+1 (temporal effects). Such dependencies would need
  cross-GPU resource synchronization: tracking written resources and copying
  them over the link.
* Not supported: tiled/reserved resources, shared handles,
  `WriteToSubresource`, and VAs embedded in `ExecuteIndirect` argument
  buffers.
* Command recording is duplicated on the CPU for every GPU (virtualization
  overhead, measured). A deferred command stream replayed only for the
  executing GPU would remove the wasted recording.
* Per-application deployment. No system-wide enumeration (section 4).
* Tested with a plain D3D12 program written in this repository and with five
  of Microsoft's official, unmodified DirectX-Graphics-Samples (HelloWorld
  set). All pass in primary, AFR and all-on-GPU1 modes with identical frames.
  The next step is a real-world engine, which needs the newer interfaces.

## 4. Route to native Windows enumeration (system wide)

To appear in *every* process' DXGI enumeration, and in Device Manager, the
virtual adapter must be a WDDM adapter:

* **KMD:** a WDDM render-only driver. Microsoft documents that a render-only
  driver either returns null for every display DDI or reports
  `NumVidPnSources = NumVidPnTargets = 0`, and that render-only devices
  cannot be the primary graphics device on client systems. Display output
  stays with the physical GPU, which matches VyrGPU's present path.
* **UMD:** a D3D12 UMD whose DDI implementation does what `vyrgpu.dll` does
  today. It executes on the physical adapters through their public D3D12 API
  instead of submitting command buffers to its own KMD. Shaders reach a UMD
  as DXIL, so passing them to the physical devices is possible. The D3D12 UMD
  DDI is large, though, and keeping it in step with the runtime is a
  substantial ongoing effort.
* **Blockers:**
  * a kernel driver must be signed by Microsoft (attestation/WHQL);
    test-signing mode would disable a Windows security mechanism, which this
    project forbids;
  * the WDDM scheduler and memory manager would account a "virtual" adapter
    whose real work happens on other adapters, a configuration WDDM was not
    designed for (fences, residency, TDR);
  * no cooperation from NVIDIA is required for this route, because the
    physical GPUs are used through the public API. Cooperation **would** be
    required to go below the API: peer-to-peer DMA between the GPUs, or
    linked-adapter exposure of heterogeneous GPUs.

**Recommendation:** keep the user-mode layer as the reference implementation
until it runs real engines. Then wrap the same logic in a UMD for a
render-only WDDM adapter. That last step depends on Microsoft driver signing.

## Sources (official documentation consulted)

* [WDDM Driver and Feature Caps (render-only drivers)](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/wddm-driver-and-feature-caps)
* [DXGK_DRIVERCAPS](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgk_drivercaps)
* [WDDM 1.2 and Windows 8 (render-only devices)](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/wddm-in-windows-8)
* [IddCxAdapterSetRenderAdapter](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/iddcx/nf-iddcx-iddcxadaptersetrenderadapter)
* [Direct3D 12 multi-adapter systems](https://learn.microsoft.com/en-us/windows/win32/direct3d12/multi-engine)
* [Direct3D 12 swap chains](https://learn.microsoft.com/en-us/windows/win32/direct3d12/swap-chains)
* [D3D12_HEAP_FLAGS (SHARED_CROSS_ADAPTER)](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_flags)
* [Heterogeneous multiadapter sample](https://learn.microsoft.com/en-us/samples/microsoft/directx-graphics-samples/d3d12-heterogeneous-multiadapter-sample-win32/)
