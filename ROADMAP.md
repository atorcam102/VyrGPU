# VyrGPU roadmap

Goal: **VyrGPU Virtual Graphics Adapter**, one logical, accelerated graphics
adapter that unmodified Windows applications use and that is backed by
several physical GPUs.

Status legend: ✅ done and verified · 🟡 partial / prototype · ⏳ queued · ❌ blocked (reason given)

> Starting point (2026-11-27): no previous VyrGPU code or benchmark results
> existed on this machine (`D:\VryGPU` was empty), so everything below was
> built from scratch in this iteration.

## Phase 1 – Platform discovery and transfer model ✅
- ✅ Vendor-neutral PCIe gen/width (PnP), live link (NVML), upstream topology, UMA filtering
- ✅ Measured H2D/D2H (true system memory), local, kernel-read, duplex, cross-adapter, CPU-staged
- ✅ Linear cost model per path; `topology.json`
- ✅ Direct GPU↔GPU capability: none (CUDA P2P = 0, CrossNodeSharingTier 0)
- ✅ Power-state discovery: idle link downshift, 300 ms ramp-up
- ✅ Benchmark hygiene: refuse to measure while another process loads a GPU

## Phase 2 – Real VRAM aggregation ✅
- ✅ Logical address space over pages on any GPU (fill / proportional / interleave)
- ✅ Historical RTX 5070 Ti + RTX 2060 results: 18.5 GiB MEASURED and checked, residency ESTIMATED by bandwidth
- 🟡 Per-GPU search in 16 MiB increments with repeat confirmation. Tested on one RTX 4050 Laptop GPU.
- ⏳ Repeat both budget and physical probes on the RTX 5070 Ti + RTX 2060. Preserve the historical reports.
- 🟡 Replication API exists (`LogicalSpace::replicate`), not yet benchmarked
- ⏳ Run `logical_space_checks` on two GPUs, including partial vectors and guard words, then revalidate
  `vyr_vram` with a partial final page. Check word counts and checksums from both passes.
  Check allocation retries, proportional placement across calls, replica budgets,
  write invalidation, timestamp batches and transfers in both directions.
- ⏳ Migration of hot pages, eviction policy driven by DXGI budget notifications

## Phase 3 – Aggregated processing ✅
- ✅ Verifiable kernels and pipelined per-GPU executor (copy / compute / direct queues)
- ✅ Strategies: single, equal, proportional, greedy dynamic, guarded dynamic, bandwidth-aware, dependency-aware
- ✅ Measured: +19% for compute-bound resident work; scheduler correctly avoids the 2060 for transfer-bound work
- ✅ Clean run v2 (adaptive chunking, fill model, halo DAG): resident 1.26×, compute-heavy 1.09×, halo DAG 1.13×
- ⏳ Online cost re-estimation in the guarded queue (currently model-seeded)

## Phase 4 – Transparent virtual GPU 🟡 (strategic)
- ✅ Research: WDDM/UMD/KMD, DXGI, multi-adapter, IDD, GPU-P (`docs/VIRTUAL_ADAPTER_RESEARCH.md`)
- ✅ User-mode layer: app-local `dxgi.dll` + `d3d12.dll` → `vyrgpu.dll`, real DLLs untouched
- ✅ "VyrGPU Virtual Graphics Adapter" in application DXGI enumeration (21950 MiB, own LUID)
- ✅ Mirrored D3D12 device: resources, descriptors, PSOs, fences, queues on both GPUs
- ✅ AFR / broadcast / primary execution; cross-adapter frame compositing; parallel present queue
- ✅ Unmodified D3D12 program rendered by both GPUs, pixel-identical to native
- ✅ GPU-bound rendering faster than the RTX 5070 Ti alone: 127.8 vs 112.1 fps (+14.0%, AFR 4:1)
- ✅ Adaptive AFR (default): GPU-timestamp weighting + present-rate hill climbing; +11.5% with no tuning, light loads keep the 2060 out
- ⏳ Close the gap between adaptive AFR (+11.5%) and the hand-tuned optimum (+14.1%); ideal for this pair ≈ 1.27×
- ✅ Proof with Microsoft's official DirectX-Graphics-Samples, unmodified: 5 HelloWorld samples (Agility SDK 1.618, delay-loaded d3d12) rendered alternately by both GPUs, identical frames in every mode
- ✅ Interfaces `ID3D12Device1..14`, `ID3D12GraphicsCommandList1..10`, `Resource1/2`, `Heap1`, `Fence1` (45/69 methods; PSO streams, render passes, enhanced barriers verified identical on both GPUs)
- ⏳ Remaining `VYR_STUB` features: raytracing/state objects, work graphs, tiled resources, sampler feedback, pipeline libraries, shader cache sessions
- ✅ First real engine: a commercial Unity 6 game (D3D12, unmodified) runs on "VyrGPU Virtual Graphics Adapter" (21950 MB); the RTX 2060 renders its frames correctly in AFR (2,322 / 2,321 frames)
- ✅ D3D11On12 support (app-local `d3d11.dll` forwarder, GPU0) and runtime-internal interface delegation
- ✅ Real-game frame-rate comparison (Unity 6 main menu): RTX 5070 Ti alone 239.97 fps, VyrGPU 238.68 fps (AFR 4:1) / 235.75 fps (adaptive), MEASURED; no gain because the game caps at 240 fps with the 5070 Ti 12 % busy; virtualization cost 0.5–1.8 %
- ✅ `VYR_MODE=native` single-GPU baseline with the same fps logging; `VYR_TEARING=1` benchmark knob
- ⏳ GPU-bound gameplay measurement in a real D3D12 game (Supermarket Simulator's D3D12 path hangs the GPU in gameplay natively, without VyrGPU); D3D11On12 work mirrored to secondary GPUs
- ⏳ D3D11 virtualization (most games default to D3D11, which runs on one GPU today)
- ✅ Agility SDK device creation virtualized: `D3D12GetInterface` → `ID3D12SDKConfiguration1::CreateDeviceFactory` → `ID3D12DeviceFactory::CreateDevice` (verified with `dx12_spin --device-factory`)
- ✅ Native-mode frame counting for engines that create swap chains through `adapter->GetParent()`
- ✅ Second engine: an Unreal Engine 5 game (Terroro, launched with `-dx12`) runs on "VyrGPU Virtual Graphics Adapter"; the RTX 2060 renders its frames correctly in AFR (menu, 1800 / 600 frames at 60 fps). An earlier note said UE5 bypasses the app-local `d3d12.dll`: wrong, the game starts in D3D11 by default
- ✅ AFR data consistency: data-only submissions run on every GPU; copies and barriers of mixed lists are replayed on the other GPUs
- ✅ `vyr_manager`: GPU detection, Steam/Epic scan (engine, graphics APIs, anti-cheat), per-application enable/disable with a file manifest; layer settings from `vyrgpu.ini`
- ⏳ GPU-bound Unreal scene and gameplay measurement
- ⏳ `vyr_manager` GUI and installer package; Blender Cycles and AI runtime configuration (multi-GPU natively supported there)
- 🟡 Vulkan: app-local `vulkan-1.dll` shim, stage 1 ✅. The two discrete GPUs show as one "VyrGPU Virtual Graphics Adapter" with intersected features, extensions and limits. A shadow device is created on GPU1, and `vkcube` and `vulkaninfo` run unmodified. All work still executes on GPU0
- ✅ Vulkan stage 2 (`VYR_MODE=broadcast`): every object is mirrored on the other GPUs with per-type handle maps, and every submission runs on all of them.
  - Generated from `vk.xml`: 585 core device commands and 1166 struct translators, with queue family and memory type indices and pNext chains translated.
  - Verified with `vk_spin`: each GPU's frames inside the mirror are identical to its native frames (30 / 30).
  - `vkcube` runs 600 frames with swapchain twins.
  - Tested with the RTX 2060 (32 / 32 readbacks bit-identical to the RTX 5070 Ti) and, cross-vendor, with the AMD integrated GPU.
- ⏳ Vulkan stage 3: AFR with cross-GPU present, data replay as in D3D12
- ⏳ Vulkan: intersect extension property structs (two booleans differ today)
- ⏳ Vulkan: dirty-range tracking for coherent mapped memory (today copied whole before every submission)
- ⏳ Deferred command stream: record once, replay only on the executing GPU (removes the duplicated CPU recording)
- ⏳ Inter-frame dependency tracking for AFR: resources *rendered* in frame N on one GPU and read later (uploads and copies are already kept consistent)
- ⏳ Split-frame / per-pass distribution (non-AFR) using the scheduler's cost model
- ❌ System-wide enumeration as a WDDM adapter: needs a render-only KMD + UMD and **Microsoft kernel driver signing** (test-signing would disable a Windows security mechanism; not allowed)

## Phase 5 – Bottleneck evaluation ✅
- ✅ `vyr_model`: link table, compute projections, AFR projections, overhead decomposition
- ✅ Final numbers from the idle re-run (`pcie_model.json`): x4 link would turn host-fed compute from 1.00× into 1.19–1.24×

## Hardware-dependent items
- The 2060's x1 link (0.8 GB/s) bounds transfer-heavy work and frame compositing.
  The PCIe 4.0 x4 chipset slot would give ≈4× (ESTIMATED).
- No peer-to-peer DMA between the GPUs on this platform: every cross-GPU byte
  goes through system RAM.
