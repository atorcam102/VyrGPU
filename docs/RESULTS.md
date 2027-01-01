# VyrGPU results (measured on the development machine, 2026-11-27)

Hardware: RTX 5070 Ti 16 GB (PCIe 5.0 x16, CPU root port), RTX 2060 6 GB
(PCIe 3.0 x1, behind the AM5 chipset switch), Ryzen 7 9800X3D (its iGPU is
detected and excluded as UMA), 15 GB RAM, Windows 11, NVIDIA driver 621.24.

Every number below is **MEASURED** unless tagged **ESTIMATED**. Raw data is in
`bench/results/*.json`, and each file names the tool that produced it.

> Measurement hygiene: during the second compute run a game was running on
> the RTX 5070 Ti (72–76% utilisation). That run is
> kept separately as `compute_aggregation_contended.*` and is not used
> for conclusions. All tools now refuse to measure while a GPU is busy
> (`ensure_gpus_idle`, NVML utilisation). `tests/run_all_when_idle.py`
> re-runs the suite automatically once the GPUs have been idle for 60 s.

## 1. Topology and links (`vyr_probe` → `topology.json`)

| | RTX 5070 Ti | RTX 2060 |
|---|---|---|
| PCIe link (live, NVML) | Gen5 x16 (63.0 GB/s theor.) | **Gen3 x1** (0.985 GB/s theor.); PnP property reads Gen1 x1 when idle |
| Upstream | CPU root port | chipset downstream port → chipset upstream port → root port |
| H2D from true system memory | 40.4 GB/s (64%) | **0.80 GB/s (81%)** |
| D2H | 37.6 GB/s | 0.82 GB/s |
| H2D ‖ D2H duplex factor | 1.53 | 1.22–1.5 |
| Local VRAM copy / kernel read | 121 / 773 GB/s | 55 / 297 GB/s |
| UPLOAD heap placement | **in VRAM (BAR)**: +256 MiB local usage, copies at 120 GB/s | system memory |

* Cross-adapter (shared heap, pipelined): GPU0→GPU1 0.79 GB/s, GPU1→GPU0
  0.82 GB/s. Latency for 4 KiB is 0.12 ms. CPU-staged: 0.75 / 0.79 GB/s.
* Direct GPU↔GPU transfers: **not available**. CUDA reports
  `cuDeviceCanAccessPeer = 0` both ways (WDDM), and D3D12
  `CrossNodeSharingTier = 0`, `node_count = 1`.
* Power states (`vyr_diag`): after about 2 s idle an 8 MiB copy to the 2060
  takes 43.6 ms (0.19 GB/s, Gen1-level) instead of 10.6 ms, and the 5070 Ti
  link drops to Gen2. It takes about 300 ms of sustained traffic to recover.
  A small keep-alive keeps the 5070 Ti awake, not the 2060.

## 2. VRAM aggregation (`vyr_vram` → `vram_aggregation.json`, `vram_overcommit.json`)

**Pending two-GPU verification.** The original desktop measurements predate the
allocation, transfer and counter fixes. Run `build/bin/logical_space_checks.exe`
on two idle discrete GPUs to check placement across allocations, transfers,
timestamp batches and kernels over zero to eight words. The kernel checks
compare sums and guard words across a 32-bit index carry.
Then check a sub-MiB page, a partial page and
interleaved pages without overwriting the historical reports.

```powershell
.\build\bin\vyr_vram.exe --sizes 0.00006103515625,0.25006103515625,0.5 --policy interleave --out build/tails.json
```

For each completed run, `gpu_verify_words` must equal twice the allocated
number of 32-bit words. Both `gpu_incomplete_page_passes` and
`gpu_checksum_mismatches` must be zero. The additional counting work
changes the timed verification kernel. Recheck bandwidth and residency
before comparing with the older measurements.

Check allocation sizes, both error counts and the number of bytes sampled
on the host. A missing PCIe rate now yields `pass_data_residency_unknown`
when the data is correct. The corresponding aggregate residency values are
null. A GPU with no pages has null page bandwidth and residency fields.
Data checks alone cannot prove how much memory stayed local.

Memory categories:
* **Physical aggregate:** sum of dedicated VRAM, 21.44 GiB.
* **Allocated:** committed resources.
* **Resident:** estimated from allocated bytes minus pages classified as
  nonlocal by their read bandwidth (< 4× link bandwidth).
* **Replicated:** copies on more than one GPU; 0 in these runs.
* **Virtual accessible:** the logical address range.
* **Paged to RAM:** demoted pages; the host working set confirms it.

| target | GPU0 / GPU1 placement | resident VRAM | paged to RAM | full GPU verify + host spot checks | host working set Δ |
|---|---|---|---|---|---|
| 12 GiB | 12.00 / 0 | 12.00 GiB | 0 | 0 errors | +0.00 GiB |
| 16 GiB | 13.75 / 2.25 | 16.00 GiB | 0 | 0 errors | +0.00 GiB |
| 17 GiB | 13.75 / 3.25 | 17.00 GiB | 0 | 0 errors | +0.00 GiB |
| 18 GiB | 13.75 / 4.25 | **18.00 GiB** | 0 | 0 errors | +0.00 GiB |
| max (auto-calibrated) | 13.75 / 4.75 | **18.50 GiB** | 0 | 0 errors | +0.00 GiB |
| 19, 20 GiB | — | skipped by the old placement limits in this run | | | |
| 20 GiB overcommit | 14.75 / 5.25 | 19.25 GiB | 0.75 GiB (GPU0) | 0 errors | +0.76 GiB |

* Every page on the 2060 reads at 210–290 GB/s on the GPU, which is
  impossible over its 0.98 GB/s link. The data is **physically in the 2060's
  VRAM**.
* 18.5 GiB resident is more than the 5070 Ti's 15.62 GiB of physical VRAM.
* Gotchas found:
  * DXGI `CurrentUsage` kept reporting the demoted pages as local, so only
    the bandwidth check exposed the demotion.
  * The process commit charge grows 1:1 with VRAM allocations (pagefile
    backing reservation) while the working set stays at +0. The aggregate
    VRAM is therefore also bounded by the system commit limit.
* A single allocation per page means "one logical range spread over
  two devices" (VyrGPU logical space). It is not one D3D12 resource visible to
  any application. The transparent layer mirrors resources instead
  (section 4).

The original `max` log shows a MEASURED 19.25 GiB allocation with an
ESTIMATED 512 MiB of slow pages on GPU0. The old retry removed those
512 MiB plus another 256 MiB and stopped at 18.5 GiB. It never tried
18.75 GiB as a standalone placement. The separate 20 GiB overcommit
test used a different split. Neither experiment establishes a hard limit.

### Capacity search on one GPU

Separate hardware, 2027-01-02. NVIDIA GeForce RTX 4050 Laptop GPU,
PCIe 4.0 x8, driver 610.74, Windows build 26300. The idle guard passed.
DXGI reported 5923 MiB dedicated and a 5155 MiB budget at startup
(MEASURED). See [the four tool reports](../bench/results/vram_capacity_4050/).
The table gives MEASURED allocation sizes with correct data. Local
residency is ESTIMATED from read bandwidth in every row.

| Report | Options after `--sizes max` | Reserve per GPU | Checked allocation | Consecutive final passes |
|---|---|---:|---:|---:|
| `base.json` | pre-change build at `eafe4b4` | 256 MiB | 4864 MiB | 1 |
| `budget.json` | default | 256 MiB | 4880 MiB | 2 |
| `physical.json` | `--probe-physical` | 256 MiB | 5648 MiB | 2 |
| `edge.json` | `--probe-physical --reserve-mb 64` | 64 MiB | 5808 MiB | 2 |

With the same 256 MiB reserve, finer rounding recovered 16 MiB and
the optional probe found another 768 MiB. The smaller reserve is a
separate experiment. At 5824 MiB the slowest page read at 12.53 GB/s
and process working set grew by 192 MiB. At 5808 MiB the two final
minima were 187.31 and 187.37 GB/s, with zero GPU or host data errors
(MEASURED). This result does not predict the desktop's capacity.

For a new two-GPU check, close GPU workloads first. Probing above
budget can cause paging and stalls. Keep the reports separate.

```powershell
.\build\bin\vram_capacity_checks.exe
.\build\bin\vyr_vram.exe --sizes max --out build/budget.json
.\build\bin\vyr_vram.exe --sizes max --probe-physical --out build/physical.json
py -3 tests/check_vram_report.py --min-gpus 2 build/budget.json build/physical.json
```

## 3. Aggregated compute (`vyr_compute`)

Clean warm run v1 (`compute_aggregation_warm_v1.log`, 2 Mi-item chunks).
Wall time includes all transfers and synchronization. Every run was verified:
CPU reference checksum, 1 M random samples or full compare.

| workload | 5070 Ti alone | 2060 alone | best two-GPU strategy | result |
|---|---|---|---|---|
| resident_hash (compute bound, data stays on GPU) | 10.94 ms | 36.68 ms | bandwidth-aware 9.22 ms | **1.19× faster** (model predicted 1.20×) |
| host_hash_i64 (transfer bound) | 6.61 ms | 226 ms | bandwidth-aware → GPU0 only | 2060 would make it 10× slower; scheduler declines it |
| host_hash_i1024 | 21.0 ms | 229 ms | guarded dynamic → GPU0 only | no gain at x1 |
| host_axpy (pure bandwidth) | 36.4 ms | 685 ms | guarded dynamic → GPU0 only | no gain at x1 |
| dag (full 8 MiB dependency) | — | — | dependency-aware → GPU0 only | each crossing costs ~10.5 ms at x1 |

Observations:
* Calibration without warm-up mis-measured the 2060 by 2–3×: link and clocks
  were in a power-saving state. Calibration now always warms up.
* Equal / proportional splits that ignore bandwidth are 3–20× slower on
  transfer-bound loads. The bandwidth-aware and guarded strategies never lose
  more than noise against the best single GPU.
* Contended run (5070 Ti busy with a game, *not* used for conclusions):
  dynamic scheduling moved work to the idle 2060 and finished 1.5–2.3× faster
  than the contended 5070 Ti alone. Adaptive scheduling also helps when the
  primary GPU is shared.

### Clean run v2 (`compute_aggregation.json`, `run_all.log` excerpt)

Settings: GPUs idle (guard passed), adaptive chunk size (about 64 chunks),
pipeline fill/drain in the model, warm-up before every timed run, median of
3 runs. Every run was verified.

| workload | 5070 Ti alone | 2060 alone | best two-GPU strategy | speed-up | model |
|---|---|---|---|---|---|
| resident_hash | 11.40 ms | 37.20 ms | proportional 9.07 ms (77/23 split) | **1.26×** | 1.28× |
| host_hash_i64 | 8.95 ms | 217 ms | bandwidth-aware: GPU0 only | 1.03× (noise) | 1.00× |
| host_hash_i1024 | 22.42 ms | 222 ms | bandwidth-aware: GPU0 only | 1.00× | 1.00× |
| host_hash_i8192 | 44.75 ms | 156 ms | guarded dynamic 40.98 ms (78/22) | **1.09×** | 1.19× |
| host_axpy | 19.27 ms | 680 ms | bandwidth-aware: GPU0 only | 1.00× | 1.00× |
| dag_full (8 MiB dependency) | 22.72 ms | — | dependency-aware: GPU0 only | 1.00× | — |
| dag_halo (64 KiB dependency) | 22.41 ms | — | dependency-aware 19.84 ms (27/5 chunks, 2 crossings) | **1.13×** | 1.27× |

Conclusions from v2:
* Two GPUs win when the data stays where it is computed: resident work,
  compute-heavy chunks, small halos.
* Transfer-bound work never wins over x1. The bandwidth-aware scheduler
  detects this and leaves the 2060 out. Naive splits (equal, proportional)
  are 2–35× slower there.
* The model overestimates gains where host transfers mix with compute
  (i8192: predicted 1.19×, measured 1.09×). Contention on the shared
  host-memory path is not modelled yet.

## 4. Transparent virtual GPU (`layer/`, `tests/run_layer_bench.py`)

Unmodified plain-D3D12 test program (`dx12_spin`), 240 frames, the app's own
capture of frame 201 (`layer_correctness_smoke.json`):

| configuration | adapter the app selected | frames GPU0 / GPU1 | image hash | ms/frame* |
|---|---|---|---|---|
| native | NVIDIA GeForce RTX 5070 Ti | — | 22b42c91625f54d0 | 0.41 |
| VyrGPU primary | **VyrGPU Virtual Graphics Adapter (21950 MiB)** | 240 / 0 | 22b42c91625f54d0 | 0.67 |
| VyrGPU AFR "1" | VyrGPU Virtual Graphics Adapter | 1 / 239 | 22b42c91625f54d0 | 4.71 |
| VyrGPU AFR "0,1" | VyrGPU Virtual Graphics Adapter | 120 / 120 | 22b42c91625f54d0 | 2.38 |
| VyrGPU broadcast | VyrGPU Virtual Graphics Adapter | both execute all | 22b42c91625f54d0 | 0.55 |

\* Light frames, measured while a game was running on GPU0: indicative only.

**Clean runs, GPUs idle.**

Light frames (`layer_overhead.json`, load 0, 600 frames): native 0.086 ms,
VyrGPU primary 0.180 ms. That is **0.094 ms/frame of virtualization
overhead** (mirrored recording + translation + upload sync), MEASURED. With
frames this light any frame on the 2060 is bound by the 4.6 ms copy over x1,
so AFR loses: "0,1" runs at 2.33 ms/frame. `layer_afr.json` and
`layer_afr_heavy.json` (loads 4 000 and 16 000) were still under 0.3 ms on
the 5070 Ti and show the same thing.

GPU-bound frames (`layer_afr_gpubound_long.json`, load 600 000, 400 frames,
about 9 ms per frame on the 5070 Ti):

| configuration | frames GPU0 / GPU1 | fps | vs native |
|---|---|---|---|
| native RTX 5070 Ti | — | 112.1 | 1.000× |
| VyrGPU primary | 400 / 0 | 109.7 | 0.979× (virtualization overhead) |
| VyrGPU AFR 3:1 | 300 / 100 | 121.1 | 1.080× |
| **VyrGPU AFR 4:1** | 320 / 80 | **127.8** | **1.140×** |
| VyrGPU AFR 5:1 | 334 / 66 | 118.4 | 1.056× |
| VyrGPU broadcast | both execute all | 36.7 | 0.327× |

The first run with 120 frames (`layer_afr_gpubound.json`) gave 120.1 vs
107.6 fps for AFR 4:1 (+11.6%) and 30.4 fps with every frame on the 2060
(32.9 ms per frame, copy included). Images were identical to native in every
configuration. **An unmodified D3D12 application ran 14.0% faster with the
RTX 2060 added than on the RTX 5070 Ti alone.** The ideal weighted-AFR gain
from the measured per-GPU frame times is 1 + 8.9/32.9 ≈ 1.27×. The remaining
gap is frame-pacing granularity (a fixed pattern instead of adaptive
weighting) and the copy over the x1 link.

* Frame 201 was executed **by the RTX 2060** and is pixel-identical to the
  native RTX 5070 Ti frame.
* With light frames, frames rendered on the 2060 are bound by the
  cross-adapter copy of the finished frame. At 1280×720×4 B = 3.7 MB over
  0.8 GB/s that is ≈ 4.6 ms, consistent with the 4.71 ms all-on-GPU1 result.

### 4a. Adaptive AFR (`VYR_AFR=auto`, default) (`layer_afr_auto_gpubound.json`, `layer_auto_light.json`)

How it works:
1. GPU timestamps measure the cost of each frame on each GPU, with the
   cross-adapter copy included. After warm-up only 1 frame in 8 is timed.
2. Frames are shared in proportion to measured throughput, spread by error
   diffusion.
3. The secondary GPUs' share is then tuned by hill climbing on the actual
   present rate.
4. A GPU below a 4% share is left out and re-probed every 240 frames.

GPU-bound frames, 1200 frames (MEASURED):

| configuration | frames GPU0 / GPU1 | fps | vs native |
|---|---|---|---|
| native RTX 5070 Ti | — | 115.3 | — |
| fixed 3:1 | 900 / 300 | 123.7 | +7.3 % |
| **fixed 4:1** (hand-tuned best) | 960 / 240 | **131.6** | **+14.1 %** |
| fixed 5:1 | 1000 / 200 | 119.4 | +3.6 % |
| **auto** (no tuning) | 952 / 248 | **128.6** | **+11.5 %** |

Light frames, 600 frames: auto keeps the 2060 almost unused (594 / 6
frames) and runs at 0.183 ms/frame. The fixed "0,1" pattern takes
2.36 ms/frame. Images were identical to native in every run.

Auto is 2.3% below the best hand-tuned pattern: the hill climbing still
oscillates slightly around the optimum. It is the default because it never
needs per-application tuning and it never makes light workloads slower.

### 4c. Newer D3D12 interfaces (`layer_modern_api.json`)

The virtual device now exposes `ID3D12Device1..14` and
`ID3D12GraphicsCommandList1..10`, plus `Resource1/2`, `Heap1` and `Fence1`,
up to the highest version every physical device supports.
`dx12_spin --modern` renders the same scene through:
- `ID3D12Device2::CreatePipelineState` (pipeline state stream);
- `ID3D12Device4::CreateCommandList1`;
- `ID3D12Device8::CreateCommittedResource2`;
- `ID3D12GraphicsCommandList4` render passes;
- `ID3D12GraphicsCommandList7` enhanced barriers. Both GPUs reported
  support, both natively and through VyrGPU.

| configuration | frames GPU0 / GPU1 | image hash | result |
|---|---|---|---|
| native (modern path) | — | 22b42c91625f54d0 | same image as the classic path |
| VyrGPU primary / AFR "1" / AFR "0,1" / auto / broadcast | 300/0, 1/299, 150/150, 294/6, both | 22b42c91625f54d0 | ✅ all identical, all exit 0 |

API coverage measured by `tools/api_coverage.py`:
- Direct3D 12 went from 113/277 (40.8%) to **158/277 (57.0%)**;
- the newer versions alone are 45/69 (65.2%);
- D3D12 + DXGI combined is 233/425 (54.8%).

Unsupported features (raytracing, work graphs, meta commands, protected
sessions, tiled resources, sampler feedback) are marked `VYR_STUB`. They
return `DXGI_ERROR_UNSUPPORTED` and `CheckFeatureSupport` reports them as
unavailable.

**Build-system finding (fixed).** With a localized (Spanish) MSVC, Ninja did
not record header dependencies. After a header change, `vlist.cpp` was not
recompiled, two different `VList` layouts ended up in one DLL, and a call
jumped to address 0. `build.cmd --fresh` now reconfigures, and header
dependencies were verified with `ninja -t deps` and `ninja -n` after touching
a header. Every result in this section comes from a clean rebuild
(`--clean-first`). The GPU-bound AFR numbers were re-measured on it: native
115.1 fps, auto 128.3 fps, 4:1 132.7 fps, consistent with section 4a.

### 4d. First real engine: a commercial Unity 6 game (`real_app_unity.json`)

Application: **Supermarket Simulator** (Unity 6000.3.6f1, Steam build).
The executable and data are unmodified; it runs from a copy of the install
folder with the four layer DLLs next to the `.exe`, and `-force-d3d12` is
used.

The Unity player log reports:
- `Direct3D 12 [level 12.2]`
- **`Renderer: VyrGPU Virtual Graphics Adapter (ID=0x1)`**
- `VRAM: 21950 MB`, `App VRAM Budget: 20414 MB`

The engine sees and budgets more memory than the RTX 5070 Ti has alone.

| run (MEASURED, about 40 s each) | frames | RTX 5070 Ti / RTX 2060 | frame captured from the RTX 2060 |
|---|---|---|---|
| auto (default) | 17,528 | 17,486 / 42 | — (menu frames take ~0.02 ms on GPU0, so auto keeps the 2060 out apart from probes) |
| AFR 0,1 | 4,033 | 2,017 / 2,016 | frame 601, splash screen: correct |
| AFR 0,1 | 4,643 | 2,322 / 2,321 | frame 3501, **main menu with the 3D street scene, lighting and UI: correct** |
| primary | 18,464 | 18,464 / 0 | — |

The captures were checked visually and are not published (third-party
content). The game ran without errors in every mode. Two non-fatal messages
come from Unity's optional paths: DirectML not created, and pipeline
libraries reported unsupported, which is VyrGPU's documented answer.

What this game required, now part of the layer:
1. **D3D11On12.** Unity creates a D3D11 device on top of its D3D12 device,
   and D3D11On12 needs runtime internals. A new app-local `d3d11.dll`
   forwarder (51 exports, same names and ordinals) builds it on GPU0's
   physical device and queues. Its D3D11 work runs on GPU0 only.
2. **Runtime-internal interfaces.** `d3d11.dll` asked the virtual adapter
   for private DXGI interfaces. Such queries are answered by the GPU0
   physical object, but only when the caller is a Windows graphics runtime
   module. The application still gets `E_NOINTERFACE`.
3. **Agility SDK redistributable missing in the install.** The game exports
   `D3D12SDKPath=.\D3D12\`, but that folder was empty, so native D3D12
   failed with `0x887E0003` and Unity fell back to D3D11. In the copy, the
   official `D3D12Core.dll` 1.618.3 was added (Microsoft NuGet package);
   the user's Steam install was not touched.

**Frame rate, RTX 5070 Ti alone vs VyrGPU** (MEASURED, main menu 3D street
scene, 1920×1080 full screen, quality ALTA, game fps limit "Ilimitado",
V-Sync off, 60 s per run, mean after 25 s):

| configuration | fps | vs 5070 Ti alone | frames 5070 Ti / 2060 | GPU busy 5070 Ti / 2060 |
|---|---|---|---|---|
| RTX 5070 Ti alone (`VYR_MODE=native`) | 239.97 | — | all / 0 | 12 % / 0 % |
| VyrGPU, adaptive AFR (default) | 235.75 | **−1.8 %** | 13,647 / 33 | 14 % / 2 % |
| VyrGPU, AFR `0,0,0,0,1` | 238.68 | **−0.5 %** | 10,944 / 2,736 | 13 % / 52 % |

There is no gain in this scene, and none is possible: the game stops at
exactly 240 fps, the display refresh, although it presents with
SyncInterval 0 and `DXGI_PRESENT_ALLOW_TEARING` (logged by the layer). The
cap is the game's own frame limiter, and the RTX 5070 Ti is only 12 % busy
at the cap. A second GPU can only help when the first one is the
bottleneck. What the table does show is the cost of the virtualization in a
real engine: 0.5–1.8 %. The RTX 2060 really renders one frame in five in the
fixed-pattern run, and the picture stays correct. The same result was
measured at quality BAJA, windowed, and with the new `VYR_TEARING=1` knob:
native 239.97–239.99 fps, VyrGPU 235.5–239.5 fps.

**Gameplay could not be measured with this game.** Loading the save
("Continuar") under `-force-d3d12` hung the RTX 5070 Ti twice, with the GPU
alone:
- once with the layer in native mode;
- once with no VyrGPU DLL in the folder at all.

Each time:
- Unity logged `Device removed reason (887a0006)`, which is `DXGI_ERROR_DEVICE_HUNG`;
- Windows logged `nvlddmkm` event 153.

The game's D3D12 path is not stable in gameplay on this system, independently
of VyrGPU. Its default renderer is D3D11, which VyrGPU does not virtualize.
In-game D3D12 runs were stopped to avoid more GPU resets. The save files
were write-protected during the tests and verified byte-identical
afterwards. A GPU-bound gameplay measurement needs another D3D12 title.

### 4e. Unreal Engine 5 game on the virtual adapter (`real_app_unreal.json`)

Application: **Terroro** (Unreal Engine 5, Steam build, unmodified). It
runs from a copy of the install folder with the layer installed next to
`Terroro-Win64-Shipping.exe` by `vyr_manager`. Only the main menu could be
tested, because the game window could not be driven.

**Correction.** An earlier version of this section said that the engine
bypasses the app-local `d3d12.dll` and resolves `D3D12CreateDevice` from
System32. That was an inference, and it was wrong. The game starts in
**D3D11** by default and never calls `D3D12CreateDevice`. Launched with
`-dx12`, it calls `D3D12CreateDevice` through the app-local DLL like any
other application, and gets the VyrGPU virtual device. No interception is
needed.

Three layer bugs stopped the game on the virtual adapter. All three are fixed:
1. **Crash while probing adapters.** Unreal probes the physical adapters as
   well. `native_adapter_of()` used `dynamic_cast` on any adapter, and RTTI
   on a foreign COM object reads its vtable (access violation in
   `__RTDynamicCast`). The cast now runs only on VyrGPU wrappers.
2. **Fatal error in `SetVideoMemoryReservation`.** The virtual adapter
   reports the summed `AvailableForReservation` of both GPUs, and Unreal
   reserves that amount. The layer sent the whole request to GPU0, which
   returned `E_INVALIDARG`. The request is now split across the GPUs in
   proportion to each GPU's reservable memory.
3. **Missing UI in the RTX 2060's frames.** In AFR, a command list runs
   only on its frame's GPU. Unreal records uploads (UI vertex buffers, font
   atlas) in the same lists as its draws. Data uploaded in an RTX 5070 Ti
   frame therefore never reached the RTX 2060: its frames showed the
   animated background without the logo, buttons or flags.
   - Lists that only copy data now run on every GPU.
   - For lists that mix draws and copies, the other GPUs replay the copies
     and barriers, never the draws.
   - Captured frame 1203, rendered by the RTX 2060, now shows the full menu,
     matching the RTX 5070 Ti's frame 1202.
   - `dx12_spin`, the five Microsoft samples and the Unity game still give
     identical or correct images.

Menu frame rate with `-dx12` (MEASURED, 60 s runs, GPUs idle beforehand;
the menu presents with V-Sync, so 60 fps is the cap):

| configuration | mean fps | min–max | GPU0 / GPU1 busy | frames GPU0 / GPU1 |
|---|---|---|---|---|
| RTX 5070 Ti alone (`VYR_MODE=native`) | 60.00 | 59.97–60.05 | 12 % / 0 % | – |
| VyrGPU, adaptive AFR (default) | 59.82 | 56.75–61.96 | 11 % / 16 % | 3029 / 91 |
| VyrGPU, fixed AFR `0,0,0,1` (45 s) | 60.00 | 59.96–60.03 | 10 % / 32 % | 1800 / 600 |

The scene is capped and light, so no gain is possible. With this little
work, the adaptive scheduler keeps the RTX 2060 almost idle. The fixed
pattern shows that the RTX 2060 renders a quarter of the frames correctly at
full rate. With replay enabled, 2414 lists (138058 commands) were replayed.

Still open: gameplay and a GPU-bound Unreal scene.

### 4f. Vulkan shim, stage 1 (`vulkan_stage1.json`)

Unmodified `vulkaninfo` and `vkcube` from the Vulkan SDK 1.4.363, run with
the app-local `vulkan-1.dll` (MEASURED):

- Natively the loader lists the RTX 5070 Ti, the AMD integrated GPU and the
  RTX 2060. Through the shim it lists **"VyrGPU Virtual Graphics Adapter"**
  and the integrated GPU, which is not a member.
- Device extensions: 295 on the RTX 5070 Ti, 286 on the RTX 2060, and 286 on
  the virtual device (the intersection).
- Boolean capabilities reported `true` by `vulkaninfo`:
  - 449 on the RTX 5070 Ti, 440 on the RTX 2060, 440 on both;
  - none of the common ones is lost on the virtual device;
  - two remain `true` on the virtual device although the RTX 2060 lacks
    them. They are properties, not features
    (`meshAndTaskShaderDerivatives`,
    `primitiveFragmentShadingRateWithMultipleViewports`). Stage 1 does not
    intersect extension property structs yet.
- `vkcube --c 600` selects "VyrGPU Virtual Graphics Adapter", renders 600
  frames and exits with code 0, as it does natively. The shadow device on
  the RTX 2060 is created and destroyed cleanly.

At this stage every Vulkan command runs on the RTX 5070 Ti, so there is no
speed-up and none is claimed.

### 4g. Vulkan shim, stage 2: object mirroring (`vulkan_stage2.json`)

`VYR_MODE=broadcast` mirrors every Vulkan object on the other member GPUs
and runs every submission on all of them. It is a correctness stage: no
speed-up is expected or claimed.

It was run twice:
- First, while the RTX 2060 was off the bus after a reboot, with the AMD
  integrated GPU as second member (test option `VYR_VK_INTEGRATED=1`). This
  is a cross-vendor test: different queue families, memory types and driver.
- Then with the RTX 2060 reconnected.

`vk_spin` renders 30 offscreen frames (MEASURED):
- what it exercises: staging uploads, a persistently mapped coherent
  uniform buffer, push constants, a descriptor update template and a
  readback of every frame;
- `VYR_VK_VERIFY=1` makes the shim hash the twin's copy of every readback.

| run | last frame hash | run hash (30 frames) |
|---|---|---|
| RTX 5070 Ti alone | `b080d4429e10caab` | `5a18f49e3146543f` |
| AMD integrated GPU alone | `5e8cef9c19e5ad6b` | `dcf4cd78e4214a61` |
| VyrGPU broadcast, GPU0 (what the application reads) | `b080d4429e10caab` | `5a18f49e3146543f` |
| VyrGPU broadcast, GPU1 twin readback | `5e8cef9c19e5ad6b` | `dcf4cd78e4214a61` |

**With the RTX 2060 reconnected** (RTX 5070 Ti + RTX 2060, GPUs idle,
MEASURED):
- natively, both GPUs render the same 30 frames (run hash
  `5a18f49e3146543f`);
- in broadcast, all 32 mapped readbacks are identical between the two GPUs,
  with 0 differences;
- `vkcube` ran 600 frames with swapchain twins on the RTX 2060 and exited
  cleanly.

Each GPU produces, inside the mirror, exactly the frames it produces on its
own, in all 30 frames. The two vendors' images differ from each other (for
example, float-to-UNORM rounding of the clear colour). Cross-vendor results
are therefore compared with each GPU's own native output.

`vkcube` ran 600 frames in broadcast mode and exited cleanly:
- the swapchain got three twin images on the member GPU;
- acquire and present semaphores were mirrored;
- no untranslated handle and no member-GPU failure was logged.

Time for 30 frames: 621.8 ms native on the RTX 5070 Ti, 3157.9 ms in
broadcast (MEASURED). Every command runs twice, and every coherent mapping
is copied before each submission.

### 4b. Microsoft DirectX-Graphics-Samples, unmodified (`tests/run_ms_samples.py` → `ms_samples.json`)

Source: github.com/microsoft/DirectX-Graphics-Samples at commit `68a2b1e9`, D3D12HelloWorld.
Built from **unmodified source** with MSBuild (Release x64). The samples ship
the D3D12 Agility SDK 1.618.3 (their own `D3D12Core.dll`), use DXC-compiled
shaders, and delay-load `d3d12.dll`. Each sample ran about 5 s per
configuration with the layer DLLs copied next to the `.exe`. Frame 101 was
captured by the layer from the real swap-chain buffer just before Present.

| sample | primary: frames GPU0/GPU1 | AFR 0,1: frames GPU0/GPU1 | AFR "1": frames GPU0/GPU1 | frame 101 rendered by | identical image in all 3 modes |
|---|---|---|---|---|---|
| D3D12HelloTriangle | 949 / 0 | 478 / 478 | 1 / 834 | GPU1 (RTX 2060) in AFR | ✅ `7cf03d13f76f021c` |
| D3D12HelloFrameBuffering | 967 / 0 | 486 / 486 | 1 / 824 | GPU1 | ✅ `7cf03d13f76f021c` |
| D3D12HelloConstBuffers | 962 / 0 | 471 / 470 | 1 / 806 | GPU1 | ✅ `3303446397eca34c` |
| D3D12HelloTexture | 955 / 0 | 482 / 482 | 1 / 843 | GPU1 | ✅ `fc1d2149b6df8c00` |
| D3D12HelloBundles | 949 / 0 | 475 / 474 | 1 / 837 | GPU1 | ✅ `7cf03d13f76f021c` |

Every sample also ran natively (exit 0). All runs exited normally on window
close.

Two layer fixes came out of this test:
1. The **Agility SDK** runtime (`<app>\D3D12\D3D12Core.dll`) calls
   `CreateDXGIFactory2` from outside System32. Runtime modules are now
   recognised by name as well as by path.
2. **Delay-loaded `d3d12.dll`**: the loader binds a delay-load to an
   already-loaded module with the same name. The layer therefore loads the
   app-local forwarders before the real System32 DLLs.

## 5. PCIe model (`vyr_model` → `pcie_model.json`)

Generated after the clean re-run. Assumption: target-link bandwidth = measured
x1 efficiency (81%) × theoretical bandwidth, capped at the chipset uplink
(PCIe 4.0 x4 ≈ 6.7 GB/s payload) for chipset slots. **ESTIMATED** for x4/x8/x16.

| link | tag | cross-adapter GB/s | 1080p frame copy | 4K frame copy |
|---|---|---|---|---|
| PCIe 3.0 x1 | MEASURED | 0.82 | 10.24 ms | 40.47 ms |
| PCIe 3.0 x4 | ESTIMATED | 3.29 | 2.68 ms | 10.24 ms |
| PCIe 3.0 x8 | ESTIMATED | 6.58 | 1.42 ms | 5.20 ms |
| PCIe 3.0 x16 (chipset slot, uplink-capped) | ESTIMATED | 6.70 | 1.40 ms | 5.12 ms |
| PCIe 4.0 x4 (the board's chipset slot) | ESTIMATED | 6.58 | 1.42 ms | 5.20 ms |

Predicted speed-up of the bandwidth-aware schedule vs the 5070 Ti alone:

| workload | x1 (model) | x1 measured | x4 | x8 | x16* | 4.0 x4 |
|---|---|---|---|---|---|---|
| resident_hash | 1.28× | 1.26× | 1.28× | 1.28× | 1.28× | 1.28× |
| host_hash_i64 | 1.00× | 1.03× | 1.00× | 1.00× | 1.00× | 1.00× |
| host_hash_i1024 | 1.00× | 1.00× | **1.19×** | 1.24× | 1.24× | 1.24× |
| host_hash_i8192 | 1.19× | 1.09× | 1.26× | 1.27× | 1.27× | 1.27× |
| host_axpy | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |

\* Behind the chipset uplink, as on this board.

Measured overheads:
* virtualization: 0.094 ms/frame;
* scheduling/submission: 61.4 µs per chunk;
* cross-adapter synchronization latency: 160 µs (GPU1→GPU0) / 194 µs
  (GPU0→GPU1).

**Answer to "would a better PCIe link help?"** Yes, for specific workloads.
* A x4 link (the board's PCIe 4.0 x4 slot gives about 6.6 GB/s) turns
  medium-intensity host-fed compute from no gain into +19–24%.
* It cuts the per-frame copy of a 2060-rendered 1080p frame from 10.2 ms
  to about 1.4 ms, which matters at 1080p/4K.
* It does **not** help resident or purely bandwidth-bound work: there, the
  2060's compute (about 1/5 of the 5070 Ti) is the limit, not the link.
* Above about 6.7 GB/s the chipset uplink caps every chipset slot. Going
  further needs a CPU-attached slot (x8/x8 bifurcation).
