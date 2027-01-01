# VyrGPU architecture

*Multiple physical GPUs. One logical device.*

```
                   unmodified D3D12 application
                               │  (DXGI / D3D12 public API)
          ┌────────────────────▼─────────────────────┐
          │ layer/  vyrgpu.dll  (+ dxgi.dll, d3d12.dll forwarders)
          │  VFactory ─ VAdapter "VyrGPU Virtual Graphics Adapter"
          │  VDevice ─ VQueue / VList / VResource / VFence / VSwapChain
          │  frame scheduler (AFR / broadcast / primary)
          │  translation maps: resources, descriptors, GPU VAs
          │  upload shadows (write watch), readback routing
          │  cross-adapter composite (shared heap + shared fences)
          └───────┬──────────────────────────┬───────┘
                  │ D3D12 API                │ D3D12 API
       ┌──────────▼─────────┐     ┌──────────▼─────────┐
       │ NVIDIA UMD/KMD     │     │ NVIDIA UMD/KMD     │   official, unmodified drivers
       │ RTX 5070 Ti (GPU0) │     │ RTX 2060 (GPU1)    │
       └──────────┬─────────┘     └──────────┬─────────┘
           PCIe 5.0 x16                PCIe 3.0 x1 (behind AM5 chipset)
                  └────────── system RAM ────┘  (cross-adapter heaps live here)

          src/core/  vyr_core.lib  (used by the tools and future runtime)
            gpu        physical devices, queues, sysmem buffers, idle guard
            pci        PCIe link (PnP + NVML live), topology chain, CUDA P2P probe
            topology   transfer measurements, link cost model, CrossAdapterChannel
            logical_space  64-bit logical address space over pages on any GPU
            host_memory    one host allocation imported into every device
            scheduler      cost model + equal / proportional / bandwidth-aware splits
            compute        verifiable kernels (fill, verify, hash, axpy, reduce)
```

## Components

### Topology and link detection (`src/core/pci.*`, `topology.*`, `tools/vyr_probe`)
* DXGI adapter → PnP node through the D3DKMT adapter address (bus/device/function);
  link generation/width from `DEVPKEY_PciDevice_*` (vendor neutral), live
  link from NVML when available. PnP values can show the idle state, for
  example Gen1 on the 2060. Each refresh clears the old live state. Link
  rates require a complete generation and width pair from the same source.
  Unrecognized rates return zero and cannot be used to scale measurements.
  The idle guard requires a utilization reading for NVIDIA devices and warns
  when it cannot check other vendors.
* Upstream chain (root port, chipset switch), D3D12 caps, CUDA peer matrix.
* Measured paths, each fitted to `t = latency + bytes/bandwidth`:
  * H2D/D2H from **guaranteed system memory** (CUSTOM heap, L0), because the
    driver places UPLOAD heaps in BAR VRAM on the 5070 Ti;
  * local copy, kernel read bandwidth, duplex factor;
  * cross-adapter (pipelined shared-heap channel) and CPU-staged paths for
    every GPU pair.
* No constant assumes x1: a different slot only changes the measurements.
* `vyr_probe` assigns a different data pattern to each source. It checks
  the local verification counter and the final full buffer from each
  cross-adapter and CPU-staged series. Verification and destination resets
  are outside copy timings. Each check covers the last buffer of the series.

### Measurement reports and projections

`vyr_compute --topology <path>` reads a specific probe report. A present
profile must match the enumerated GPU names, order and known PCI addresses.
The estimated PCIe fallback applies only when the default profile is absent.
The guarded schedule keeps the worker with the lowest estimated chunk cost
eligible until the queue is empty. The tool checks the submitted chunk and
item totals on every repetition and reports verification failures on exit.
The timing array preserves repetition order. `median_repetition` is the
one-based index of the selected sample, using the upper median for even
counts and stable ordering for ties. Per-GPU work, predicted cost and DAG
transfer time come from that same repetition. A failure in any repetition
still fails the run. `--only dag_full` and `--only dag_halo` select the two
dependency cases separately. `--only dag_stencil` continues to select both.
The DAG copies the neighbor prefix and local suffix into disjoint regions.
Local inputs transition between copy source and UAV uses within the list.

`vyr_model --dir <folder> --out <file>` requires both GPU directions.
It models GPU0 and GPU1. Its optional compute and rendering reports must
describe those two devices. When present, a failed or incomplete report
stops the projection. Earlier reports can lack the aggregate success flag,
so the model also checks individual runs, image hashes and work coverage.
It recomputes speedups from the reported wall times, checks the median
and transfer rates against their sources, and rejects captures made with
`--queue-checks` because those runs include synchronous verification.
Legacy reports can omit the repetition index and individual DAG timings.
The model and compute tools reject output paths that alias input reports.
JSON saves use a temporary file in the output directory and replace the
destination only after the stream closes successfully.
Only runs that actually distribute work across the pair count toward the
best two-GPU result. AFR discounts the first frame assigned to GPU0.
Frame transfer times and projected speed-ups are always ESTIMATED.

### Logical resource space (`logical_space.*`, `tools/vyr_vram`)
One logical address range made of 256 MiB pages. Each page lives on one GPU
(placement: fill-in-order / proportional / interleave, under per-GPU limits
derived from DXGI budgets). Optional read-only replicas.
`for_each_segment` resolves any logical range to (GPU, resource, offset)
segments so that work runs where the data is.
Automatic capacity calibration: pages whose on-GPU read bandwidth is below
4× the GPU's link bandwidth must be in system RAM. In that case the GPU's
limit is lowered and the allocation retried.

### Scheduler (`scheduler.*`, `tools/vyr_compute`)
`T_g(n) = L_g + fill_g + n·max(in/BW_h2d, out/BW_d2h, (in/BW_h2d+out/BW_d2h)/duplex, 1/R_g)`
* Bandwidth-aware split: shares ∝ 1/per-item cost. A secondary GPU is dropped
  when it improves the predicted makespan by less than 3%.
* Guarded dynamic queue: a GPU takes a chunk only if it would finish it
  before the other GPUs could drain the remaining work, which avoids slow
  tails.
* Dependency-aware placement (DAG): contiguous cuts vs interleaving,
  evaluated with compute plus crossing-transfer costs.
* Power-state governor (benchmark form): warm-up before bursts, because idle
  GPUs downshift their links (measured).

### Transparent layer (`layer/`)
Frame scheduling (`VYR_AFR=auto`, default): per-GPU frame cost from GPU
timestamps (1 frame in 8 after warm-up), shares proportional to throughput,
error-diffusion pacing, and hill climbing of the secondary share on the
measured present rate.

Data consistency in AFR: after the first present, a command list normally
runs only on its frame's GPU. Applications also upload data that later
frames reuse, sometimes in the same lists as their draws. Two rules keep
every GPU's copy of that data current:
- a submission whose lists only move data (copies and barriers, no draw,
  dispatch, clear or resolve) runs on every GPU;
- for a list that mixes both, the other GPUs replay its copies and barriers,
  translated per GPU when the list was recorded, on the same physical queue
  before the application's next fence signal.

Data that one GPU *renders* and a later frame reads (temporal history) is not
transferred yet.

Configuration: environment variables, or `vyrgpu.ini` next to the
executable (section `[vyrgpu]`, same key names; the environment wins).

### Vulkan shim (`layer/vk/`)
An app-local `vulkan-1.dll`. Windows' DLL search order finds it before
System32's loader, for that application only.
- It loads the real loader by full path. All 265 loader exports are kept:
  254 jump straight to the real loader, 11 are implemented by the shim.
- No implicit layer, registry key or environment variable is used. Implicit
  layers would load into every Vulkan process, which AGENTS.md rule 5
  forbids.

Stage 1, done:
- The discrete GPUs are chosen like the D3D12 layer does: the GPU driving
  the display first (matched through DXGI by LUID), then by VRAM.
- They are presented as the first physical device, named "VyrGPU Virtual
  Graphics Adapter":
  - features: every `VkBool32` of the core feature structs is ANDed (270
    structs generated from `vk.xml`);
  - extensions: intersected by name, with the lowest `specVersion`;
  - `VkPhysicalDeviceLimits`: field by field, the most restrictive value.
- `vkCreateDevice` creates the application's device on GPU0, and a shadow
  device on each other member. Queue families are matched by capability,
  and only the feature structs are copied into the shadow device's chain.

Stage 2 (`VYR_MODE=broadcast`), done (`vk_mirror.*`, generated by
`gen_vk_mirror.py`):
- The application's handles stay GPU0's real handles. Each object also gets
  a twin on every other member, and per-type maps translate GPU0 handles to
  twins. A device is identified from any queue or command buffer through
  the loader's dispatch key.
- Each of the 585 core device commands is generated from `vk.xml` into one
  category:
  - create: run on every GPU, twins recorded;
  - destroy: twins destroyed;
  - mirror: run on GPU0, then on each member with translated arguments.
    Handles, queue family indices, memory type indices and every `pNext`
    struct are translated (1166 generated struct translators);
  - GPU0 only: queries.
- Commands with device addresses cannot be translated. Their extensions
  are hidden, and `bufferDeviceAddress` is reported unsupported.
- Hand-written parts:
  - Queues and command buffers come from the loader's entry points, so they
    carry the dispatch key.
  - Memory requirements are combined: largest size and alignment, and only
    memory types valid on every GPU.
  - Coherent mapped memory is copied to the twins before each submission.
    Non-coherent memory is copied on flush.
  - Fences and semaphore waits complete only when every GPU is done.
  - Swapchains: GPU0 presents. The other GPUs render into twin images. Their
    acquire semaphores are signalled, and their present semaphores consumed,
    with empty submissions.
  - Descriptor update templates: the raw template data is translated with
    the stored template entries.
- `VYR_VK_VERIFY=1` compares every mapped readback of GPU0 with each twin
  and logs both hashes.

Next stage: AFR with cross-GPU present.

### Per-application installer (`tools/vyr_manager`)
`vyr_manager gpus | scan | status | enable | disable`.
- Scan: finds the GPUs and the Steam and Epic libraries. For each game it
  picks the main executable and reads the graphics APIs from the PE imports
  of the executable and its DLLs. It also detects Unreal and Unity, and
  anti-cheat systems.
- Enable: copies the layer next to the executable, writes `vyrgpu.ini`, and
  records every file with its hash in `vyrgpu_manifest.txt`. Disable deletes
  exactly those files, and only if they are unchanged. Files from other
  tools are never overwritten or deleted.
- Applications with anti-cheat are refused, with no override.

See `VIRTUAL_ADAPTER_RESEARCH.md` §3 for the full mechanism and findings.

## Design rules
* The physical drivers are never modified or bypassed. Every GPU is driven
  through its public D3D12 API.
* Data stays on the GPU that uses it. Transfers are explicit, asynchronous,
  pipelined and modeled.
* Every performance claim comes from a tool in `tools/` or `tests/` that
  writes JSON into `bench/results/`.
