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
  example Gen1 on the 2060.
* Upstream chain (root port, chipset switch), D3D12 caps, CUDA peer matrix.
* Measured paths, each fitted to `t = latency + bytes/bandwidth`:
  * H2D/D2H from **guaranteed system memory** (CUSTOM heap, L0), because the
    driver places UPLOAD heaps in BAR VRAM on the 5070 Ti;
  * local copy, kernel read bandwidth, duplex factor;
  * cross-adapter (pipelined shared-heap channel) and CPU-staged paths for
    every GPU pair.
* No constant assumes x1: a different slot only changes the measurements.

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
- It loads the real loader by full path. All 265 loader exports are kept.
  The generated export table routes wrapped calls through the shim and
  forwards the rest to the loader.
- No implicit layer, registry key or environment variable is used. Implicit
  layers would load into every Vulkan process, which AGENTS.md rule 5
  forbids.

Stage 1, done:
- Each `VkInstance` owns its physical device handles. A complete snapshot
  is shared by device and group enumeration for that instance and dropped
  on `vkDestroyInstance`. A changing member list requires a new instance.
  Incomplete internal enumerations are retried before publishing results.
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
- The generator classifies 585 device commands from `vk.xml` plus 40 KHR
  aliases for synchronization, memory, descriptors, rendering and copies.
  Each alias has its own device dispatch slot. Only DLL exports are
  shared across instances. If an instance-resolved extension command
  reaches a native device, the shim looks it up on that device using
  the dispatch key of the calling device, queue or command buffer.
  - create: run on every GPU, twins recorded;
  - destroy: twins destroyed;
  - mirror: run on GPU0, then on each member with translated arguments.
    Handles, queue family indices, memory type indices and every `pNext`
    struct are translated (1167 generated struct translators);
  - GPU0 only: queries and operations on real swapchains, including
    presentation waits, image release and HDR metadata.
- Commands with device addresses cannot be translated. Their extensions
  are hidden, and `bufferDeviceAddress` is reported unsupported.
- Hand-written parts:
  - Queues and command buffers come from the loader's entry points, so they
    carry the dispatch key. Broadcast requires a distinct compatible member
    family with enough queues for each family requested on GPU0. The same
    mapping is used for device creation, lookup, sharing and ownership.
    Incompatible topologies can now fail at device creation. Submission
    resolves every member's handles before dispatching to GPU0.
  - Core resource creation rolls back incomplete groups. Graphics and
    compute pipeline batches retain only indices created on every GPU.
    Command and descriptor pools track the handles they own. Mirrored
    descriptor pools enable individual frees internally to undo a failed
    allocation without resetting older sets. This can change the driver's
    pool allocation strategy. Resetting a command pool retains its handles.
  - Memory requirements are combined: largest size and alignment, and only
    memory types valid on every GPU.
  - Allocation sizes and mappings belong to one logical device. Coherent
    mapped ranges are copied before submission and unmap. Non-coherent
    memory is copied on flush. Each GPU receives the full batch of flush
    or invalidate ranges. Partial maps use the mapped base and length.
    `VK_WHOLE_SIZE` stops at the end of the current mapping.
    Full-range coherent copies still cannot distinguish host writes from
    GPU writes to persistently mapped memory.
  - Host waits share a single timeout across GPUs. Wait-all uses native
    batches. Wait-any checks the same fence or semaphore/value pair across
    every GPU, with short blocking waits between scans. A different ready
    index on each GPU cannot satisfy a logical wait. Timeline queries
    return the lowest counter across members. An event is set only when
    all its members are set. The core and KHR paths use
    separate device entry points. A failed submission or host signal on
    a twin after GPU0 succeeded returns `VK_ERROR_DEVICE_LOST` because
    the shim cannot undo the work already accepted by GPU0.
  - GPU0 presents. The other GPUs use ordinary images with presentation
    layouts translated to `GENERAL`. A partial image enumeration can grow
    on a later call. A failed allocation only unwinds the newly added images.
    Acquiring signals member semaphores and fences via a queue chosen at
    device creation. Internal submits share a lock with application access
    to that queue. Each member consumes the binary waits once when the
    presentation is enqueued, including when WSI rejects an out-of-date
    surface. Non-null KHR or EXT present fences also get a signal on each
    member, even when the application supplied no wait semaphores.
    Broadcast hides and rejects `VK_KHR_display_swapchain` (shared
    swapchains) and `VK_NV_low_latency2` (asynchronous timeline signals
    from a display). Neither has an equivalent on the offscreen members.
  - Descriptor update templates retain the application's offsets and
    strides. Each member uses a compact layout. Translation reads only
    the bytes of each declared element, even for repeated source offsets.
- `VYR_VK_VERIFY=1` compares coherent mappings on map. For non-coherent
  memory it waits for explicit invalidation. After every member succeeds
  it compares only the invalidated bytes, also for coherent mappings.
  The application must synchronize GPU writes before reading them.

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
