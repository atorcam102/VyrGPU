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

Queue submission preserves the entire application batch. A queue lock keeps
its physical submissions, data replay, waits and signals in order. A failure
inside `ExecuteCommandLists` stops that queue. Its next wait, signal or
present returns the failure, since the original call has no return value.
The dedicated GPU0 presentation queue waits for earlier GPU0 rendering.
Each staging slot is reusable only after a fence on that presentation queue
confirms consumption. Failed presentation does not advance the AFR schedule.

An application fence is complete once every physical copy reaches its
target. A wait for any of several fences requires one such complete group.
The asynchronous waiter retires signaled events and owns a duplicate of the
caller's event handle. A null handle requests a blocking wait.

Data consistency in AFR: after the first present, a command list normally
runs only on its frame's GPU. Applications also upload data that later
frames reuse, sometimes in the same lists as their draws. Two rules keep
every GPU's copy of that data current:
- a submission whose lists only move data (copies and barriers, no draw,
  dispatch, clear or resolve) runs on every GPU;
- for a list that mixes both, the other GPUs replay its copies and barriers,
  translated per GPU when the list was recorded, on the same physical queue
  before the application's next fence signal.

Mixed replay includes atomic buffer copies and immediate buffer writes.
For a separate readback submission in the same frame, the layer records
the rendering GPU even when every GPU ran the copy. A buffer can contain
results from several frames. Each write updates just the affected byte
ranges, keeping previous owners on either side and in texture row padding.
`Map` assembles the requested range at the original buffer offsets.
Multi-GPU AFR callers must map again after fence completion to refresh
the CPU shadow. A persistently held pointer alone cannot see new results.
Standard readback heaps in primary, broadcast and single-GPU modes map
GPU0 directly. Upload buffers require successful mappings on all members.
Dirty-page collection and replication are serialized between unmap and
submission.

Query data is local to the GPU that executed the query. In AFR the layer
tracks the members that received each `EndQuery` at submission time.
A standalone query resolve to a readback buffer can follow its producer
across a present. A batch that would resolve an uninitialized slot, mix
incompatible producers or move unrelated rendering to another GPU stops
the queue. This requires submitting the producer before the resolve, even
when the application uses separate queues.

Placed resources may overlap and several buffers can share a starting
address. The address map keeps every live alias and looks for a containing
range. Immediate writes record addresses and mark the live readback aliases
at submission time. Allocation queries take the largest size and alignment
per resource across GPUs before computing offsets and final heap padding.
This requires a query per resource and GPU for multi-resource requests.

With a dedicated present queue, GPU0 waits on a GPU fence before its
render queue can reuse the offscreen source of a local presentation copy.
The swap chain returns the virtual device from `GetDevice`. A resize
with outstanding back-buffer references keeps the original wrappers
and returns `DXGI_ERROR_INVALID_CALL`. `ResizeBuffers1` supports only the
creation queue and the single exposed node.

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
