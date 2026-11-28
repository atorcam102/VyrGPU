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

See `VIRTUAL_ADAPTER_RESEARCH.md` §3 for the full mechanism and findings.

## Design rules
* The physical drivers are never modified or bypassed. Every GPU is driven
  through its public D3D12 API.
* Data stays on the GPU that uses it. Transfers are explicit, asynchronous,
  pipelined and modeled.
* Every performance claim comes from a tool in `tools/` or `tests/` that
  writes JSON into `bench/results/`.
