# VyrGPU

*Multiple physical GPUs. One logical device.*

VyrGPU is an experimental virtual GPU for Windows. It presents a
**"VyrGPU Virtual Graphics Adapter"** to unmodified Direct3D 12 applications
and executes their work on several physical GPUs through the vendors' official
drivers. The long-term goal: any application (games, Blender, Unreal Engine,
AI runtimes) sees one GPU with the combined VRAM, and more compute than the
strongest physical GPU alone.

Documentation: [Architecture](docs/ARCHITECTURE.md) · [Results](docs/RESULTS.md) ·
[Virtual adapter research](docs/VIRTUAL_ADAPTER_RESEARCH.md) · [Roadmap](ROADMAP.md) ·
[Contributing](CONTRIBUTING.md) · [Rules for AI agents](AGENTS.md)

## Project status: measured, not estimated

Every percentage below is computed by
[`tools/api_coverage.py`](tools/api_coverage.py) from the official Windows
SDK 10.0.26100 headers and from this repository's source code and benchmark
files. Regenerate it with `python tools/api_coverage.py`; the raw data is in
[`bench/results/api_coverage.json`](bench/results/api_coverage.json).

**API surface implemented by the VyrGPU virtual device.** Universe: every
method declared by every COM interface in the SDK headers. "Implemented" means
a VyrGPU wrapper really implements the method on every physical GPU; stubs
that return `E_NOTIMPL` are not counted.

| API surface | implemented / total methods | coverage |
|---|---|---|
| Direct3D 12, all interfaces in `d3d12.h` (81 interfaces, incl. `ID3D12Device1..14`, `ID3D12GraphicsCommandList1..10`, raytracing state objects, tools) | 158 / 277 | **57.0 %** |
| Direct3D 12 base interfaces (`ID3D12Device`, `ID3D12GraphicsCommandList`, queues, resources, heaps, fences, PSOs, ...) | 113 / 121 | **93.4 %** |
| Direct3D 12 newer versions (`ID3D12Device1..14`, `ID3D12GraphicsCommandList1..10`, `Resource1/2`, `Heap1`, `Fence1`) | 45 / 69 | **65.2 %** |
| DXGI, all interfaces in `dxgi.h` … `dxgi1_6.h` | 75 / 148 | **50.7 %** |
| DXGI factory + adapter + swap chain families (what the virtual adapter needs) | 75 / 75 | **100.0 %** |
| **Direct3D 12 + DXGI combined** | **233 / 425** | **54.8 %** |

Implemented on both GPUs:
- pipeline state streams (including mesh shaders);
- `CreateCommandList1`, `CreateCommittedResource1/2/3`, `CreatePlacedResource1/2`;
- render passes, enhanced barriers, variable-rate shading, depth bounds,
  view instancing;
- `WriteBufferImmediate`, atomic copies, the newer queues and samplers.

Not implemented yet. These methods are marked `VYR_STUB` in the source. They
return `DXGI_ERROR_UNSUPPORTED` and `CheckFeatureSupport` reports them as
unavailable, so applications take their fallback paths:
- raytracing and state objects, work graphs, meta commands;
- protected sessions, tiled/reserved resources, sampler feedback;
- pipeline libraries, shader cache sessions, shared handles,
  `Write/ReadFromSubresource`.

**Feasibility criteria of the project brief, checked against evidence files.**

| # | criterion | met | evidence |
|---|---|---|---|
| 1 | Simultaneous real operations on both GPUs | ✅ | `ms_samples.json`, `compute_aggregation*` |
| 2 | More than 16 GB of physical VRAM used effectively | ✅ | `vram_aggregation.json`: 18.5 GiB resident, verified |
| 3 | Automatic management of distributed memory | ✅ | auto-calibrated placement in `vram_aggregation.json` |
| 4 | Correct synchronisation between devices | ✅ | identical frames from both GPUs |
| 5 | Both GPUs behind one logical device | ✅ | "VyrGPU Virtual Graphics Adapter" |
| 6 | Unmodified external graphics application runs | ✅ | 5 Microsoft DirectX samples |
| 7 | That application verifiably uses both GPUs | ✅ | ~50 % of frames rendered by each GPU |
| 8 | Bottlenecks identified and quantified | ✅ | `pcie_model.json`: virtualization 0.094 ms/frame, scheduling 61.4 µs/chunk, cross-GPU sync 160–194 µs, x1 link 0.82 GB/s |
| 9 | Evidence that a better PCIe link would help | ✅ | `pcie_model.json` (ESTIMATED from measured data, not from a physical slot change): x4 turns host_hash_i1024 from 1.00× into 1.19×, AFR 720p from 1.04× into 1.14× |
| | **Total** | **9 / 9 = 100.0 %** | |

These figures measure API coverage and criteria, not speed.

**Headline performance** (all MEASURED, RTX 5070 Ti + RTX 2060 on PCIe 3.0 x1; details in [docs/RESULTS.md](docs/RESULTS.md)):

| test | RTX 5070 Ti alone | both GPUs through VyrGPU | gain |
|---|---|---|---|
| GPU-bound D3D12 rendering, unmodified app, hand-tuned AFR 4:1 | 112.1 fps | 127.8 fps | **+14.0 %** (images pixel-identical) |
| Same, adaptive AFR (default, no tuning) | 115.3 fps | 128.6 fps | **+11.5 %** |
| Compute, data resident on the GPUs | 11.40 ms | 9.07 ms | **+25.7 %** |
| Dependent stencil (64 KiB halo per chunk) | 22.41 ms | 19.84 ms | **+13.0 %** |
| Transfer-bound compute over the x1 link | — | scheduler keeps it on the 5070 Ti | 0 % (2060 would make it slower) |
| Real game (Unity 6, unmodified, D3D12) | Renderer: RTX 5070 Ti, 16 GB | **Renderer: "VyrGPU Virtual Graphics Adapter", 21950 MB**; RTX 2060 renders its frames correctly in AFR | runs ✅ |
| Same game, main menu 3D scene (game caps at 240 fps; 5070 Ti only 12 % busy) | 239.97 fps | 238.68 fps (AFR 4:1), 235.75 fps (adaptive) | **−0.5 % / −1.8 %**: no GPU-bound work to share; virtualization cost only. Gameplay not measurable: the game's D3D12 path hangs the 5070 Ti natively, without VyrGPU |
| Unreal Engine 5 game (Terroro, menu, `-dx12`; V-Sync caps at 60) | 60.00 fps (GPU 12 % busy) | 59.82 fps adaptive; 60.00 fps with AFR 3:1, the RTX 2060 rendering 1 frame in 4 correctly | runs ✅; no GPU-bound work to share |
| VRAM usable as one logical space | 15.62 GiB physical (13.75 GiB usable fully resident) | 18.50 GiB resident, verified | **+18.4 %** vs physical, **+34.5 %** vs usable |

## Build

Requirements: Windows 10/11 x64, Visual Studio 2022 or Build Tools (MSVC,
MASM), Windows SDK 10.0.26100, CMake ≥ 3.24, Ninja, Python 3.10+. No CUDA
toolkit is needed. The Vulkan SDK is optional: without it the Vulkan shim is
not built and everything else is.

```powershell
git clone https://github.com/atorcam102/VyrGPU.git
cd VyrGPU
.\build.cmd
```

Outputs: `build/bin/` (tools, `dx12_spin`) and `build/layer_bin/`
(`vyrgpu.dll`, `dxgi.dll`, `d3d12.dll`, `d3d11.dll`, and `vulkan-1.dll` when
the Vulkan SDK is installed).

## Tools

| tool | purpose | output |
|---|---|---|
| `vyr_probe` | GPUs, PCIe links, topology, every transfer path | `bench/results/topology.json` |
| `vyr_vram` | Distributed memory checks and a bandwidth-based residency estimate | `vram_aggregation.json` |
| `vyr_compute` | aggregated compute, 7 strategies, DAG | `compute_aggregation.json` |
| `vyr_diag` | duplex, queue/engine overlap, power-state ramp | `diag.json` |
| `vyr_model` | PCIe bottleneck model (measured vs estimated) | `pcie_model.json` |
| `vyr_manager` | GPU detection, game scan, per-application enable/disable of the layer | `scan --json FILE` |
| `tools/api_coverage.py` | measured API coverage and feasibility criteria | `api_coverage.json` |
| `tests/run_layer_bench.py` | runs an unmodified D3D12 app natively and through the layer | `layer_*.json` |
| `tests/run_ms_samples.py` | runs Microsoft's official samples natively and through the layer | `ms_samples.json` |
| `tests/run_all_when_idle.py` | waits for idle GPUs, then runs everything | all of the above |

### Find a repeatable VRAM placement

Use idle GPUs. The first command stays inside the DXGI budget. The optional
second command explores headroom above that budget and can cause paging or
stutter. Both leave 256 MiB per GPU by default and write separate files.

```powershell
.\build\bin\vyr_vram.exe --sizes max --out build/budget.json
.\build\bin\vyr_vram.exe --sizes max --probe-physical --out build/physical.json
py -3 tests/check_vram_report.py build/budget.json build/physical.json
```

The final placement must pass twice. The tool measures a logical space
across GPUs. Games using mirrored resources have different requirements.
See [the measurements and limitations](docs/RESULTS.md#capacity-search-on-one-gpu).

## Using the virtual adapter with an application

`vyr_manager` finds the GPUs and the installed games, and turns VyrGPU on or
off per application:

```powershell
.\build\bin\vyr_manager.exe gpus                 # physical GPUs and the virtual adapter they form
.\build\bin\vyr_manager.exe scan                 # Steam and Epic games: engine, graphics APIs, anti-cheat, state
.\build\bin\vyr_manager.exe enable "Game name"   # or a path to the .exe or its folder
.\build\bin\vyr_manager.exe disable "Game name"
```

`enable` copies `vyrgpu.dll`, `dxgi.dll`, `d3d12.dll` and `d3d11.dll` next to
the game's executable. It also writes `vyrgpu.ini` and a manifest of every
file it wrote. `disable` deletes exactly those files.

The manager never touches files from other tools (ReShade, DXVK, the game
itself), and it refuses games with anti-cheat. Nothing outside the game's
folder changes. Manual installation (copying the four DLLs from
`build/layer_bin/`) still works.

VyrGPU virtualizes Direct3D 12. Many Unity and Unreal games start in D3D11:
- Unity: add `-force-d3d12` to the launch options;
- Unreal: add `-dx12` to the launch options.

D3D11 and D3D11On12 work runs on the primary GPU.

Vulkan: the app-local `vulkan-1.dll` shows the GPUs as one device,
"VyrGPU Virtual Graphics Adapter", with only the features and extensions
that every member GPU supports.
- By default all Vulkan work runs on GPU0.
- `VYR_MODE=broadcast` mirrors every object and runs every submission on all
  GPUs. This is the correctness stage: each GPU renders exactly what it
  renders alone, and it is slower than one GPU.
- Splitting frames between GPUs (AFR) is the next stage (see ROADMAP).
- Test options: `VYR_VK_VERIFY=1` compares each mapped readback between
  GPUs; `VYR_VK_INTEGRATED=1` admits an integrated GPU as a member.

Settings come from environment variables or from `vyrgpu.ini` next to the
executable (`[vyrgpu]` section, same names; the environment wins):
* `VYR_MODE=afr|broadcast|primary`
* `VYR_AFR=auto` (default: adaptive frame sharing from measured GPU frame cost) or a fixed pattern such as `0,0,0,0,1`
* `VYR_HIDE=1` (hide the physical adapters)
* `VYR_CAPTURE=N` (save presented frame N)
* `VYR_DRED=1` (device-removed diagnostics)
* `VYR_MODE=native` (no virtual adapter; the layer only counts presented frames, for single-GPU baselines)
* `VYR_TEARING=1` (benchmark knob: tearing presents, so frame rate is not capped at the display refresh)
* `VYR_LOG=2`

The log is written to `vyrgpu.log` and per-GPU statistics to
`vyrgpu_stats.json`, both next to the executable.

Do not use the layer with online games protected by anti-cheat software.

## Contributing and pull requests

Contributions from people and from AI agents are welcome. AI agents must
follow [AGENTS.md](AGENTS.md); everyone follows
[CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

How to send a pull request:

1. Pick an open ⏳ item in [ROADMAP.md](ROADMAP.md), or open an issue first
   for anything large.
2. Fork, then create a branch named `feat/…`, `fix/…`, `docs/…`, `perf/…` or
   `research/…`.
3. Make one focused change. Build in Release with no new warnings.
4. Run what your hardware allows:
   - `tests/run_layer_bench.py` (images must stay identical);
   - `tests/run_ms_samples.py`;
   - the affected tool, committing the regenerated JSON.
5. Tag every number `MEASURED` or `ESTIMATED`. Update `ROADMAP.md` and
   `docs/` when behaviour changes.
6. Open the PR against `main` and fill in the template, including what you
   could **not** test.

Every PR is reviewed by the maintainer. The review checks, in order:

1. Safety: no driver modification, no security bypass, no anti-cheat or DRM
   evasion.
2. Correctness.
3. Evidence behind every claim.
4. Tests.
5. Docs.

PRs with fabricated or unverified results, or that weaken tests, are closed.

Security issues: see [SECURITY.md](SECURITY.md). License: [Apache 2.0](LICENSE).
