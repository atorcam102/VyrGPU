# VyrGPU

*Multiple physical GPUs. One logical device.*

VyrGPU is an experimental virtual GPU for Windows. It presents a
**"VyrGPU Virtual Graphics Adapter"** to unmodified Direct3D 12 applications
and executes their work on several physical GPUs through the vendors' official
drivers.

Documentation: [Architecture](docs/ARCHITECTURE.md) · [Results](docs/RESULTS.md) ·
[Virtual adapter research](docs/VIRTUAL_ADAPTER_RESEARCH.md) · [Roadmap](ROADMAP.md)

## Build

Requirements: Visual Studio 2022 Build Tools (MSVC, MASM), Windows SDK
10.0.26100, CMake ≥ 3.24, Ninja. No CUDA toolkit is needed.

```powershell
D:\VryGPU\build.cmd
```

Outputs: `build/bin/` (tools, `dx12_spin`) and `build/layer_bin/`
(`vyrgpu.dll`, `dxgi.dll`, `d3d12.dll`).

## Tools

| tool | purpose | output |
|---|---|---|
| `vyr_probe` | GPUs, PCIe links, topology, every transfer path | `bench/results/topology.json` |
| `vyr_vram` | VRAM aggregation with residency proof | `vram_aggregation.json` |
| `vyr_compute` | aggregated compute, 7 strategies, DAG | `compute_aggregation.json` |
| `vyr_diag` | duplex, queue/engine overlap, power-state ramp | `diag.json` |
| `vyr_model` | PCIe bottleneck model (measured vs estimated) | `pcie_model.json` |
| `tests/run_layer_bench.py` | runs an unmodified D3D12 app natively and through the layer | `layer_*.json` |
| `tests/run_all_when_idle.py` | waits for idle GPUs, then runs everything | all of the above |

## Using the virtual adapter with an application

Copy `vyrgpu.dll`, `dxgi.dll` and `d3d12.dll` from `build/layer_bin/` next to
the application's `.exe`. Delete them to undo. Nothing else on the system
changes.

Environment variables:
* `VYR_MODE=afr|broadcast|primary`
* `VYR_AFR=0,0,1` (frame pattern)
* `VYR_HIDE=1` (hide the physical adapters)
* `VYR_DRED=1` (device-removed diagnostics)
* `VYR_LOG=2`

The log is written to `vyrgpu.log` and per-GPU statistics to
`vyrgpu_stats.json`, both next to the executable.

Do not use the layer with online games protected by anti-cheat software.
