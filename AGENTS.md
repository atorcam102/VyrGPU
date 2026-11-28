# AGENTS.md: rules for AI agents contributing to VyrGPU

This file is for AI coding agents (Claude Code, Codex, Copilot, Cursor, ...)
and for the humans who drive them. Read it completely before changing
anything. Human contributors should read [CONTRIBUTING.md](CONTRIBUTING.md),
which applies to everyone.

## 1. What the project is

VyrGPU is an experimental virtual GPU for Windows. The goal is one logical
adapter, the **VyrGPU Virtual Graphics Adapter**, backed by several physical
GPUs and used by **unmodified** applications: games, Blender, Unreal Engine,
AI runtimes. Those applications should get the combined VRAM and more compute
than the strongest GPU alone.

Read these before proposing work:
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components and data flow.
- [docs/VIRTUAL_ADAPTER_RESEARCH.md](docs/VIRTUAL_ADAPTER_RESEARCH.md): what
  is possible on Windows, what is blocked, and why.
- [docs/RESULTS.md](docs/RESULTS.md): every measured number so far.
- [ROADMAP.md](ROADMAP.md): open work. Pick tasks from there.

## 2. Non-negotiable rules

1. **No fake results.** Never present a simulation, a mock, a hard-coded
   number or a skipped step as a working feature or a measurement. If
   something does not work, say so in the PR and in the docs.
2. **Measured vs estimated.** Every performance number in docs, PRs or JSON
   carries a tag:
   - `MEASURED`: produced by a tool in `tools/` or `tests/` on stated
     hardware;
   - `ESTIMATED`: produced by a model, with its assumptions stated.
3. **Do not invent APIs.** Use only documented Windows, DXGI, D3D12, NVML and
   CUDA driver APIs. Cite the official documentation in the PR when you rely
   on non-obvious behaviour.
4. **Never modify, patch, hook or redistribute vendor drivers or system
   DLLs.** VyrGPU drives every GPU through its public API only.
5. **Never weaken Windows security.** No test-signing, no disabled driver
   signature enforcement, no AppInit_DLLs, no IFEO tricks, no global
   injection. Deployment stays app-local (DLLs next to the `.exe`).
6. **Never install kernel drivers** in automation or in instructions without
   a clear warning and explicit opt-in.
7. **Never use the layer with online games protected by anti-cheat
   software**, and never add code whose purpose is to evade anti-cheat or
   DRM.
8. **Benchmark hygiene.** Do not publish measurements taken while another
   process loads a GPU. The tools refuse by default (`ensure_gpus_idle`).
   Never pass `--allow-busy` to produce numbers for docs.
9. **English only** in code, comments, commit messages, docs and PR text.
10. **No secrets or personal data** in the repository: tokens, user names,
    machine names, local paths with user names, e-mail addresses.

## 3. Repository map

| path | content |
|---|---|
| `src/core/` | `vyr_core` static library: GPUs, PCIe, topology, logical space, scheduler, kernels, JSON |
| `tools/` | measurement tools (`vyr_probe`, `vyr_vram`, `vyr_compute`, `vyr_diag`, `vyr_model`) and the per-application installer `vyr_manager` |
| `layer/` | transparent layer: `vyrgpu.dll` + `dxgi.dll`/`d3d12.dll`/`d3d11.dll` forwarders |
| `layer/gen_exports.py` | **generates** `trampolines.asm`, `vyrgpu.def`, `fwd_*.cpp`; edit the script, not the outputs |
| `layer/vk/` | app-local `vulkan-1.dll` shim in front of the system Vulkan loader (optional, needs the Vulkan SDK) |
| `layer/vk/gen_vk_mirror.py` | **generates** `vk_mirror.inc`, `vk_mirror_types.inc`, `vk_mirror_names.inc`, `vk_mirror_wrapped.txt` from `vk.xml` (run before `gen_vk_exports.py`) |
| `layer/vk/gen_vk_exports.py` | **generates** `vk_trampolines.asm`, `vulkan-1.def`, `vk_tramp_names.inc`, `vk_feature_structs.inc` |
| `tests/vk_spin/` | `vk_spin` Vulkan conformance app (offscreen, per-frame readback hash) |
| `tests/` | `dx12_spin` conformance app and Python runners |
| `bench/results/` | JSON/log outputs of the tools (data used by the docs) |
| `docs/` | architecture, research, results |

## 4. Build and test

Requirements: Windows 10/11 x64, Visual Studio 2022 (MSVC + MASM), Windows
SDK 10.0.26100 or newer, CMake ≥ 3.24, Ninja. Python 3.10+ for the runners.

```powershell
.\build.cmd                                  # Release build into build\
.\build\bin\vyr_probe.exe --quick            # needs at least one D3D12 GPU
python tests\run_layer_bench.py --load 0 --frames 240 --patterns "1;0,1"
```

* After changing a header on a fresh checkout or a localized compiler, run
  `.\build.cmd --fresh` once. Header dependency tracking depends on the
  compiler's message language, and a stale build mixes class layouts.
* Without a GPU (most agents, CI) you can only **build**. Say clearly in the
  PR which parts you could not run.
* Multi-GPU features need two discrete GPUs. If you only have one, test the
  layer with `VYR_MODE=primary` and state that AFR was not exercised.
* Any change to `layer/` must keep the conformance test passing, and the
  captured image hash must be identical across modes
  (`tests/run_layer_bench.py` prints `images identical to native ...: True`).
* Any change to the scheduler or the tools must regenerate the affected JSON
  in `bench/results/` on real hardware, or explain why it could not.

## 5. Coding conventions

* C++20, MSVC, `/W3` clean (no new warnings), 2-space indent, 120 columns.
  `snake_case` for functions and variables, `PascalCase` for types.
* Namespaces `vyr` (core) and `vyrl` (layer).
* Check every `HRESULT`. Core code uses `VYR_CHECK`; the layer returns the
  failing `HRESULT` to the application.
* COM wrappers in `layer/` follow the existing pattern (`VBase`/`VChild`/`DBase`):
  - translate every resource, descriptor handle and GPU virtual address for
    each physical GPU;
  - never hand a physical object to the application;
  - every new interface method must be implemented for all GPUs, or return
    `E_NOTIMPL` and log a `VLOG` line saying it is unsupported.
* A method that is not really implemented must be marked with
  `/* VYR_STUB */` at the start of its body. It returns
  `DXGI_ERROR_UNSUPPORTED` (or `E_NOTIMPL`), and the matching feature is
  reported as unsupported in `VDevice::CheckFeatureSupport`.
  `tools/api_coverage.py` counts every marked method as not implemented,
  so never remove a marker without implementing the method for every GPU.
* No new third-party dependencies without discussion in an issue first.
* Comments explain *why*, not what.

## 6. Commits and pull requests

* One logical change per PR. Small PRs are reviewed first.
* Branch name: `feat/...`, `fix/...`, `docs/...`, `perf/...`, `research/...`.
* Commit messages: imperative subject ≤ 72 characters, body explaining what
  and why.
* Fill in the PR template completely, including the
  **Hardware / what was run** section.
* A PR that claims a performance improvement must include before/after numbers
  from the tools, tagged `MEASURED`, with the hardware listed.
* Update `ROADMAP.md`, `docs/RESULTS.md` and `docs/ARCHITECTURE.md` when the
  behaviour or the measured state changes.

## 7. Good first tasks for agents

See the ⏳ items in [ROADMAP.md](ROADMAP.md). Typical, well-scoped examples:
- Implement `ID3D12Device1`..`ID3D12Device5` methods in the layer (mirrored
  pattern).
- Deferred command recording: record once, replay only on the executing GPU.
- Online re-estimation of per-chunk cost in the guarded dynamic scheduler.
- More conformance coverage: depth buffers, MSAA, compute queues in
  `dx12_spin`.

Agents must not:
- reformat the whole repository;
- rename public tools or environment variables without an issue;
- delete measured results;
- "fix" a test by weakening it.
