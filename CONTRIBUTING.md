# Contributing to VyrGPU

Thanks for helping. VyrGPU is a research project: correctness and honest
measurements matter more than features. This guide applies to humans and to AI
agents. Agents must also follow [AGENTS.md](AGENTS.md).

## Before you start

1. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
   [docs/VIRTUAL_ADAPTER_RESEARCH.md](docs/VIRTUAL_ADAPTER_RESEARCH.md).
2. Pick an open item from [ROADMAP.md](ROADMAP.md) or an issue labelled
   `good first issue`. For anything large, open an issue first and describe
   your approach.
3. Check the hard limits: no driver modification, no security bypass, no
   anti-cheat or DRM evasion, no global injection. PRs that cross them are
   closed.

## Development setup

* Windows 10/11 x64.
* Visual Studio 2022 or Build Tools (MSVC + MASM).
* Windows SDK 10.0.26100 or newer.
* CMake ≥ 3.24 and Ninja.
* Python 3.10+.
* For runtime testing: one or (ideally) two discrete D3D12 GPUs.

```powershell
git clone https://github.com/atorcam102/VyrGPU.git
cd VyrGPU
.\build.cmd
```

To test against Microsoft's official samples, fetch them into `external/`,
which is ignored by git:

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/DirectX-Graphics-Samples.git external/DirectX-Graphics-Samples
git -C external/DirectX-Graphics-Samples sparse-checkout set Samples/Desktop/D3D12HelloWorld
```

Then build them with MSBuild (see `tests/run_ms_samples.py`) and run:

```powershell
python tests\run_ms_samples.py
```

## Pull request process

1. Fork the repository and create a branch: `feat/<topic>`, `fix/<topic>`,
   `docs/<topic>`, `perf/<topic>` or `research/<topic>`.
2. Keep the PR focused: one logical change.
3. Build in Release with no new warnings.
4. Run what your hardware allows:
   - **Layer changes:** `tests/run_layer_bench.py`. All images must match.
   - **Official samples:** `tests/run_ms_samples.py`, when you touched the
     layer.
   - **Core, scheduler or tool changes:** the affected tool. Commit the
     regenerated JSON in `bench/results/`.
5. Update the docs: `ROADMAP.md` status, `docs/RESULTS.md` numbers (tagged
   `MEASURED` / `ESTIMATED`), `docs/ARCHITECTURE.md` if the design changed.
6. Open the PR against `main` and fill in the template. Be explicit about
   what you could **not** test.

### Review

Every PR is reviewed by the maintainer before merge. The review checks, in
order:

1. **Safety and scope:** the hard limits above.
2. **Correctness:**
   - HRESULTs are checked;
   - every physical GPU gets translated handles and addresses;
   - no object leaks;
   - threading is safe.
3. **Evidence:** claims are backed by tool output; measured and estimated
   numbers are kept apart.
4. **Tests:** the conformance tests still pass, and images stay identical
   across modes.
5. **Docs** are updated.
6. **Style:** see AGENTS.md §5.

Expect requests for changes. A PR is merged when it is correct, tested on real
hardware where that is needed, and documented. A PR may be closed without
merge when:
- it presents simulated or unverified results as real;
- it weakens a test;
- it goes against the hard limits.

## Reporting bugs and results

Use the issue templates. Bug reports must include:
- GPU models, driver version, PCIe links (the first lines of `vyr_probe`);
- Windows build;
- `vyrgpu.log` / `vyrgpu_stats.json` when the layer is involved.

Benchmark results from new hardware are very welcome: attach the JSON files
from `bench/results/`.

## License

By contributing you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
