## Summary
<!-- What does this PR change and why? Link the ROADMAP item or issue. -->

Closes #

## Type
- [ ] Feature
- [ ] Bug fix
- [ ] Performance
- [ ] Documentation
- [ ] Research / measurement

## Hardware / what was run
<!-- Required. List GPUs, driver version, PCIe links, Windows build, and the
exact commands you ran. Write "not run" for anything you could not test. -->

| check | result |
|---|---|
| `build.cmd` (Release, no new warnings) | |
| `tests/run_layer_bench.py` (images identical) | |
| `tests/run_ms_samples.py` | |
| affected tool(s) in `tools/` | |

## Results
<!-- Every number tagged MEASURED or ESTIMATED; attach or commit the JSON. -->

## Checklist
- [ ] No vendor driver / system file modification, no security bypass, no anti-cheat or DRM evasion
- [ ] No fake, simulated or hard-coded results presented as real
- [ ] HRESULTs checked; every physical GPU gets translated handles/addresses (layer changes)
- [ ] Docs updated (`ROADMAP.md`, `docs/RESULTS.md`, `docs/ARCHITECTURE.md` as needed)
- [ ] English only; no secrets or personal data
