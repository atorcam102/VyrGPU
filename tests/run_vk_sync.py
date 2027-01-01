"""Check host synchronization and compare each broadcast GPU with its own native frames.

Run after a Release build with the Vulkan SDK: python tests/run_vk_sync.py
This is a correctness check for distinct discrete GPU models, not a benchmark.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

BUILD = Path(__file__).resolve().parents[1] / "build"
FRAMES = 30


def render(folder, gpu=None, passthrough=False):
    folder.mkdir()
    exe = shutil.copy2(BUILD / "bin" / "vk_spin.exe", folder)
    env = {k: v for k, v in os.environ.items() if not k.startswith("VYR_")}
    args = [exe, "--sync", "--frames", str(FRAMES)]
    if gpu is None or passthrough:
        shutil.copy2(BUILD / "layer_bin" / "vulkan-1.dll", folder)
        env.update(VYR_MODE="broadcast", VYR_VK_VERIFY="1")
    if passthrough:
        env["VYR_VULKAN"] = "0"
    if gpu is not None:
        args.extend(["--gpu", gpu])
    run = subprocess.run(args, cwd=folder, env=env, capture_output=True, timeout=120,
                         encoding="utf-8", errors="replace")
    output = run.stdout + run.stderr
    print(output, end="")
    run.check_returncode()
    if passthrough:
        log = (folder / "vyrgpu.log").read_text(encoding="utf-8", errors="replace")
        if "Vulkan shim loaded" not in log or "shadow device(s)" in log or "failed" in log:
            raise SystemExit("Expected native dispatch through the disabled Vulkan shim")
    expected = gpu or "VyrGPU Virtual Graphics Adapter"
    if (f"GPU: {expected}" not in output.splitlines() or "Instance isolation and group checks passed" not in output
            or "Queue, fence, event and timeline checks passed" not in output):
        raise SystemExit(f"Missing sync checks or unexpected adapter (wanted {expected})")
    hashes = re.search(r"last frame hash ([0-9a-f]{16}); run hash ([0-9a-f]{16})", output)
    if not hashes:
        raise SystemExit("Missing vk_spin hashes")
    mapped = re.search(r"Mapped range checks passed \(unit (\d+), source (\w+), destination (\w+)\)", output)
    if not mapped:
        raise SystemExit("Missing flush and invalidation checks")
    return hashes.groups(), int(mapped.group(1))


def twin_hashes(log, index, unit):
    if f"GPU0 and GPU{index} identical (244 bytes, hash " not in log:
        raise SystemExit(f"GPU{index}: missing or incorrect partial buffer readback")
    invalidated = re.findall(rf"VERIFY invalidate: GPU0 and GPU{index} identical \((\d+) bytes,", log)
    if [int(n) for n in invalidated] != [unit, 2 * unit]:
        raise SystemExit(f"GPU{index}: incorrect explicitly invalidated ranges")
    # Only the frame readbacks have this size. The staging and uniform
    # buffers are also mapped but do not contain rendered pixels.
    size = 256 * 256 * 4
    same = rf"GPU0 and GPU{index} identical \({size} bytes, hash ([0-9a-f]{{16}})\)"
    diff = rf"GPU0 vs GPU{index} differ in \d+ of {size} bytes .* GPU{index} ([0-9a-f]{{16}})"
    frames = [a or b for a, b in re.findall(rf"VERIFY map: (?:{same}|{diff})", log)]
    if len(frames) != FRAMES:
        raise SystemExit(f"GPU{index}: expected {FRAMES} readbacks, got {len(frames)}")
    # Match vk_spin's unsigned 64-bit accumulation over the ordered frame hashes.
    total = 1469598103934665603
    for frame in frames:
        total = ((total ^ int(frame, 16)) * 1099511628211) & ((1 << 64) - 1)
    return frames[-1], f"{total:016x}"


def main():
    subprocess.run([BUILD / "bin" / "vk_wait_tests.exe"], check=True, timeout=10)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        root = Path(tmp)
        broadcast = root / "broadcast"
        log = ""
        try:
            primary, unit = render(broadcast)
        finally:
            path = broadcast / "vyrgpu.log"
            if path.exists():
                log = path.read_text(encoding="utf-8", errors="replace")
                shutil.copy2(path, BUILD / "vk_sync.log")
        stage = re.search(r"application device on GPU0, (\d+) shadow device\(s\).*stage 2 \(VYR_MODE=broadcast\)", log)
        if not stage:
            raise SystemExit("No mirrored device. Check that the shim loaded and both GPUs are available")
        scans = re.findall(r"physical GPU (\d+): (.+?) \(\d+ MiB\)", log)
        count = int(stage.group(1)) + 1
        # One long-lived instance and two short-lived probes. Each must
        # enumerate its own devices, including after loader handle reuse.
        members = [name for _, name in scans[:count]]
        if len(members) != count or scans != [(str(i), name) for i, name in enumerate(members)] * 3:
            raise SystemExit("Missing or inconsistent physical members across three instances")
        if len(set(members)) < 2 or len(set(members)) != len(members):
            raise SystemExit("Native comparison needs distinct GPU names")
        if "no twin" in log or "failed" in log:
            raise SystemExit("Mirror failure reported in build/vk_sync.log")
        for i, name in enumerate(members):
            mirrored = primary if i == 0 else twin_hashes(log, i, unit)
            native, _ = render(root / f"native{i}", name)
            if mirrored != native:
                raise SystemExit(f"{name}: broadcast {mirrored} differs from native {native}")
            if i == 0:
                passed, _ = render(root / "passthrough", name, passthrough=True)
                if passed != native:
                    raise SystemExit(f"{name}: pass-through {passed} differs from native {native}")
                print("Pass-through instance and device entry points match native rendering")
            print(f"GPU{i} {name}: last frame and run hashes match native")


if __name__ == "__main__":
    main()
