"""Runs an unmodified D3D12 executable natively and through the VyrGPU layer
under several configurations, and records frame rate, per-GPU frame counts
and image hashes (correctness: every configuration must produce the same
pixels for the captured frame).

Usage:
  python tests/run_layer_bench.py --exe build/bin/dx12_spin.exe --load 3000 \
      --frames 400 --out bench/results/layer_afr.json

The executable is copied into a scratch folder together with the layer DLLs
(app-local deployment); the original stays untouched. Configurations:
  native            : no layer
  vyr_primary       : virtual adapter, everything executed on GPU0
  vyr_afr_<pattern> : alternate frame rendering with the given GPU pattern
  vyr_broadcast     : every GPU executes every frame (consistency mode)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from d3d12_checks import check_presented, wait_idle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(exe, args, env_extra, cwd):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("VYR_"):
            del env[k]
    env.update(env_extra)
    p = subprocess.run([exe] + args, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    fps = re.search(r"([\d.]+) fps \(([\d.]+) ms/frame\)", out)
    h = re.search(r"Captured frame (\d+) .*\(image hash ([0-9a-f]{16})\)", out)
    adapter = re.search(r"Adapter: (.*)", out)
    return {
        "exit_code": p.returncode,
        "fps": float(fps.group(1)) if fps else None,
        "ms_per_frame": float(fps.group(2)) if fps else None,
        "capture_frame": int(h.group(1)) if h else None,
        "image_hash": h.group(2) if h else None,
        "queue_checks_passed": ("Swap chain resize checks passed" in out and
                                "Queue batch and fence checks passed" in out and
                                "Post-present query readback passed" in out),
        "split_readback_passed": "Split readback ranges passed" in out,
        "adapter": adapter.group(1).strip() if adapter else None,
        "log_tail": out.strip().splitlines()[-3:],
    }


def check_run(r, frames, capture, queue_checks, cwd):
    if r["exit_code"] != 0:
        return "application failed"
    if r["capture_frame"] != capture or not r["image_hash"]:
        return "missing or unexpected capture"
    if queue_checks and not r["queue_checks_passed"]:
        return "queue checks did not run"
    if queue_checks and frames >= 4 and not r["split_readback_passed"]:
        return "missing check for adjacent readback ranges"
    image = Path(cwd) / (r["name"] + ".bmp")
    if not image.is_file() or image.stat().st_size <= 54:
        return "missing application image"
    mode = r["env"].get("VYR_MODE")
    virtual = "VyrGPU Virtual Graphics Adapter" in (r["adapter"] or "")
    if not r["adapter"] or virtual != bool(mode):
        return "unexpected adapter"
    if not mode:
        return None
    stats = r.get("vyrgpu_stats", {})
    gpus = stats.get("gpus", [])
    if stats.get("mode") != mode or not gpus or stats.get("frames") != frames:
        return "missing or incomplete layer stats"
    if queue_checks:
        error = check_presented(stats, r["env"], capture, cwd)
        if error:
            return error
        if (stats["capture"]["image_hash"] != r["image_hash"] or
                (Path(cwd) / "vyrgpu_capture.bmp").read_bytes() != image.read_bytes()):
            return "presented pixels differ from the application readback"
    counts = [g["command_lists_executed"] for g in gpus]
    if mode == "primary" and (not counts[0] or any(counts[1:])):
        return "primary mode did not run exclusively on GPU0"
    if mode == "broadcast" and (len(counts) < 2 or not counts[0] or len(set(counts)) != 1):
        return "unequal broadcast batches"
    if mode == "afr" and stats.get("afr_auto") != (r["env"]["VYR_AFR"] == "auto"):
        return "unexpected AFR mode"
    if mode == "afr" and r["env"]["VYR_AFR"] != "auto":
        pattern = [int(x) for x in r["env"]["VYR_AFR"].split(",")]
        if stats.get("afr_pattern") != pattern:
            return "requested AFR pattern was not applied"
        if max(pattern) >= len(gpus):
            return "requested AFR GPU unavailable"
        # The first frame always initializes every GPU and presents on GPU0.
        expected = [1] + [0] * (len(gpus) - 1)
        for i in range(1, frames):
            expected[pattern[i % len(pattern)]] += 1
        if expected != [g["frames_rendered"] for g in gpus]:
            return "unexpected AFR distribution"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "bin", "dx12_spin.exe"))
    ap.add_argument("--layer", default=os.path.join(ROOT, "build", "layer_bin"))
    ap.add_argument("--work", default=os.path.join(ROOT, "build", "layer_bench"))
    ap.add_argument("--load", type=int, default=3000)
    ap.add_argument("--instances", type=int, default=1)
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--capture", type=int, help="zero-based frame, default 201 or the last frame for shorter runs")
    ap.add_argument("--patterns", default="1;0,1;0,0,1;0,0,0,1;0,0,0,0,0,1")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results", "layer_afr.json"))
    ap.add_argument("--app-args", default="", help="extra arguments for the application, e.g. --modern")
    a = ap.parse_args()
    if a.frames < 1:
        ap.error("--frames must be positive")
    if a.capture is None:
        a.capture = min(201, a.frames - 1)
    if not 0 <= a.capture < a.frames:
        ap.error("--capture must be between 0 and --frames minus one")
    if any(not re.fullmatch(r"auto|[0-9]+(?:,[0-9]+)*", p) for p in a.patterns.split(";")):
        ap.error("expected semicolon-separated GPU index lists or auto")

    native_dir = os.path.abspath(os.path.join(a.work, "native"))
    layer_dir = os.path.abspath(os.path.join(a.work, "layer"))
    for d in (native_dir, layer_dir):
        os.makedirs(d, exist_ok=True)
    exe_name = os.path.basename(a.exe)
    shutil.copy2(a.exe, native_dir)
    shutil.copy2(a.exe, layer_dir)
    for dll in ("vyrgpu.dll", "dxgi.dll", "d3d12.dll", "d3d11.dll"):
        shutil.copy2(os.path.join(a.layer, dll), layer_dir)

    args = ["--frames", str(a.frames), "--capture", str(a.capture), "--load", str(a.load),
            "--instances", str(a.instances), "--hidden"] + a.app_args.split()
    results = {"config": {"exe": exe_name, "app_args": a.app_args, "load": a.load, "instances": a.instances, "frames": a.frames,
                          "capture_frame": a.capture}, "runs": []}

    def record(name, cwd, env):
        wait_idle()
        queue_checks = "--queue-checks" in args
        if queue_checks and env:
            env = dict(env, VYR_CAPTURE=str(a.capture))
        presented = name + "_presented.bmp"
        for f in ("vyrgpu_stats.json", "vyrgpu.log", "vyrgpu_capture.bmp", name + ".bmp", presented):
            try:
                os.remove(os.path.join(cwd, f))
            except FileNotFoundError:
                pass
        r = run(os.path.join(cwd, exe_name), args + ["--out", name + ".bmp"], env, cwd)
        r["name"] = name
        r["env"] = env
        sp = os.path.join(cwd, "vyrgpu_stats.json")
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as f:
                r["vyrgpu_stats"] = json.load(f)
        r["error"] = check_run(r, a.frames, a.capture, queue_checks, cwd)
        if queue_checks and env:
            capture = Path(cwd) / "vyrgpu_capture.bmp"
            if capture.is_file():
                shutil.copy2(capture, Path(cwd) / presented)
            if not r["error"]:
                reference = Path(native_dir) / "native.bmp"
                if not reference.is_file():
                    r["error"] = "missing native BMP"
                elif (Path(cwd) / (name + ".bmp")).read_bytes() != reference.read_bytes():
                    r["error"] = "application image differs from the native BMP"
        if r["error"]:
            print(name, r["error"], *r["log_tail"], sep="\n")
        results["runs"].append(r)
        frames = ""
        if "vyrgpu_stats" in r:
            frames = " frames/GPU " + "/".join(str(g["frames_rendered"]) for g in r["vyrgpu_stats"]["gpus"])
        print("%-26s %8s fps  %8s ms/frame  hash %s  exit %d%s" % (name, r["fps"], r["ms_per_frame"], r["image_hash"],
                                                                 r["exit_code"], frames))
        sys.stdout.flush()
        return r

    native = record("native", native_dir, {})
    record("vyr_primary", layer_dir, {"VYR_MODE": "primary"})
    for p in a.patterns.split(";"):
        record("vyr_afr_" + p.replace(",", ""), layer_dir, {"VYR_MODE": "afr", "VYR_AFR": p})
    record("vyr_broadcast", layer_dir, {"VYR_MODE": "broadcast"})

    ref = native["image_hash"]
    # A crashed or failed run is a failure, never skipped.
    results["all_runs_succeeded"] = all(not r["error"] for r in results["runs"])
    results["all_images_match_native"] = results["all_runs_succeeded"] and all(
        r["image_hash"] == ref for r in results["runs"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("all runs succeeded:", results["all_runs_succeeded"])
    print("images identical to native in every configuration:", results["all_images_match_native"])
    print("saved", a.out)
    return 0 if results["all_images_match_native"] else 1


if __name__ == "__main__":
    sys.exit(main())
