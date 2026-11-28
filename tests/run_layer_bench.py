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
import time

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
    h = re.search(r"image hash ([0-9a-f]+)", out)
    adapter = re.search(r"Adapter: (.*)", out)
    return {
        "exit_code": p.returncode,
        "fps": float(fps.group(1)) if fps else None,
        "ms_per_frame": float(fps.group(2)) if fps else None,
        "image_hash": h.group(1) if h else None,
        "adapter": adapter.group(1).strip() if adapter else None,
        "log_tail": out.strip().splitlines()[-3:],
    }


def wait_idle(threshold=15, idle_s=5, max_wait_s=120):
    """Benchmark hygiene: wait until no GPU is busy with another process."""
    t0, since = time.time(), None
    while time.time() - t0 < max_wait_s:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        busy = any(int(x) > threshold for x in out.split() if x.strip().isdigit())
        since = None if busy else (since or time.time())
        if since and time.time() - since >= idle_s:
            return True
        time.sleep(1)
    print("WARNING: GPUs did not become idle; results may be contaminated")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "bin", "dx12_spin.exe"))
    ap.add_argument("--layer", default=os.path.join(ROOT, "build", "layer_bin"))
    ap.add_argument("--work", default=os.path.join(ROOT, "build", "layer_bench"))
    ap.add_argument("--load", type=int, default=3000)
    ap.add_argument("--instances", type=int, default=1)
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--capture", type=int, default=201)
    ap.add_argument("--patterns", default="1;0,1;0,0,1;0,0,0,1;0,0,0,0,0,1")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results", "layer_afr.json"))
    ap.add_argument("--app-args", default="", help="extra arguments for the application, e.g. --modern")
    a = ap.parse_args()

    native_dir = os.path.join(a.work, "native")
    layer_dir = os.path.join(a.work, "layer")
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
        for f in ("vyrgpu_stats.json", "vyrgpu.log"):
            try:
                os.remove(os.path.join(cwd, f))
            except FileNotFoundError:
                pass
        r = run(os.path.join(cwd, exe_name), args + ["--out", name + ".bmp"], env, cwd)
        r["name"] = name
        r["env"] = env
        sp = os.path.join(cwd, "vyrgpu_stats.json")
        if os.path.exists(sp):
            with open(sp) as f:
                r["vyrgpu_stats"] = json.load(f)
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
    results["all_runs_succeeded"] = all(r["exit_code"] == 0 for r in results["runs"])
    results["all_images_match_native"] = results["all_runs_succeeded"] and all(
        r["image_hash"] == ref for r in results["runs"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("all runs succeeded:", results["all_runs_succeeded"])
    print("images identical to native in every configuration:", results["all_images_match_native"])
    print("saved", a.out)


if __name__ == "__main__":
    main()
