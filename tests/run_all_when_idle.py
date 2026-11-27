"""Waits until every GPU has been idle (utilisation below 15%) for a sustained
period, then runs the full VyrGPU benchmark suite. Used so measurements are
never taken while another application (e.g. a game) is using the GPUs.

Usage: python tests/run_all_when_idle.py [--max-wait-h 6] [--idle-s 60]
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "bin")


def utilisation():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if x.strip().isdigit()]


def step(name, cmd):
    print("\n##### %s: %s" % (name, " ".join(cmd)), flush=True)
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    print("##### %s finished with exit code %d in %.0f s" % (name, r.returncode, time.time() - t), flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-wait-h", type=float, default=6)
    ap.add_argument("--idle-s", type=int, default=60)
    a = ap.parse_args()
    t0 = time.time()
    idle_since = None
    while True:
        u = utilisation()
        busy = any(x > 15 for x in u)
        now = time.time()
        if busy:
            idle_since = None
        elif idle_since is None:
            idle_since = now
        if idle_since and now - idle_since >= a.idle_s:
            break
        if now - t0 > a.max_wait_h * 3600:
            print("GPUs never became idle; giving up", flush=True)
            return 3
        time.sleep(10)
    print("GPUs idle for %d s (utilisation %s) after waiting %.0f min" % (a.idle_s, u, (time.time() - t0) / 60), flush=True)
    py = sys.executable
    step("probe", [os.path.join(BIN, "vyr_probe.exe")])
    step("compute", [os.path.join(BIN, "vyr_compute.exe")])
    step("layer_overhead", [py, "tests/run_layer_bench.py", "--load", "0", "--frames", "600", "--patterns", "1;0,1",
                            "--out", "bench/results/layer_overhead.json"])
    step("layer_afr", [py, "tests/run_layer_bench.py", "--load", "4000", "--frames", "400",
                       "--out", "bench/results/layer_afr.json"])
    step("layer_afr_heavy", [py, "tests/run_layer_bench.py", "--load", "16000", "--frames", "200", "--capture", "150",
                             "--out", "bench/results/layer_afr_heavy.json"])
    step("model", [os.path.join(BIN, "vyr_model.exe")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
