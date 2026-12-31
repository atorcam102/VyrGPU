"""Runs Microsoft's official DirectX-Graphics-Samples (D3D12HelloWorld), built
from unmodified source, natively and through the VyrGPU layer.

Each sample's output folder (exe, Agility SDK D3D12\\ folder, shaders) is
copied to build/ms_samples/<config>/<sample>; for VyrGPU configurations the
layer DLLs are added next to the exe. The sample window is shown
without activation, runs for --seconds, then receives WM_CLOSE (the samples
render on WM_PAINT and exit normally on close). VyrGPU writes
vyrgpu_stats.json (frames per GPU, capture hash of frame --capture).

Usage: python tests/run_ms_samples.py [--seconds 5] [--capture 101]
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import shutil
import subprocess
import time

from d3d12_checks import check_presented, wait_idle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "external", "DirectX-Graphics-Samples", "Samples", "Desktop", "D3D12HelloWorld", "src")
SAMPLES = ["HelloTriangle", "HelloFrameBuffering", "HelloConstBuffers", "HelloTexture", "HelloBundles"]
LAYER = os.path.join(ROOT, "build", "layer_bin")
WORK = os.path.join(ROOT, "build", "ms_samples")

user32 = ctypes.windll.user32
WM_CLOSE = 0x0010
EnumWindowsProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def windows_of(pid):
    found = []

    def cb(hwnd, _):
        p = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == pid and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(EnumWindowsProc(cb), 0)
    return found


def run_one(exe_dir, exe, env_extra, seconds):
    env = {k: v for k, v in os.environ.items() if not k.startswith("VYR_")}
    env.update(env_extra)
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 4  # SW_SHOWNOACTIVATE: do not steal focus
    t0 = time.time()
    p = subprocess.Popen([os.path.join(exe_dir, exe)], cwd=exe_dir, env=env, startupinfo=si)
    time.sleep(seconds)
    alive = p.poll() is None
    if alive:
        for h in windows_of(p.pid):
            user32.PostMessageW(h, WM_CLOSE, 0, 0)
    try:
        code = p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        code = "killed"
    return {"alive_after_run": alive, "exit_code": code, "wall_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--capture", type=int, default=101)
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results", "ms_samples.json"))
    a = ap.parse_args()
    if a.capture < 0 or a.seconds <= 0:
        ap.error("expected a nonnegative capture frame and positive duration")
    configs = [("native", None), ("vyr_primary", {"VYR_MODE": "primary"}),
               ("vyr_afr_01", {"VYR_MODE": "afr", "VYR_AFR": "0,1"}), ("vyr_afr_1", {"VYR_MODE": "afr", "VYR_AFR": "1"})]
    results, passed = [], True
    for s in SAMPLES:
        src = os.path.join(SRC, s, "bin", "x64", "Release")
        exe = "D3D12%s.exe" % s
        if not os.path.exists(os.path.join(src, exe)):
            print("missing", exe)
            passed = False
            continue
        hashes = {}
        reference = None
        for name, env in configs:
            d = os.path.join(WORK, name, s)
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(src, d, ignore=shutil.ignore_patterns("vyrgpu_stats.json", "vyrgpu_capture.bmp",
                                                                  "vyrgpu.log", "vyrgpu.ini"))
            if env is not None:
                for dll in ("vyrgpu.dll", "dxgi.dll", "d3d12.dll", "d3d11.dll"):
                    shutil.copy2(os.path.join(LAYER, dll), d)
                env = dict(env, VYR_CAPTURE=str(a.capture), VYR_DRED="1")
            wait_idle()
            r = run_one(d, exe, env or {}, a.seconds)
            r.update({"sample": s, "config": name})
            sp = os.path.join(d, "vyrgpu_stats.json")
            if os.path.exists(sp):
                with open(sp, encoding="utf-8") as f:
                    r["vyrgpu_stats"] = json.load(f)
            error = None
            if not r["alive_after_run"] or r["exit_code"] != 0:
                error = "application failed or exited early"
            elif env is None:
                if "vyrgpu_stats" in r:
                    error = "native run loaded the layer"
            else:
                error = check_presented(r.get("vyrgpu_stats", {}), env, a.capture, d)
                if not error:
                    with open(os.path.join(d, "vyrgpu_capture.bmp"), "rb") as bmp:
                        image = bmp.read()
                    if reference is None:
                        reference = image
                    elif reference != image:
                        error = "presented pixels differ from the primary BMP"
                if not error:
                    hashes[name] = r["vyrgpu_stats"]["capture"]["image_hash"]
            r["error"] = error
            if error:
                print(s, name, error, flush=True)
                passed = False
            lp = os.path.join(d, "vyrgpu.log")
            if os.path.exists(lp):
                with open(lp, errors="replace") as f:
                    r["log_tail"] = f.read().splitlines()[-6:]
            st = r.get("vyrgpu_stats")
            per = "/".join(str(g["frames_rendered"]) for g in st["gpus"]) if st else "-"
            cap = st["capture"] if st else {}
            print("%-20s %-12s exit=%-6s alive=%s frames/GPU=%-10s capture f%s gpu%s %s" % (
                s, name, r["exit_code"], r["alive_after_run"], per, cap.get("frame"), cap.get("rendered_by_gpu"),
                cap.get("image_hash")), flush=True)
            results.append(r)
        identical = len(set(hashes.values())) == 1 and len(hashes) == len(configs) - 1
        print("   -> captured frames identical across VyrGPU configs: %s" % identical, flush=True)
        passed = passed and identical
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", a.out)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
