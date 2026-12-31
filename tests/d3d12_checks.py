"""Shared preconditions and image checks for the D3D12 runners."""
import re
import struct
import subprocess
import time
from pathlib import Path


def gpu_utilization():
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        rows = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10).stdout.splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Cannot query GPU utilization: {exc}") from exc
    if not rows or not all(row.strip().isdigit() and 0 <= int(row) <= 100 for row in rows):
        raise SystemExit("Cannot verify GPU utilization with nvidia-smi")
    return [int(row) for row in rows]


def wait_idle(threshold=15, idle_s=5, max_wait_s=120):
    start, since = time.monotonic(), None
    while time.monotonic() - start < max_wait_s:
        busy = any(x > threshold for x in gpu_utilization())
        now = time.monotonic()
        since = None if busy else (since or now)
        if since is not None and now - since >= idle_s:
            return
        time.sleep(1)
    raise SystemExit("GPUs did not become idle, aborting benchmark")


def check_presented(stats, env, frame, directory):
    """A missing capture has a default hash in the stats file. Check its provenance first."""
    gpus = stats.get("gpus", [])
    cap = stats.get("capture", {})
    if stats.get("mode") != env["VYR_MODE"] or stats.get("frames", 0) <= frame:
        return "missing or incomplete layer stats"
    if cap.get("frame") != frame or not re.fullmatch(r"[0-9a-f]{16}", cap.get("image_hash", "")):
        return "missing or unexpected presented frame"
    gpu = cap.get("rendered_by_gpu", -1)
    if not 0 <= gpu < len(gpus) or not gpus[gpu]["frames_rendered"]:
        return "no frames recorded on the capture GPU"
    if env["VYR_MODE"] == "afr" and env["VYR_AFR"] != "auto":
        pattern = [int(x) for x in env["VYR_AFR"].split(",")]
        if stats.get("afr_auto") is not False or stats.get("afr_pattern") != pattern:
            return "unexpected AFR configuration"
        if max(pattern) >= len(gpus) or gpu != (pattern[frame % len(pattern)] if frame else 0):
            return "unexpected AFR capture GPU"
    elif env["VYR_MODE"] != "afr" and gpu != 0:
        return "expected a GPU0 capture"
    bmp = Path(directory) / "vyrgpu_capture.bmp"
    if not bmp.is_file():
        return "missing presented image"
    with bmp.open("rb") as stream:
        header = stream.read(54)
    if len(header) != 54 or header[:2] != b"BM":
        return "missing or truncated BMP header"
    size, offset, dib, width, height, planes, depth, compression, pixels = struct.unpack_from(
        "<I4xIIiiHHII", header, 2)
    if (offset != 54 or dib != 40 or width <= 0 or height <= 0 or planes != 1 or depth != 32 or
            compression or pixels != width * height * 4 or size != offset + pixels or size != bmp.stat().st_size):
        return "invalid or incomplete presented image"
    return None
