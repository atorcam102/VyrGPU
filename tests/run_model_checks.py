"""Exercise the offline model against private copies of the recorded reports."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL = BUILD / "bin" / "vyr_model.exe"
REPORTS = ROOT / "bench" / "results"
TOPOLOGY = "topology.json"
COMPUTE = "compute_aggregation.json"
AFR = "layer_afr.json"
LIGHT = "layer_overhead.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check(work):
    output = work / "projection.json"

    def run(*extra, reject=None):
        previous = output.read_bytes() if output.exists() else None
        process = subprocess.run(
            [MODEL, "--dir", work, "--out", output, *extra],
            cwd=work, capture_output=True, timeout=30,
        )
        error = process.stderr.decode(errors="replace")
        if reject is not None:
            require(process.returncode == 1 and reject in error, f"Expected rejection for {reject!r}, got {error!r}")
            require(output.read_bytes() == previous, "Rejected input replaced the last good report")
            return
        require(process.returncode == 0, f"Model failed ({process.returncode}): {error}")
        return load(output)

    def invalid(name, change, reason):
        path = work / name
        original = path.read_bytes()
        data = load(path)
        change(data)
        try:
            path.write_text(json.dumps(data), encoding="utf-8")
            run(reject=reason)
        finally:
            path.write_bytes(original)

    # Keep the actual link, transfer samples and timings from the repository.
    # Modified copies below are rejection cases, never benchmark evidence.
    path = work / TOPOLOGY
    shutil.copyfile(REPORTS / TOPOLOGY, path)
    topo = load(path)
    link = topo["gpus"][1]["pcie"]
    baseline = run()
    require("compute" not in baseline and "afr" not in baseline, "Missing reports produced projections")
    require(sum(row["tag"] == "MEASURED" for row in baseline["links"]) == 1, "Missing measured link")
    require(all(row["copy_times_tag"] == "ESTIMATED" for row in baseline["links"]), "Unlabeled time estimate")

    # A missing NVML width must select the complete PnP pair.
    original = path.read_bytes()
    link["live_width"] = 0
    path.write_text(json.dumps(topo), encoding="utf-8-sig")
    fallback = run()["measured_link"]
    require(fallback["link_source"] == "PnP", "Did not fall back to PnP")
    require((fallback["gen"], fallback["lanes"]) == (link["gen_current"], link["width_current"]),
            "Mixed live and PnP observations")
    path.write_bytes(original)

    invalid(TOPOLOGY, lambda d: d["gpus"].reverse(), "index order")
    invalid(TOPOLOGY, lambda d: d["pairs"].clear(), "cross-adapter")
    invalid(TOPOLOGY, lambda d: d["pairs"].pop(), "cross-adapter")
    invalid(TOPOLOGY, lambda d: d["gpus"][1]["h2d"].update(bandwidth_GBps=0), "bandwidth")
    invalid(TOPOLOGY, lambda d: d["gpus"][1]["pcie"].update(live_gen=0, gen_current=0), "PCIe link")

    def keep_primary(report):
        report["gpus"] = report["gpus"][:1]
        report["pairs"] = []

    invalid(TOPOLOGY, keep_primary, "GPU0 and GPU1")
    run("--uplink-cap", "2oops", reject="--uplink-cap")
    run("--uplink-cap", "-1", reject="--uplink-cap")
    run("--out", str(work / "absent" / "out.json"), reject="Cannot write")
    run("--out", str(work / TOPOLOGY), reject="overwrite input report")
    run("--out", str(work / COMPUTE), reject="overwrite input report")
    require(path.read_bytes() == original and not (work / COMPUTE).exists(), "Overwrote an input path")
    # Writing over a directory fails at publication, after staging the JSON.
    occupied = work / "existing_directory"
    occupied.mkdir()
    before = set(work.iterdir())
    run("--out", str(occupied), reject="Cannot write")
    require(set(work.iterdir()) == before, "Failed write left a staged report")

    for name in (AFR, LIGHT, COMPUTE):
        shutil.copyfile(REPORTS / name, work / name)
    full = run()
    require(full["afr"]["measured"]["best_afr_config"] != "vyr_afr_1", "Single GPU won mixed AFR")
    require(len(full["compute"]) == len(load(work / COMPUTE)["workloads"]), "Lost compute workloads")
    require(all(p["tag"] == "ESTIMATED" for w in full["compute"] for p in w["projections"]),
            "Reported a predicted speed-up as measured")
    invalid(AFR, lambda d: d["runs"][0].update(exit_code=1), "layer run")
    invalid(AFR, lambda d: d["runs"][0].update(image_hash=None), "layer run")
    invalid(AFR, lambda d: d.update(all_images_match_native=False), "layer checks")
    invalid(AFR, lambda d: d["config"].update(app_args="--modern --queue-checks"), "synchronous captures")
    invalid(AFR, lambda d: d["runs"][1]["vyrgpu_stats"].update(frames=1), "layer mode or frame count")
    invalid(AFR, lambda d: d["runs"][1].update(capture_frame=0), "capture frame")
    invalid(LIGHT, lambda d: d["runs"][0].update(ms_per_frame=0), "ms_per_frame")
    invalid(COMPUTE, lambda d: d["workloads"][0]["runs"][0].update(verified=False), "Unverified compute")
    invalid(COMPUTE, lambda d: d["workloads"][0].update(items=1), "Incomplete compute coverage")
    invalid(COMPUTE, lambda d: d["workloads"][0].update(chunk_items=-1), "chunk_items")
    invalid(COMPUTE, lambda d: d["workloads"][0]["cost_model"][1].update(h2d_GBps=1), "link rates")
    invalid(COMPUTE, lambda d: d["workloads"][0]["runs"][0].update(wall_ms_median=1), "compute median")
    invalid(COMPUTE, lambda d: d["workloads"][0]["runs"][0].update(median_repetition=0), "compute median")
    invalid(COMPUTE, lambda d: d["workloads"][0]["runs"][2].update(speedup_vs_single0=99), "compute speedup")
    invalid(COMPUTE, lambda d: d["workloads"][0]["runs"][0]["per_gpu"][0].update(chunks=0), "compute chunk")
    invalid(COMPUTE, lambda d: d["workloads"][0]["runs"][1].update(strategy="single0"), "duplicate compute")
    invalid(COMPUTE, lambda d: d["dag"][0]["runs"][1].update(crossings=1), "DAG coverage")
    invalid(COMPUTE, lambda d: d["dag"][0]["runs"][1].update(transfer_phase_ms=1e6), "DAG transfer")
    for broken in (b'{"runs":[', b'{"a":1}{}', b'"\\u0', b'"bad\\', b'{"a":0,"a":1}', b'{"a":NaN}',
                   b'{"n":01}', b'{"n":1e}', b'{"n":1e500}', b'{"a":"\\ud800"}'):
        (work / AFR).write_bytes(broken)
        run(reject="json:")
    require(not (work / "pcie_model.json").exists(), "Ignored the output path")


if __name__ == "__main__":
    if not MODEL.is_file():
        raise SystemExit("Build vyr_model first")
    with tempfile.TemporaryDirectory(prefix="model-checks-", dir=BUILD) as folder:
        check(Path(folder))
    print("Offline model checks passed")
