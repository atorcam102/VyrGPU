"""Check a new vyr_vram --sizes max report without allocating any GPU memory."""

import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(report, min_gpus):
    devices = report["gpus"]
    runs = report["runs"]
    require(len(runs) >= 2, "missing confirmation")
    require(all(r["target"] == "max" and r["attempt"] == i for i, r in enumerate(runs)),
            "expected one complete --sizes max search")
    require(not any(r.get("confirmed_max") or r["status"] == "pass" for r in runs[:-1]),
            "an intermediate result was published as the maximum")
    first, last = runs[-2:]
    require(first["status"] == "provisional" and last["status"] == "pass" and last["confirmed_max"],
            "no confirmed placement")
    limits = last["placement_limits_bytes"]
    require(len(limits) == len(devices) and sum(x > 0 for x in limits) >= min_gpus,
            "not enough contributing adapters")
    for r in (first, last):
        require(r["placement_limits_bytes"] == limits and len(r["per_gpu"]) == len(limits),
                "placement changed between confirmations")
        n = r["target_bytes"]
        mem = r["memory"]
        require(n > 0 and n == sum(limits) == mem["allocated_bytes"] == mem["resident_vram_bytes"]
                and mem["paged_to_ram_bytes"] == 0, "missing or nonlocal bytes")
        require(r["gpu_verify_words"] == 2 * (n // 4) and r["host_spot_check_bytes"] > 0,
                "incomplete readback or verification")
        for field in ("gpu_verify_errors", "gpu_incomplete_page_passes",
                      "gpu_checksum_mismatches", "host_spot_check_errors"):
            require(r[field] == 0, field)
        for g, size in enumerate(limits):
            gpu = r["per_gpu"][g]
            require(gpu["gpu"] == g and gpu["allocated_bytes"] == size <= r["live_ceiling_bytes"][g],
                    "per-GPU allocation mismatch")
            if not size:
                continue
            needed = size + r["local_usage_before_bytes"][g] + report["reserve_per_gpu_bytes"]
            require(needed <= devices[g]["dedicated_vram_bytes"], "reserve exceeded")
            if not report["probe_physical"] and not report["overcommit_bytes"]:
                require(needed <= r["local_budget_before_bytes"][g], "DXGI budget exceeded")
            require(gpu["all_pages_vram_resident"] is True and gpu["demoted_bytes_detected_by_bandwidth"] == 0
                    and gpu["page_read_GBps_min"] >= 4 * gpu["pcie_link_GBps"] > 0, "uncertain residency")
    return sum(limits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--min-gpus", type=int, default=1)
    args = parser.parse_args()
    if args.min_gpus < 1:
        parser.error("--min-gpus must be positive")
    for path in args.reports:
        try:
            total = check(json.loads(path.read_text(encoding="utf-8")), args.min_gpus)
        except (OSError, ValueError, TypeError, IndexError, KeyError) as error:
            parser.error(f"{path}: {error}")
        print(f"{path}: {total // (1 << 20)} MiB checked twice, residency ESTIMATED from bandwidth")
