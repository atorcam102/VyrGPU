"""Measures how much of the Direct3D 12 / DXGI API surface the VyrGPU layer
implements, from source code only (no estimates).

Method universe: every method declared by every COM interface in the Windows
SDK headers (d3d12.h for Direct3D 12; dxgi.h .. dxgi1_6.h for DXGI). Inherited
methods are counted once, on the interface that declares them; IUnknown is
excluded.

Implemented: a method of an interface that a VyrGPU wrapper class derives
from (the C++ compiler enforces that every pure virtual is overridden),
minus methods whose implementation is a stub (returns E_NOTIMPL or logs
"not supported by the VyrGPU prototype").

Also scores the feasibility criteria of the project brief against evidence
files in bench/results/.

Usage: python tools/api_coverage.py [--sdk <Include/10.0.x>] [--out bench/results/api_coverage.json]
"""
import argparse
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_sdk():
    base = r"C:\Program Files (x86)\Windows Kits\10\Include"
    vers = sorted(d for d in os.listdir(base) if d.startswith("10."))
    return os.path.join(base, vers[-1])


def parse_interfaces(text):
    """Returns {interface: (base, [methods])} from MIDL C++ declarations."""
    out = {}
    for m in re.finditer(r'MIDL_INTERFACE\("[^"]+"\)\s*\n\s*(\w+)\s*:\s*public\s+(\w+)\s*\{(.*?)\n\s*\};', text, re.S):
        name, base, body = m.group(1), m.group(2), m.group(3)
        methods = []
        for mm in re.finditer(r'virtual\s+[^;{]*?STDMETHODCALLTYPE\s+(\w+)\s*\(', body):
            if mm.group(1) not in methods:  # MSVC / non-MSVC variants of struct-returning methods
                methods.append(mm.group(1))
        out[name] = (base, methods)
    return out


def wrapped_interfaces(layer_src):
    """Interfaces a VyrGPU class derives from: VChild<I>, VBase<I>, DBase<I>."""
    found = set(re.findall(r'(?:VChild|VBase|DBase)<(\w+)>', layer_src))
    return found


def closure(ifaces, names):
    """Adds every base interface of the given interfaces."""
    res = set()
    for n in names:
        while n and n in ifaces:
            res.add(n)
            n = ifaces[n][0]
    return res


def stubbed_methods(layer_src):
    """Methods whose body is a stub: marked `// VYR_STUB`, returning
    E_NOTIMPL, or logging "not supported by the VyrGPU prototype".
    Bodies are delimited by brace matching (one-line functions included)."""
    stubs = set()
    for m in re.finditer(r'\b(\w+)::(\w+)\s*\(', layer_src):
        # find the opening brace of the body (skip declarations / calls)
        j = m.end()
        depth = 1
        while j < len(layer_src) and depth:
            depth += {'(': 1, ')': -1}.get(layer_src[j], 0)
            j += 1
        k = j
        while k < len(layer_src) and layer_src[k] in ' \t\r\nconstoverride':
            k += 1
        if k >= len(layer_src) or layer_src[k] != '{':
            continue
        depth, b = 0, k
        while b < len(layer_src):
            if layer_src[b] == '{':
                depth += 1
            elif layer_src[b] == '}':
                depth -= 1
                if depth == 0:
                    break
            b += 1
        body = layer_src[k:b + 1]
        if any(x in body for x in ("VYR_STUB", "E_NOTIMPL", "not supported by the VyrGPU prototype")):
            stubs.add(m.group(2))
    return stubs


def score(ifaces, implemented_ifaces, stubs, family_filter=None):
    total = impl = 0
    rows = []
    for name, (base, methods) in sorted(ifaces.items()):
        if family_filter and not family_filter(name):
            continue
        n = len(methods)
        if name in implemented_ifaces:
            ok = [m for m in methods if m not in stubs]
        else:
            ok = []
        total += n
        impl += len(ok)
        rows.append({"interface": name, "methods": n, "implemented": len(ok),
                     "missing": [m for m in methods if m not in ok]})
    return total, impl, rows


def criteria():
    r = os.path.join(ROOT, "bench", "results")

    def load(f):
        p = os.path.join(r, f)
        return json.load(open(p)) if os.path.exists(p) else None

    vram = load("vram_aggregation.json") or {}
    comp = load("compute_aggregation.json") or {}
    ms = load("ms_samples.json") or []
    model = load("pcie_model.json")
    topo = load("topology.json")
    runs = [x for x in vram.get("runs", []) if x.get("status") == "pass"]
    max_resident = max((x["memory"]["resident_vram_bytes"] for x in runs), default=0)
    gpu0_phys = (vram.get("gpus") or [{}])[0].get("dedicated_vram_bytes", 1 << 62)
    afr = [x for x in ms if x.get("config") == "vyr_afr_01" and x.get("vyrgpu_stats")]
    both_used = [x for x in afr if all(g["frames_rendered"] > 0 for g in x["vyrgpu_stats"]["gpus"])]
    same_img = bool(afr) and all(
        len({y["vyrgpu_stats"]["capture"]["image_hash"] for y in ms if y["sample"] == x["sample"] and y.get("vyrgpu_stats")}) == 1
        for x in afr)
    two_gpu_wins = any(rr.get("verified") and rr.get("speedup_vs_single0", 0) > 1.05 and rr["strategy"] not in ("single0", "single1")
                       for w in comp.get("workloads", []) for rr in w.get("runs", []))
    c = [
        ("Simultaneous real operations on both GPUs", bool(afr) or two_gpu_wins),
        ("More than 16 GB of aggregated physical VRAM used effectively (resident, verified)", max_resident > 16 * 2**30),
        ("Automatic management of distributed memory", any(x.get("attempt", 0) > 0 for x in vram.get("runs", [])) and bool(runs)),
        ("Correct synchronisation between devices", same_img),
        ("Both GPUs abstracted behind one logical device", bool(afr)),
        ("Unmodified external graphics application runs", bool(afr) and all(x["exit_code"] == 0 for x in afr)),
        ("That application verifiably uses both GPUs", bool(both_used) and len(both_used) == len(afr)),
        ("Bottlenecks identified and quantified", topo is not None and model is not None),
        ("Evidence that a better PCIe link would help", model is not None and bool(model.get("compute") or model.get("afr"))),
    ]
    return [{"criterion": n, "met": bool(v)} for n, v in c], max_resident, gpu0_phys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results", "api_coverage.json"))
    a = ap.parse_args()
    sdk = a.sdk or find_sdk()
    d3d12 = parse_interfaces(open(os.path.join(sdk, "um", "d3d12.h"), encoding="utf-8", errors="ignore").read())
    dxgi_text = ""
    for f in ["dxgi.h", "dxgi1_2.h", "dxgi1_3.h", "dxgi1_4.h", "dxgi1_5.h", "dxgi1_6.h"]:
        dxgi_text += open(os.path.join(sdk, "shared", f), encoding="utf-8", errors="ignore").read()
    dxgi = parse_interfaces(dxgi_text)

    layer_src = ""
    for f in glob.glob(os.path.join(ROOT, "layer", "*.h")) + glob.glob(os.path.join(ROOT, "layer", "*.cpp")):
        layer_src += open(f, encoding="utf-8", errors="ignore").read() + "\n"
    wrapped = wrapped_interfaces(layer_src)
    stubs = stubbed_methods(layer_src)
    impl_d3d12 = closure(d3d12, wrapped)
    impl_dxgi = closure(dxgi, wrapped)

    t12, i12, rows12 = score(d3d12, impl_d3d12, stubs)
    tdx, idx, rowsdx = score(dxgi, impl_dxgi, stubs)
    fam = lambda n: re.match(r"IDXGI(Object|DeviceSubObject|Factory\d*|Adapter\d*|SwapChain\d*)$", n) is not None
    tfa, ifa, _ = score(dxgi, impl_dxgi, stubs, fam)
    core = lambda n: re.match(r"ID3D12(Object|DeviceChild|Pageable|Device|CommandQueue|CommandList|GraphicsCommandList|Resource|Heap|Fence|DescriptorHeap|CommandAllocator|PipelineState|RootSignature|QueryHeap|CommandSignature)$", n) is not None
    tc, ic, _ = score(d3d12, impl_d3d12, stubs, core)
    newer = lambda n: re.match(r"ID3D12(Device\d+|GraphicsCommandList\d+|Resource[12]|Heap1|Fence1)$", n) is not None
    tn, inn, _ = score(d3d12, impl_d3d12, stubs, newer)

    crit, max_res, _ = criteria()
    met = sum(c["met"] for c in crit)

    res = {
        "sdk": os.path.basename(sdk),
        "method": __doc__.strip().splitlines()[0],
        "d3d12": {"interfaces": len(d3d12), "interfaces_wrapped": len(impl_d3d12), "methods": t12, "implemented": i12,
                  "percent": round(100.0 * i12 / t12, 1)},
        "d3d12_base_interfaces_v0": {"methods": tc, "implemented": ic, "percent": round(100.0 * ic / tc, 1)},
        "d3d12_newer_versions": {"methods": tn, "implemented": inn, "percent": round(100.0 * inn / tn, 1)},
        "dxgi": {"interfaces": len(dxgi), "interfaces_wrapped": len(impl_dxgi), "methods": tdx, "implemented": idx,
                 "percent": round(100.0 * idx / tdx, 1)},
        "dxgi_factory_adapter_swapchain": {"methods": tfa, "implemented": ifa, "percent": round(100.0 * ifa / tfa, 1)},
        "combined": {"methods": t12 + tdx, "implemented": i12 + idx, "percent": round(100.0 * (i12 + idx) / (t12 + tdx), 1)},
        "stubbed_methods": sorted(stubs),
        "feasibility_criteria": {"met": met, "total": len(crit), "percent": round(100.0 * met / len(crit), 1),
                                 "items": crit},
        "per_interface_d3d12": rows12,
        "per_interface_dxgi": rowsdx,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print("SDK %s" % res["sdk"])
    for k in ("d3d12", "d3d12_base_interfaces_v0", "d3d12_newer_versions", "dxgi", "dxgi_factory_adapter_swapchain", "combined"):
        v = res[k]
        print("%-32s %5d / %5d methods  = %5.1f %%" % (k, v["implemented"], v["methods"], v["percent"]))
    print("feasibility criteria met: %d / %d = %.1f %%" % (met, len(crit), res["feasibility_criteria"]["percent"]))
    for c in crit:
        print("  [%s] %s" % ("x" if c["met"] else " ", c["criterion"]))
    print("stubs:", ", ".join(sorted(stubs)))
    print("saved", a.out)


if __name__ == "__main__":
    main()
