// vyr_probe - discovers the physical GPUs, their PCIe links and topology, and
// measures every transfer path. Writes bench/results/topology.json which the
// scheduler and the performance model consume.
//
// Usage: vyr_probe [--quick] [--out path]
#include "core/gpu.h"
#include "core/topology.h"

#include <cstring>

using namespace vyr;

static Json d3d12_caps(Gpu& g) {
  Json j = Json::object();
  ID3D12Device* d = g.device();
  D3D12_FEATURE_DATA_D3D12_OPTIONS o{};
  if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o)))) {
    j["resource_binding_tier"] = int(o.ResourceBindingTier);
    j["resource_heap_tier"] = int(o.ResourceHeapTier);
    j["cross_node_sharing_tier"] = int(o.CrossNodeSharingTier);
    j["cross_adapter_row_major_texture"] = bool(o.CrossAdapterRowMajorTextureSupported);
  }
  D3D12_FEATURE_DATA_ARCHITECTURE1 a{};
  if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &a, sizeof(a)))) {
    j["uma"] = bool(a.UMA);
    j["cache_coherent_uma"] = bool(a.CacheCoherentUMA);
  }
  D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT va{};
  if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, &va, sizeof(va)))) {
    j["va_bits_per_resource"] = va.MaxGPUVirtualAddressBitsPerResource;
    j["va_bits_per_process"] = va.MaxGPUVirtualAddressBitsPerProcess;
  }
  D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3{};
  if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &o3, sizeof(o3))))
    j["copy_queue_timestamps"] = bool(o3.CopyQueueTimestampQueriesSupported);
  D3D12_FEATURE_DATA_D3D12_OPTIONS16 o16{};
  if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &o16, sizeof(o16))))
    j["gpu_upload_heap_supported"] = bool(o16.GPUUploadHeapSupported);
  j["node_count"] = d->GetNodeCount();
  D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0};
  D3D12_FEATURE_DATA_FEATURE_LEVELS fl{3, levels, D3D_FEATURE_LEVEL_12_0};
  if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &fl, sizeof(fl))))
    j["max_feature_level"] = (fl.MaxSupportedFeatureLevel == D3D_FEATURE_LEVEL_12_2)   ? "12_2"
                             : (fl.MaxSupportedFeatureLevel == D3D_FEATURE_LEVEL_12_1) ? "12_1"
                                                                                       : "12_0";
  return j;
}

int main(int argc, char** argv) {
  bool quick = false, allow_busy = false;
  std::string out = "bench/results/topology.json";
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--quick") quick = true;
      else if (a == "--out" && i + 1 < argc && *argv[i + 1]) out = argv[++i];
      else if (a == "--allow-busy") allow_busy = true;
      else fail("Unknown or incomplete argument " + a);
    }
    auto gpus = enumerate_gpus();
    if (gpus.empty()) fail("no hardware D3D12 adapters");
    if (!ensure_gpus_idle(gpus, allow_busy)) return 2;
    Json caps = Json::array();
    for (auto& g : gpus) {
      std::printf("\n[gpu%d] %s\n", g->index(), g->name().c_str());
      auto& p = g->pci();
      std::printf("  PCI %02x:%02x.%x  link %s\n", p.bus, p.device, p.function, p.link_string().c_str());
      for (auto& n : p.upstream) std::printf("    <- %s  [%s]\n", n.description.c_str(), n.instance_id.c_str());
      auto m = g->memory_info();
      std::printf("  local budget %s (usage %s), non-local budget %s\n", fmt_bytes(m.local_budget).c_str(),
                  fmt_bytes(m.local_usage).c_str(), fmt_bytes(m.nonlocal_budget).c_str());
      Json c = d3d12_caps(*g);
      std::printf("  D3D12 caps: %s\n", c.dump(0).c_str());
      caps.push(c);
    }

    auto cuda = query_cuda_p2p();
    Json cj = Json::object();
    cj["available"] = cuda.available;
    cj["note"] = cuda.note;
    Json devs = Json::array();
    for (auto& d : cuda.devices) {
      Json o = Json::object();
      o["name"] = d.name;
      o["pci_bus_id"] = d.pci_bus_id;
      o["driver_model"] = d.tcc ? "TCC" : "WDDM";
      devs.push(o);
    }
    cj["devices"] = devs;
    Json mat = Json::array();
    std::printf("\nCUDA driver peer access matrix (informative):\n");
    for (size_t i = 0; i < cuda.can_access_peer.size(); ++i) {
      Json row = Json::array();
      for (size_t j = 0; j < cuda.can_access_peer[i].size(); ++j) {
        row.push(cuda.can_access_peer[i][j]);
        if (i != j)
          std::printf("  cuda%zu (%s) -> cuda%zu : %s\n", i, cuda.devices[i].name.c_str(), j,
                      cuda.can_access_peer[i][j] ? "PEER ACCESS" : "no peer access");
      }
      mat.push(row);
    }
    cj["can_access_peer"] = mat;

    std::printf("\nMeasuring transfer paths (%s)...\n", quick ? "quick" : "full");
    Json details;
    probe_topology(gpus, quick, &details);
    details["d3d12_caps"] = caps;
    details["cuda_p2p"] = cj;
    CreateDirectoryW(L"bench", nullptr);
    CreateDirectoryW(L"bench\\results", nullptr);
    if (!details.save(out)) fail("cannot write " + out);
    std::printf("\nSaved %s\n", out.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vyr_probe: %s\n", e.what());
    return 1;
  }
  return 0;
}
