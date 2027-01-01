// VyrGPU - vendor neutral PCI Express discovery.
//
// Link generation/width are read from the PnP property store (the same
// values the Windows PCI bus driver reads from the PCIe capability registers),
// so the code works across vendors. The DXGI adapter is matched to its
// PnP node through the D3DKMT adapter address (bus/device/function).
#pragma once

#include "core/common.h"

namespace vyr {

struct PciNode {
  std::string instance_id;
  std::string description;
};

struct PciInfo {
  bool valid = false;
  uint32_t bus = 0, device = 0, function = 0;
  uint32_t gen_current = 0, gen_max = 0;      // PCIe generation
  uint32_t width_current = 0, width_max = 0;  // lanes
  std::string instance_id;
  std::vector<PciNode> upstream;  // parent chain up to the root complex
  // Live link state from the vendor management library when available
  // (NVML for NVIDIA). The PnP values above are captured by the PCI bus
  // driver and can reflect an idle (power-saving) link state.
  uint32_t live_gen = 0, live_width = 0;
  std::string live_source;

  // Never combine fields from different observations.
  bool has_live_link() const;
  uint32_t effective_gen() const { return has_live_link() ? live_gen : gen_current; }
  uint32_t effective_width() const { return has_live_link() ? live_width : width_current; }
  double theoretical_bw_effective() const;

  // Theoretical unidirectional rate after coding (bytes/s), zero if unknown.
  double theoretical_bw_current() const;
  double theoretical_bw_max() const;
  std::string link_string() const;
  // True if an upstream bridge looks like a chipset/switch downstream port
  // rather than a CPU root port (heuristic: depth > 1 bridge).
  bool behind_switch() const { return upstream.size() > 2; }
};

PciInfo query_pci_info(LUID luid, uint32_t vendor_id);
// Refreshes live_gen/live_width (call while/after the link is busy).
void refresh_live_link(PciInfo& info, uint32_t vendor_id);
double pcie_lane_bandwidth(uint32_t gen);  // bytes/s per lane per direction
// GPU engine utilisation in percent from the vendor library (NVML), -1 if unknown.
int gpu_utilization(const PciInfo& info, uint32_t vendor_id);

// Peer-to-peer capability as reported by the NVIDIA CUDA driver (nvcuda.dll,
// loaded dynamically; no CUDA toolkit required). Used only as an informative
// probe of whether the vendor driver exposes direct GPU<->GPU transfers.
struct CudaP2PReport {
  bool available = false;  // nvcuda.dll present and cuInit succeeded
  struct Dev { std::string name, pci_bus_id; bool tcc = false; };
  std::vector<Dev> devices;
  std::vector<std::vector<int>> can_access_peer;  // [i][j]
  std::string note;
};
CudaP2PReport query_cuda_p2p();

}  // namespace vyr
