// vyr_model - performance model of VyrGPU built from measurements.
//
// Inputs (produced by the other tools):
//   bench/results/topology.json             link measurements (vyr_probe)
//   bench/results/compute_aggregation.json  kernel rates, measured runs (vyr_compute)
//   bench/results/layer_afr.json            transparent layer frame times (tests/run_layer_bench.py)
//   bench/results/layer_overhead.json       optional: light-load layer run (CPU overhead)
//
// Output: bench/results/pcie_model.json and a report on stdout. Every number
// is tagged MEASURED (taken from a benchmark on this machine) or ESTIMATED
// (computed by the model for a link that was not physically available).
//
// Link scaling assumption (documented, explicit): effective bandwidth of a
// PCIe link = measured efficiency of the current link (measured / theoretical)
// x theoretical bandwidth of the target link, capped by the upstream port of
// the slot. Fixed per-transfer latency is software/DMA-setup dominated and
// kept at its measured value.
#include "core/json.h"
#include "core/pci.h"
#include "core/scheduler.h"
#include "core/topology.h"

#include <algorithm>
#include <cstring>

using namespace vyr;

namespace {

struct Link {
  std::string name;
  uint32_t gen, lanes;
  bool measured;
};

Json opt_load(const std::string& p) {
  try { return Json::load(p); } catch (...) { return Json(); }
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir = "bench/results/";
  double uplink_cap_GBps = 0;  // 0 = auto (chipset uplink when behind a switch)
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--dir" && i + 1 < argc) dir = argv[++i];
    else if (a == "--uplink-cap" && i + 1 < argc) uplink_cap_GBps = std::stod(argv[++i]);
  }
  try {
    Json topo_j = Json::load(dir + "topology.json");
    TopologyProfile topo = TopologyProfile::from_json(topo_j);
    Json comp = opt_load(dir + "compute_aggregation.json");
    Json layer = opt_load(dir + "layer_afr.json");
    Json layer_light = opt_load(dir + "layer_overhead.json");
    Json out = Json::object();

    // ---------------- measured link of the secondary GPU ----------------
    const Json& g1 = topo_j["gpus"][1];
    const Json& pc = g1["pcie"];
    uint32_t gen = uint32_t(pc["live_gen"].num(pc["gen_current"].num()));
    uint32_t lanes = uint32_t(pc["live_width"].num(pc["width_current"].num()));
    double theo = pcie_lane_bandwidth(gen) * lanes;
    double h2d = topo.gpus[1].h2d.bandwidth, d2h = topo.gpus[1].d2h.bandwidth;
    const PairProfile* x10 = topo.pair(1, 0);
    const PairProfile* x01 = topo.pair(0, 1);
    double cross = x10 ? x10->cross_adapter.bandwidth : h2d;
    double eff_h2d = h2d / theo, eff_d2h = d2h / theo, eff_cross = cross / theo;
    bool behind_switch = g1["pcie"]["upstream"].size() > 2;
    // AM5 chipset (Promontory 21) uplink: PCIe 4.0 x4 to the CPU. Slots wired
    // through the chipset share it; ~85% payload efficiency is assumed.
    double cap = uplink_cap_GBps > 0 ? uplink_cap_GBps * 1e9 : (behind_switch ? pcie_lane_bandwidth(4) * 4 * 0.85 : 1e30);
    std::printf("MEASURED secondary link: PCIe Gen%u x%u, theoretical %.2f GB/s, H2D %.3f GB/s (eff %.0f%%), D2H %.3f GB/s "
                "(eff %.0f%%), cross-adapter %.3f GB/s, duplex factor %.2f, %s\n",
                gen, lanes, theo / 1e9, h2d / 1e9, eff_h2d * 100, d2h / 1e9, eff_d2h * 100, cross / 1e9,
                topo.gpus[1].duplex_factor, behind_switch ? "behind chipset switch" : "CPU root port");
    Json mj = Json::object();
    mj["tag"] = "MEASURED";
    mj["gen"] = gen;
    mj["lanes"] = lanes;
    mj["theoretical_GBps"] = theo / 1e9;
    mj["h2d_GBps"] = h2d / 1e9;
    mj["d2h_GBps"] = d2h / 1e9;
    mj["cross_adapter_GBps"] = cross / 1e9;
    mj["efficiency_h2d"] = eff_h2d;
    mj["behind_chipset_switch"] = behind_switch;
    mj["latency_h2d_us"] = topo.gpus[1].h2d.latency_s * 1e6;
    mj["latency_cross_us"] = x10 ? x10->cross_adapter.latency_s * 1e6 : 0.0;
    out["measured_link"] = mj;

    std::vector<Link> links = {{"PCIe 3.0 x1", 3, 1, gen == 3 && lanes == 1},
                               {"PCIe 3.0 x4", 3, 4, gen == 3 && lanes == 4},
                               {"PCIe 3.0 x8", 3, 8, gen == 3 && lanes == 8},
                               {"PCIe 3.0 x16", 3, 16, gen == 3 && lanes == 16},
                               {"PCIe 4.0 x4 (chipset slot)", 4, 4, gen == 4 && lanes == 4}};
    auto scaled = [&](const Link& L, double eff, double measured_bw) {
      if (L.measured) return measured_bw;
      return std::min(eff * pcie_lane_bandwidth(L.gen) * L.lanes, cap);
    };

    // ---------------- link table ----------------
    Json lt = Json::array();
    std::printf("\n%-28s %-9s %10s %10s %12s %14s %14s\n", "link", "tag", "H2D GB/s", "D2H GB/s", "cross GB/s",
                "1080p frame ms", "4K frame ms");
    for (auto& L : links) {
      double lh = scaled(L, eff_h2d, h2d), ld = scaled(L, eff_d2h, d2h), lc = scaled(L, eff_cross, cross);
      double lat = x10 ? x10->cross_adapter.latency_s : 1e-4;
      double f1080 = lat + 1920.0 * 1080 * 4 / lc, f4k = lat + 3840.0 * 2160 * 4 / lc;
      std::printf("%-28s %-9s %10.2f %10.2f %12.2f %14.2f %14.2f\n", L.name.c_str(), L.measured ? "MEASURED" : "ESTIMATED",
                  lh / 1e9, ld / 1e9, lc / 1e9, f1080 * 1e3, f4k * 1e3);
      Json o = Json::object();
      o["link"] = L.name;
      o["tag"] = L.measured ? "MEASURED" : "ESTIMATED";
      o["h2d_GBps"] = lh / 1e9;
      o["d2h_GBps"] = ld / 1e9;
      o["cross_adapter_GBps"] = lc / 1e9;
      o["frame_copy_1080p_ms"] = f1080 * 1e3;
      o["frame_copy_4k_ms"] = f4k * 1e3;
      o["page_in_1GiB_ms"] = 1073741824.0 / lh * 1e3;
      lt.push(o);
    }
    out["links"] = lt;

    // ---------------- compute workloads ----------------
    if (!comp.is_null()) {
      std::printf("\nCompute workloads: predicted speed-up of the bandwidth-aware schedule vs RTX 5070 Ti alone\n");
      std::printf("%-18s", "workload");
      for (auto& L : links) std::printf(" %14s", L.name.substr(0, 12).c_str());
      std::printf("   measured(x1)\n");
      Json cw = Json::array();
      for (auto& w : comp["workloads"].items()) {
        WorkProfile prof{uint64_t(w["items"].num()), w["in_bytes_per_item"].num(), w["out_bytes_per_item"].num(),
                         uint64_t(w["chunk_items"].num())};
        std::vector<DeviceCost> base(2);
        for (int g = 0; g < 2; ++g) {
          base[g].rate = w["cost_model"][size_t(g)]["kernel_items_per_s"].num();
          base[g].h2d = topo.gpus[g].h2d;
          base[g].d2h = topo.gpus[g].d2h;
          base[g].duplex = topo.gpus[g].duplex_factor;
          base[g].fixed_s = 0.3e-3;
        }
        double measured_best = 0;
        for (auto& r : w["runs"].items())
          if (r["strategy"].str() != "single0" && r["verified"].boolean())
            measured_best = std::max(measured_best, r["speedup_vs_single0"].num());
        std::printf("%-18s", w["name"].str().c_str());
        Json jo = Json::object();
        jo["workload"] = w["name"];
        Json per = Json::array();
        for (auto& L : links) {
          auto d = base;
          if (!L.measured) {
            d[1].h2d.bandwidth = scaled(L, eff_h2d, h2d);
            d[1].d2h.bandwidth = scaled(L, eff_d2h, d2h);
          }
          auto dec = split_bandwidth_aware(d, prof);
          double sp = dec.predicted_single_s / dec.predicted_s;
          std::printf(" %13.2fx", sp);
          Json o = Json::object();
          o["link"] = L.name;
          o["tag"] = L.measured ? "MODEL_AT_MEASURED_LINK" : "ESTIMATED";
          o["predicted_speedup"] = sp;
          o["share_gpu1"] = dec.shares[1];
          per.push(o);
        }
        std::printf("   %.2fx\n", measured_best);
        jo["projections"] = per;
        jo["measured_best_speedup_x1"] = measured_best;
        cw.push(jo);
      }
      out["compute"] = cw;
    }

    // ---------------- transparent layer (AFR) ----------------
    if (!layer.is_null()) {
      double t_native = 0, t_primary = 0, t_gpu1 = 0;
      double best_afr = 1e30;
      std::string best_name;
      for (auto& r : layer["runs"].items()) {
        double ms = r["ms_per_frame"].num();
        std::string n = r["name"].str();
        if (n == "native") t_native = ms;
        else if (n == "vyr_primary") t_primary = ms;
        else if (n == "vyr_afr_1") t_gpu1 = ms;
        if (n.rfind("vyr_afr_", 0) == 0 && ms > 0 && ms < best_afr) { best_afr = ms; best_name = n; }
      }
      double frame_bytes = 1280.0 * 720 * 4;  // dx12_spin swap chain
      double c_x1 = (x10 ? x10->cross_adapter.latency_s : 1e-4) * 1e3 + frame_bytes / cross * 1e3;
      double t1_render = std::max(0.05, t_gpu1 - c_x1);
      std::printf("\nTransparent layer (AFR) with load=%d: MEASURED native %.3f ms, VyrGPU primary %.3f ms, "
                  "all frames on GPU1 %.3f ms (of which composite transfer ~%.3f ms ESTIMATED from link), best AFR %s %.3f ms\n",
                  int(layer["config"]["load"].num()), t_native, t_primary, t_gpu1, c_x1, best_name.c_str(), best_afr);
      Json lj = Json::object();
      lj["measured"] = Json::object();
      lj["measured"]["native_ms"] = t_native;
      lj["measured"]["vyr_primary_ms"] = t_primary;
      lj["measured"]["vyr_all_on_gpu1_ms"] = t_gpu1;
      lj["measured"]["best_afr_ms"] = best_afr;
      lj["measured"]["best_afr_config"] = best_name;
      lj["measured"]["speedup_best_afr_vs_native"] = t_native / best_afr;
      Json pj = Json::array();
      std::printf("%-28s %-9s %14s %14s %16s %16s\n", "link", "tag", "720p fps", "1080p fps", "4K fps", "speedup(720p)");
      for (auto& L : links) {
        double lc = scaled(L, eff_cross, cross);
        double lat = (x10 ? x10->cross_adapter.latency_s : 1e-4) * 1e3;
        auto fps = [&](double px_scale, double bytes) {
          double t0 = t_primary * px_scale, t1 = t1_render * px_scale;
          double c = lat + bytes / lc * 1e3;
          return 1000.0 / t0 + 1000.0 / (t1 + c);  // ideal weighted AFR
        };
        double f720 = fps(1.0, frame_bytes);
        double f1080 = fps(2.25, 1920.0 * 1080 * 4);
        double f4k = fps(9.0, 3840.0 * 2160 * 4);
        std::printf("%-28s %-9s %14.1f %14.1f %16.1f %15.2fx\n", L.name.c_str(), "ESTIMATED", f720, f1080, f4k,
                    f720 / (1000.0 / t_primary));
        Json o = Json::object();
        o["link"] = L.name;
        o["tag"] = "ESTIMATED";
        o["afr_fps_720p"] = f720;
        o["afr_fps_1080p"] = f1080;
        o["afr_fps_4k"] = f4k;
        o["afr_speedup_vs_gpu0_720p"] = f720 / (1000.0 / t_primary);
        pj.push(o);
      }
      lj["projections"] = pj;
      lj["assumptions"] =
          "Pixel-bound frames scale with pixel count; ideal AFR weighting (each GPU gets frames in proportion to its "
          "throughput); GPU1 per-frame cost = render + cross-adapter copy of the finished frame; GPU0 composite copy "
          "assumed free (on its copy path).";
      out["afr"] = lj;
    }

    // ---------------- overhead decomposition ----------------
    Json od = Json::object();
    if (!layer_light.is_null()) {
      double tn = 0, tp = 0, tb = 0;
      for (auto& r : layer_light["runs"].items()) {
        if (r["name"].str() == "native") tn = r["ms_per_frame"].num();
        if (r["name"].str() == "vyr_primary") tp = r["ms_per_frame"].num();
        if (r["name"].str() == "vyr_broadcast") tb = r["ms_per_frame"].num();
      }
      od["virtualization_overhead_ms_per_frame"] = tp - tn;
      od["virtualization_overhead_note"] =
          "MEASURED, light frame (CPU-bound): VyrGPU primary minus native. Cost of mirrored recording (each command is "
          "recorded on both physical lists) plus handle/address translation and upload-shadow sync.";
      od["broadcast_extra_ms_per_frame"] = tb - tp;
      std::printf("\nMEASURED virtualization overhead (light frames): %.3f ms/frame (native %.3f, VyrGPU primary %.3f)\n",
                  tp - tn, tn, tp);
    }
    if (!comp.is_null()) {
      double host = 0, chunks = 0;
      for (auto& w : comp["workloads"].items())
        for (auto& r : w["runs"].items())
          for (auto& p : r["per_gpu"].items()) {
            host += p["host_record_submit_ms"].num();
            chunks += p["chunks"].num();
          }
      od["scheduler_overhead_us_per_chunk"] = chunks > 0 ? host / chunks * 1e3 : 0.0;
      std::printf("MEASURED scheduler/submission overhead: %.1f us per chunk (record + submit, 3 queues)\n",
                  chunks > 0 ? host / chunks * 1e3 : 0.0);
    }
    od["sync_cost_cross_adapter_us"] = x10 ? x10->cross_adapter.latency_s * 1e6 : 0.0;
    od["sync_cost_note"] = "MEASURED: smallest cross-adapter transfer round trip (shared fences + 2 queue hops).";
    std::printf("MEASURED cross-adapter synchronisation latency: %.0f us (GPU1->GPU0), %.0f us (GPU0->GPU1)\n",
                x10 ? x10->cross_adapter.latency_s * 1e6 : 0.0, x01 ? x01->cross_adapter.latency_s * 1e6 : 0.0);
    out["overheads"] = od;

    out.save(dir + "pcie_model.json");
    std::printf("\nSaved %spcie_model.json\n", dir.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vyr_model: %s\n", e.what());
    return 1;
  }
  return 0;
}
