// vyr_model - performance model of VyrGPU built from measurements.
//
// Inputs (produced by the other tools):
//   bench/results/topology.json             link measurements (vyr_probe)
//   bench/results/compute_aggregation.json  kernel rates, measured runs (vyr_compute)
//   bench/results/layer_afr.json            transparent layer frame times (tests/run_layer_bench.py)
//   bench/results/layer_overhead.json       optional: light-load layer run (CPU overhead)
//
// Output: bench/results/pcie_model.json and a report on stdout. Every number
// is tagged MEASURED (taken from a benchmark) or ESTIMATED (calculated,
// including projections using the measured link).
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
#include <cmath>
#include <filesystem>
#include <set>

using namespace vyr;

namespace {

struct Link {
  std::string name;
  uint32_t gen, lanes;
  bool measured;
};

Json opt_load(const std::string& p) {
  if (!std::filesystem::exists(p)) return Json();
  auto report = Json::load(p);
  if (report.type() != Json::Type::Object) fail("Expected an object in " + p);
  return report;
}

double positive(const Json& j, const std::string& key) {
  const double v = j.nonnegative(key);
  if (v <= 0) fail("Expected a positive value for " + key);
  return v;
}

void check_layer(const Json& report, const Json& gpus, const std::string& filename) {
  if (report.is_null()) return;
  if (!report["all_images_match_native"].boolean() ||
      (report.has("all_runs_succeeded") && !report["all_runs_succeeded"].boolean()))
    fail("Failed layer checks in " + filename);
  std::set<std::string> names;
  std::string hash;
  for (const auto& r : report["runs"].items()) {
    const auto& name = r["name"].str();
    const auto& image = r["image_hash"].str();
    if (name.empty() || !names.insert(name).second || r["exit_code"].num(-1) != 0 ||
        !r["error"].str().empty() || image.empty() || (!hash.empty() && hash != image))
      fail("Invalid or inconsistent layer run in " + filename);
    hash = image;
    positive(r, "ms_per_frame");
    if (name == "native") continue;
    const auto& devices = r["vyrgpu_stats"]["gpus"];
    if (devices.items().size() != 2 || devices[0]["name"].str() != gpus[0]["name"].str() ||
        devices[1]["name"].str() != gpus[1]["name"].str())
      fail("Layer GPU order does not match topology in " + filename);
  }
  if (!names.contains("native") || !names.contains("vyr_primary")) fail("Missing baselines in " + filename);
}

PciInfo read_link(const Json& pc) {
  auto field = [&](const char* key) { return pc.has(key) ? uint32_t(pc.count(key, UINT32_MAX)) : 0u; };
  PciInfo link;
  link.live_gen = field("live_gen");
  link.live_width = field("live_width");
  link.gen_current = field("gen_current");
  link.width_current = field("width_current");
  if ((pc.has("valid") && !pc["valid"].boolean()) || !link.theoretical_bw_effective())
    fail("No usable PCIe link for GPU1 in topology.json");
  return link;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string dir = "bench/results/", output;
    double uplink_cap_GBps = 0;  // 0 = auto (chipset uplink when behind a switch)
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (i + 1 >= argc || !*argv[i + 1]) fail("Missing value for " + a);
      const std::string value = argv[++i];
      if (a == "--dir") dir = value;
      else if (a == "--out") output = value;
      else if (a == "--uplink-cap") {
        size_t end = 0;
        uplink_cap_GBps = std::stod(value, &end);
        if (end != value.size() || uplink_cap_GBps < 0 || !std::isfinite(uplink_cap_GBps * 1e9))
          fail("Invalid --uplink-cap");
      } else fail("Unknown argument " + a);
    }
    if (dir.back() != '/' && dir.back() != '\\') dir += '/';
    if (output.empty()) output = dir + "pcie_model.json";
    const Json topo_j = Json::load(dir + "topology.json");
    TopologyProfile topo = TopologyProfile::from_json(topo_j);
    if (topo.gpus.size() < 2) fail("The PCIe model requires measurements for GPU0 and GPU1");
    const Json comp = opt_load(dir + "compute_aggregation.json");
    const Json layer = opt_load(dir + "layer_afr.json");
    const Json layer_light = opt_load(dir + "layer_overhead.json");
    check_layer(layer, topo_j["gpus"], "layer_afr.json");
    check_layer(layer_light, topo_j["gpus"], "layer_overhead.json");
    Json out = Json::object();

    // ---------------- measured link of the secondary GPU ----------------
    const Json& g1 = topo_j["gpus"][1];
    const Json& pc = g1["pcie"];
    const auto link = read_link(pc);
    const uint32_t gen = link.effective_gen(), lanes = link.effective_width();
    const double theo = link.theoretical_bw_effective();
    double h2d = topo.gpus[1].h2d.bandwidth, d2h = topo.gpus[1].d2h.bandwidth;
    const PairProfile* x10 = topo.pair(1, 0);
    const PairProfile* x01 = topo.pair(0, 1);
    if (!x10 || !x01) fail("Missing cross-adapter measurements for GPU1 -> GPU0 or GPU0 -> GPU1");
    const double cross = x10->cross_adapter.bandwidth;
    double eff_h2d = h2d / theo, eff_d2h = d2h / theo, eff_cross = cross / theo;
    bool behind_switch = g1["pcie"]["upstream"].size() > 2;
    // AM5 chipset (Promontory 21) uplink: PCIe 4.0 x4 to the CPU. Slots wired
    // through the chipset share it; ~85% payload efficiency is assumed.
    double cap = uplink_cap_GBps > 0 ? uplink_cap_GBps * 1e9 : (behind_switch ? pcie_lane_bandwidth(4) * 4 * 0.85 : 1e30);
    std::printf("Secondary link: PCIe Gen%u x%u, ESTIMATED theoretical %.2f GB/s, "
                "MEASURED H2D %.3f GB/s (eff %.0f%%), D2H %.3f GB/s (eff %.0f%%), "
                "cross-adapter %.3f GB/s, duplex factor %.2f, %s\n",
                gen, lanes, theo / 1e9, h2d / 1e9, eff_h2d * 100, d2h / 1e9, eff_d2h * 100, cross / 1e9,
                topo.gpus[1].duplex_factor, behind_switch ? "behind chipset switch" : "CPU root port");
    Json mj = Json::object();
    mj["tag"] = "MEASURED";
    mj["link_source"] = link.has_live_link() ? "live" : "PnP";
    mj["theoretical_tag"] = "ESTIMATED";
    mj["gen"] = gen;
    mj["lanes"] = lanes;
    mj["theoretical_GBps"] = theo / 1e9;
    mj["h2d_GBps"] = h2d / 1e9;
    mj["d2h_GBps"] = d2h / 1e9;
    mj["cross_adapter_GBps"] = cross / 1e9;
    mj["efficiency_h2d"] = eff_h2d;
    mj["behind_chipset_switch"] = behind_switch;
    mj["latency_h2d_us"] = topo.gpus[1].h2d.latency_s * 1e6;
    mj["latency_cross_us"] = x10->cross_adapter.latency_s * 1e6;
    out["measured_link"] = mj;

    std::vector<Link> links = {{"PCIe 3.0 x1", 3, 1, gen == 3 && lanes == 1},
                               {"PCIe 3.0 x4", 3, 4, gen == 3 && lanes == 4},
                               {"PCIe 3.0 x8", 3, 8, gen == 3 && lanes == 8},
                               {"PCIe 3.0 x16", 3, 16, gen == 3 && lanes == 16},
                               {"PCIe 4.0 x4", 4, 4, gen == 4 && lanes == 4}};
    if (std::none_of(links.begin(), links.end(), [](const Link& l) { return l.measured; }))
      links.insert(links.begin(), {"PCIe " + std::to_string(gen) + ".0 x" + std::to_string(lanes), gen, lanes, true});
    out["link_assumptions"] = "Bandwidth uses measured efficiency and the selected upstream cap. "
                              "Copy times are ESTIMATED from fitted latency plus bytes divided by bandwidth.";
    out["uplink_cap_GBps"] = uplink_cap_GBps > 0 || behind_switch ? Json(cap / 1e9) : Json();
    auto scaled = [&](const Link& L, double eff, double measured_bw) {
      if (L.measured) return measured_bw;
      return std::min(eff * pcie_lane_bandwidth(L.gen) * L.lanes, cap);
    };

    // ---------------- link table ----------------
    Json lt = Json::array();
    std::printf("\nBandwidth tags refer to the link rates. Frame and page copy times are ESTIMATED.\n");
    std::printf("%-28s %-9s %10s %10s %12s %14s %14s\n", "link", "tag", "H2D GB/s", "D2H GB/s", "cross GB/s",
                "1080p frame ms", "4K frame ms");
    for (auto& L : links) {
      double lh = scaled(L, eff_h2d, h2d), ld = scaled(L, eff_d2h, d2h), lc = scaled(L, eff_cross, cross);
      double lat = x10->cross_adapter.latency_s;
      double f1080 = lat + 1920.0 * 1080 * 4 / lc, f4k = lat + 3840.0 * 2160 * 4 / lc;
      std::printf("%-28s %-9s %10.2f %10.2f %12.2f %14.2f %14.2f\n", L.name.c_str(), L.measured ? "MEASURED" : "ESTIMATED",
                  lh / 1e9, ld / 1e9, lc / 1e9, f1080 * 1e3, f4k * 1e3);
      Json o = Json::object();
      o["link"] = L.name;
      o["tag"] = L.measured ? "MEASURED" : "ESTIMATED";
      o["copy_times_tag"] = "ESTIMATED";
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
    double host = 0, chunks = 0;
    if (!comp.is_null()) {
      if (comp["workloads"].items().empty() && comp["dag"].items().empty()) fail("Empty compute report");
      if (comp.has("all_verified") && !comp["all_verified"].boolean()) fail("Failed compute verification");
      if (comp.has("gpu_names")) {
        const auto& names = comp["gpu_names"];
        if (names.items().size() != 2 || names[0].str() != topo_j["gpus"][0]["name"].str() ||
            names[1].str() != g1["name"].str())
          fail("Compute GPU order does not match topology");
      }
      for (const auto& dag : comp["dag"].items())
        for (const auto& run : dag["runs"].items())
          if (!run["verified"].boolean()) fail("Unverified DAG result in compute report");
    }
    if (!comp["workloads"].items().empty()) {
      std::printf("\nCompute workloads: ESTIMATED bandwidth-aware speed-up vs GPU0 alone\n");
      std::printf("%-18s", "workload");
      for (auto& L : links) std::printf(" %14s", L.name.substr(0, 12).c_str());
      std::printf("   MEASURED(x%u)\n", lanes);
      Json cw = Json::array();
      for (auto& w : comp["workloads"].items()) {
        WorkProfile prof{w.count("items"), w.nonnegative("in_bytes_per_item"), w.nonnegative("out_bytes_per_item"),
                         w.count("chunk_items")};
        if (!prof.items || !prof.chunk_items || w["name"].str().empty() || w["cost_model"].items().size() != 2)
          fail("The compute model requires a named workload and cost data for exactly two GPUs");
        std::vector<DeviceCost> base(2);
        for (int g = 0; g < 2; ++g) {
          const auto& cost = w["cost_model"][size_t(g)];
          if (cost.count("gpu") != size_t(g)) fail("Compute GPU order does not match topology");
          base[g].rate = positive(cost, "kernel_items_per_s");
          base[g].h2d = topo.gpus[g].h2d;
          base[g].d2h = topo.gpus[g].d2h;
          base[g].duplex = topo.gpus[g].duplex_factor;
          base[g].fixed_s = 0.3e-3;
        }
        double measured_best = 0;
        bool baseline = false;
        for (const auto& r : w["runs"].items()) {
          if (!r["verified"].boolean() || r["per_gpu"].items().size() != 2) fail("Unverified compute result");
          const double speedup = positive(r, "speedup_vs_single0");
          uint64_t total = 0;
          int active = 0;
          for (size_t g = 0; g < 2; ++g) {
            const auto& gpu = r["per_gpu"][g];
            if (gpu.count("gpu") != g) fail("Unexpected compute GPU index");
            const auto items = gpu.count("items");
            const auto count = gpu.count("chunks");
            if ((!items) != (!count)) fail("Inconsistent compute chunk count");
            total += items;
            active += items > 0;
            host += gpu.nonnegative("host_record_submit_ms");
            chunks += double(count);
          }
          if (total != prof.items) fail("Incomplete compute coverage");
          if (r["strategy"].str() == "single0") baseline = r["per_gpu"][0].count("items") == prof.items;
          if (active == 2) measured_best = std::max(measured_best, speedup);
        }
        if (!baseline) fail("Missing verified GPU0 baseline");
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
          o["tag"] = "ESTIMATED";
          o["at_measured_link"] = L.measured;
          o["predicted_speedup"] = sp;
          o["share_gpu1"] = dec.shares[1];
          per.push(o);
        }
        if (measured_best > 0) std::printf("   %.2fx\n", measured_best);
        else std::puts("   unavailable");
        jo["projections"] = per;
        const Json best = measured_best > 0 ? Json(measured_best) : Json();
        jo["measured_best_speedup"] = best;
        if (lanes == 1) jo["measured_best_speedup_x1"] = best;
        cw.push(jo);
      }
      out["compute"] = cw;
    }

    // ---------------- transparent layer (AFR) ----------------
    if (!layer.is_null()) {
      double t_native = 0, t_primary = 0, t_gpu1 = 0;
      double best_afr = 0;
      std::string best_name;
      const auto frames = layer["config"].count("frames");
      if (layer["config"]["exe"].str() != "dx12_spin.exe" || frames < 2)
        fail("The AFR projection requires a dx12_spin run with multiple frames");
      for (auto& r : layer["runs"].items()) {
        double ms = r["ms_per_frame"].num();
        std::string n = r["name"].str();
        if (n == "native") t_native = ms;
        else if (n == "vyr_primary") t_primary = ms;
        else if (n.starts_with("vyr_afr_")) {
          const auto& devices = r["vyrgpu_stats"]["gpus"];
          if (devices.items().size() != 2) fail("AFR requires frame counts for two GPUs");
          const auto primary = devices[0].count("frames_rendered");
          const auto secondary = devices[1].count("frames_rendered");
          if (!primary || primary + secondary != frames) fail("Incomplete AFR frame counts");
          // Frame zero is always on GPU0, even for the GPU1 baseline.
          if (n == "vyr_afr_1") {
            if (primary != 1) fail("Invalid GPU1 baseline");
            t_gpu1 = ms;
          } else if (primary > 1 && secondary && (!best_afr || ms < best_afr)) {
            best_afr = ms;
            best_name = n;
          }
        }
      }
      if (!t_gpu1 || !best_afr) fail("Missing GPU1 baseline or mixed-GPU AFR run");
      double frame_bytes = 1280.0 * 720 * 4;  // dx12_spin swap chain
      double copy_ms = x10->cross_adapter.latency_s * 1e3 + frame_bytes / cross * 1e3;
      double t1_render = t_gpu1 - copy_ms;
      if (t1_render <= 0) fail("Estimated frame copy exceeds the GPU1 time. Check topology and frame measurements");
      std::printf("\nTransparent layer (AFR) with load=%d: MEASURED native %.3f ms, VyrGPU primary %.3f ms, "
                  "GPU1 pattern %.3f ms (composite transfer ~%.3f ms ESTIMATED from link), best AFR %s %.3f ms\n",
                  int(layer["config"].count("load", INT_MAX)), t_native, t_primary, t_gpu1, copy_ms,
                  best_name.c_str(), best_afr);
      Json lj = Json::object();
      lj["measured"] = Json::object();
      lj["measured"]["tag"] = "MEASURED";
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
        double lat = x10->cross_adapter.latency_s * 1e3;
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
    od["tag"] = "MEASURED";
    if (!layer_light.is_null()) {
      double tn = 0, tp = 0, tb = 0;
      for (auto& r : layer_light["runs"].items()) {
        if (r["name"].str() == "native") tn = r["ms_per_frame"].num();
        if (r["name"].str() == "vyr_primary") tp = r["ms_per_frame"].num();
        if (r["name"].str() == "vyr_broadcast") tb = r["ms_per_frame"].num();
      }
      if (!tb) fail("Missing broadcast run in layer_overhead.json");
      od["virtualization_overhead_ms_per_frame"] = tp - tn;
      od["virtualization_overhead_note"] =
          "MEASURED, light frame (CPU-bound): VyrGPU primary minus native. Cost of mirrored recording (each command is "
          "recorded on both physical lists) plus handle/address translation and upload-shadow sync.";
      od["broadcast_extra_ms_per_frame"] = tb - tp;
      std::printf("\nMEASURED virtualization overhead (light frames): %.3f ms/frame (native %.3f, VyrGPU primary %.3f)\n",
                  tp - tn, tn, tp);
    }
    if (chunks > 0) {
      od["scheduler_overhead_us_per_chunk"] = host / chunks * 1e3;
      std::printf("MEASURED scheduler/submission overhead: %.1f us per chunk (record + submit, 3 queues)\n",
                  host / chunks * 1e3);
    }
    od["sync_cost_cross_adapter_us"] = x10->cross_adapter.latency_s * 1e6;
    od["sync_cost_note"] = "MEASURED: smallest cross-adapter transfer round trip (shared fences + 2 queue hops).";
    std::printf("MEASURED cross-adapter synchronisation latency: %.0f us (GPU1->GPU0), %.0f us (GPU0->GPU1)\n",
                x10->cross_adapter.latency_s * 1e6, x01->cross_adapter.latency_s * 1e6);
    out["overheads"] = od;

    if (!out.save(output)) fail("Cannot write " + output);
    std::printf("\nSaved %s\n", output.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vyr_model: %s\n", e.what());
    return 1;
  }
  return 0;
}
