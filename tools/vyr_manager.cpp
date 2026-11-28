// vyr_manager: finds the GPUs and the installed applications, and turns the
// VyrGPU virtual adapter on or off per application.
//
//   vyr_manager gpus
//   vyr_manager scan [--json FILE]
//   vyr_manager status
//   vyr_manager enable  <name | path to .exe | folder> [--mode afr|primary|broadcast] [--afr auto|PATTERN]
//                       [--force]
//   vyr_manager disable <name | path to .exe | folder>
//
// "enable" copies vyrgpu.dll and the dxgi/d3d12/d3d11 forwarders next to the
// application's executable and writes vyrgpu.ini there (the layer reads its
// settings from that file when the store launcher gives it no environment).
// Every file it writes is listed with its content hash in
// vyrgpu_manifest.txt; "disable" deletes exactly those files, and only if
// they are unchanged. Files it did not write are never overwritten or
// deleted. Nothing outside the application's folder is touched.
//
// Applications that ship an anti-cheat system are refused; there is no
// override (AGENTS.md rule 7).
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;

namespace {

// ---------------------------------------------------------------------------
std::string u8(const fs::path& p) {
  auto s = p.u8string();
  return std::string(s.begin(), s.end());
}
std::string u8(const std::wstring& w) { return u8(fs::path(w)); }
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(tolower(c)); });
  return s;
}
std::string lower_name(const fs::path& p) { return lower(u8(p.filename())); }
std::string json_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (c == '\n') o += "\\n";
    else o += c;
  }
  return o;
}

uint64_t file_hash(const fs::path& p) {  // FNV-1a 64: identity check, not security
  std::ifstream f(p, std::ios::binary);
  if (!f) return 0;
  uint64_t h = 1469598103934665603ull;
  char buf[1 << 16];
  while (f) {
    f.read(buf, sizeof(buf));
    for (std::streamsize i = 0; i < f.gcount(); ++i) h = (h ^ uint8_t(buf[i])) * 1099511628211ull;
  }
  return h;
}

std::string read_text(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// ---------------------------------------------------------------------------
// PE inspection. The image is mapped as a resource (LOAD_LIBRARY_AS_IMAGE_RESOURCE):
// sections are laid out at their RVAs, and no code runs.
struct PeInfo {
  bool ok = false;
  bool x64 = false;
  std::set<std::string> dlls;  // imported + delay-imported, lower case
};

using NameSink = void (*)(const char*, void*);

bool pe_walk(const BYTE* base, bool* x64, NameSink sink, void* ctx) {
  __try {
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return false;
    const IMAGE_DATA_DIRECTORY* dd;
    if (nt->OptionalHeader.Magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
      *x64 = nt->FileHeader.Machine == IMAGE_FILE_MACHINE_AMD64;
      dd = reinterpret_cast<const IMAGE_NT_HEADERS64*>(nt)->OptionalHeader.DataDirectory;
    } else {
      *x64 = false;
      dd = reinterpret_cast<const IMAGE_NT_HEADERS32*>(nt)->OptionalHeader.DataDirectory;
    }
    if (DWORD rva = dd[IMAGE_DIRECTORY_ENTRY_IMPORT].VirtualAddress)
      for (auto* d = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + rva); d->Name; ++d)
        sink(reinterpret_cast<const char*>(base + d->Name), ctx);
    if (DWORD rva = dd[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT].VirtualAddress)
      for (auto* d = reinterpret_cast<const IMAGE_DELAYLOAD_DESCRIPTOR*>(base + rva); d->DllNameRVA; ++d)
        if (d->Attributes.RvaBased) sink(reinterpret_cast<const char*>(base + d->DllNameRVA), ctx);
    // Export forwarders ("vyrgpu.VyrCreateDXGIFactory2"): the VyrGPU forwarder
    // DLLs have no imports of their own, only exports that point at vyrgpu.dll.
    const auto& ed = dd[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (ed.VirtualAddress) {
      auto* e = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + ed.VirtualAddress);
      auto* funcs = reinterpret_cast<const DWORD*>(base + e->AddressOfFunctions);
      for (DWORD i = 0; i < e->NumberOfFunctions && i < 4096; ++i)
        if (funcs[i] >= ed.VirtualAddress && funcs[i] < ed.VirtualAddress + ed.Size) {
          char mod[64] = "fwd:";
          const char* f = reinterpret_cast<const char*>(base + funcs[i]);
          size_t k = 4;
          while (*f && *f != '.' && k + 1 < sizeof(mod)) mod[k++] = *f++;
          mod[k] = 0;
          sink(mod, ctx);
        }
      // Exported names starting with "VyrGPU_" mark VyrGPU's own DLLs (the Vulkan shim).
      auto* names = reinterpret_cast<const DWORD*>(base + e->AddressOfNames);
      for (DWORD i = 0; i < e->NumberOfNames && i < 4096; ++i) {
        const char* n = reinterpret_cast<const char*>(base + names[i]);
        if (strncmp(n, "VyrGPU_", 7) == 0) {
          char tag[64] = "exp:";
          strncat_s(tag, n, _TRUNCATE);
          sink(tag, ctx);
        }
      }
    }
    return true;
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    return false;
  }
}

PeInfo inspect_pe(const fs::path& p) {
  PeInfo info;
  HMODULE h = LoadLibraryExW(p.c_str(), nullptr, LOAD_LIBRARY_AS_IMAGE_RESOURCE | LOAD_LIBRARY_AS_DATAFILE);
  if (!h) return info;
  auto* base = reinterpret_cast<const BYTE*>(reinterpret_cast<ULONG_PTR>(h) & ~ULONG_PTR(3));
  info.ok = pe_walk(
      base, &info.x64, [](const char* n, void* c) { static_cast<PeInfo*>(c)->dlls.insert(lower(n)); }, &info);
  FreeLibrary(h);
  return info;
}

// ---------------------------------------------------------------------------
struct App {
  std::string name, store;
  fs::path dir, exe;
  std::string engine = "unknown";
  std::set<std::string> apis;
  std::vector<std::string> anticheat;
  bool x64 = true;
  std::string state;  // "off", "on", "on (manual copy)", "conflict: ..."
};

const char* kLayerFiles[] = {"vyrgpu.dll", "dxgi.dll", "d3d12.dll", "d3d11.dll"};
// Vulkan shim: built only when the Vulkan SDK is available, installed when present.
const char* kOptionalFiles[] = {"vulkan-1.dll"};
std::vector<std::string> all_layer_names() {
  std::vector<std::string> v(std::begin(kLayerFiles), std::end(kLayerFiles));
  v.insert(v.end(), std::begin(kOptionalFiles), std::end(kOptionalFiles));
  return v;
}
const char* kLayerOutputs[] = {"vyrgpu.log", "vyrgpu_stats.json", "vyrgpu_fps.csv"};
constexpr const char* kManifest = "vyrgpu_manifest.txt";

bool skip_exe_name(const std::string& n) {
  static const char* bad[] = {"unins",     "crash",        "redist",        "setup",       "install",
                              "vc_",       "dxsetup",      "dotnet",        "webhelper",   "report",
                              "helper",    "easyanticheat", "battleye",     "beservice",   "start_protected",
                              "prereq",    "ue4prereq",    "ueprereq",      "updater",     "cefprocess",
                              "vyr_",      "dx12_spin"};
  for (auto* b : bad)
    if (n.find(b) != std::string::npos) return true;
  return false;
}

bool skip_dir_name(const std::string& n) {
  return n == "_commonredist" || n == "redist" || n == "__installer" || n == "thirdparty" || n == "prereq" ||
         n == "directx" || n == "vcredist" || n == "support";
}

void add_apis_from(const std::set<std::string>& dlls, std::set<std::string>& apis) {
  for (auto& d : dlls) {
    if (d == "d3d12.dll") apis.insert("D3D12");
    else if (d == "d3d11.dll") apis.insert("D3D11");
    else if (d == "d3d9.dll") apis.insert("D3D9");
    else if (d == "vulkan-1.dll") apis.insert("Vulkan");
    else if (d == "opengl32.dll") apis.insert("OpenGL");
    else if (d == "nvcuda.dll" || d.rfind("cudart64", 0) == 0) apis.insert("CUDA");
  }
}

// Folders with an anti-cheat system: VyrGPU is never enabled there.
std::vector<std::string> find_anticheat(const fs::path& dir) {
  static const std::pair<const char*, const char*> marks[] = {
      {"easyanticheat", "Easy Anti-Cheat"}, {"start_protected_game", "Easy Anti-Cheat"},
      {"battleye", "BattlEye"},             {"beclient", "BattlEye"},
      {"vgk", "Riot Vanguard"},             {"xigncode", "XIGNCODE3"},
      {"gameguard", "nProtect GameGuard"},  {"pnkbstr", "PunkBuster"},
      {"punkbuster", "PunkBuster"},         {"equ8", "EQU8"},
      {"faceit", "FACEIT"},                 {"anticheatexpert", "ACE"},
      {"mhyprot", "mhyprot"},               {"denuvo-anti-cheat", "Denuvo Anti-Cheat"},
      {"eac_launcher", "Easy Anti-Cheat"},  {"atvi-randgrid", "Ricochet"}};
  std::set<std::string> found;
  std::error_code ec;
  for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
       it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (ec) break;
    if (it.depth() > 5) { it.disable_recursion_pending(); continue; }
    std::string n = lower_name(it->path());
    for (auto& [m, label] : marks)
      if (n.find(m) != std::string::npos) found.insert(label);
  }
  return {found.begin(), found.end()};
}

fs::path choose_exe(const fs::path& dir) {
  fs::path best;
  long long best_score = LLONG_MIN;
  std::error_code ec;
  for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
       it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (ec) break;
    if (it->is_directory(ec)) {
      if (it.depth() >= 4 || skip_dir_name(lower_name(it->path()))) it.disable_recursion_pending();
      continue;
    }
    std::string n = lower_name(it->path());
    if (n.size() < 5 || n.substr(n.size() - 4) != ".exe" || skip_exe_name(n)) continue;
    auto pe = inspect_pe(it->path());
    if (!pe.ok) continue;
    std::set<std::string> apis;
    add_apis_from(pe.dlls, apis);
    long long score = (long long)(it->file_size(ec) >> 20);
    if (n.find("-shipping.exe") != std::string::npos) score += 1000;
    if (!apis.empty()) score += 500;
    if (pe.dlls.count("dxgi.dll")) score += 200;
    if (fs::exists(it->path().parent_path() / "UnityPlayer.dll")) score += 800;
    if (score > best_score) best_score = score, best = it->path();
  }
  return best;
}

bool imports_vyrgpu(const fs::path& dll) {
  auto pe = inspect_pe(dll);
  return pe.ok && (pe.dlls.count("vyrgpu.dll") || pe.dlls.count("fwd:vyrgpu") || pe.dlls.count("exp:vyrgpu_vulkanshim"));
}

std::map<std::string, uint64_t> read_manifest(const fs::path& dir) {
  std::map<std::string, uint64_t> m;
  std::ifstream f(dir / kManifest);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto tab = line.find('\t');
    if (tab == std::string::npos) continue;
    m[line.substr(0, tab)] = std::stoull(line.substr(tab + 1), nullptr, 16);
  }
  return m;
}

std::string layer_state(const fs::path& dir) {
  auto man = read_manifest(dir);
  if (!man.empty()) {
    for (auto& [f, h] : man)
      if (!fs::exists(dir / f)) return "on (incomplete: " + f + " missing)";
    return "on";
  }
  bool any_ours = false;
  std::vector<std::string> foreign;
  for (auto& f : all_layer_names()) {
    fs::path p = dir / f;
    if (!fs::exists(p)) continue;
    if (f == "vyrgpu.dll" || imports_vyrgpu(p)) any_ours = true;
    else foreign.push_back(f);
  }
  if (!foreign.empty()) {
    std::string s = "conflict: ";
    for (size_t i = 0; i < foreign.size(); ++i) s += (i ? ", " : "") + foreign[i];
    return s + " not from VyrGPU";
  }
  return any_ours ? "on (manual copy)" : "off";
}

// Case-insensitive search for an ASCII string in a file, read in chunks.
bool file_contains(const fs::path& p, const std::string& needle) {
  std::ifstream f(p, std::ios::binary);
  if (!f || needle.empty()) return false;
  const std::string n = lower(needle);
  std::string carry;
  std::vector<char> buf(1 << 20);
  while (f) {
    f.read(buf.data(), std::streamsize(buf.size()));
    std::string chunk = carry + lower(std::string(buf.data(), size_t(f.gcount())));
    if (chunk.find(n) != std::string::npos) return true;
    carry = chunk.size() >= n.size() ? chunk.substr(chunk.size() - (n.size() - 1)) : chunk;
  }
  return false;
}

void analyse(App& a) {
  if (a.exe.empty()) a.exe = choose_exe(a.dir);
  a.anticheat = find_anticheat(a.dir);
  if (a.exe.empty()) { a.state = "no executable found"; return; }
  fs::path ed = a.exe.parent_path();
  auto pe = inspect_pe(a.exe);
  a.x64 = pe.x64;
  add_apis_from(pe.dlls, a.apis);
  // Vulkan applications usually load the loader at run time (no import entry).
  if (file_contains(a.exe, "vulkan-1.dll")) a.apis.insert("Vulkan");
  std::error_code ec;
  int scanned = 0;
  for (auto& e : fs::directory_iterator(ed, ec)) {  // engines load the API from their own DLLs
    std::string n = lower_name(e.path());
    if (n.size() < 5 || n.substr(n.size() - 4) != ".dll" || ++scanned > 80) continue;
    bool ours = false;
    for (auto& f : all_layer_names()) ours |= n == f;
    if (!ours) add_apis_from(inspect_pe(e.path()).dlls, a.apis);
  }
  if (fs::exists(ed / "D3D12" / "D3D12Core.dll")) a.apis.insert("D3D12");
  std::string en = lower_name(a.exe);
  if (en.find("-shipping.exe") != std::string::npos || fs::exists(a.dir / "Engine" / "Binaries")) {
    a.engine = "Unreal";
    if (fs::exists(ed / "D3D12")) a.apis.insert("D3D12");  // Agility SDK folder: the D3D12 RHI is packaged
  } else if (fs::exists(ed / "UnityPlayer.dll")) {
    a.engine = "Unity";
  }
  a.state = layer_state(ed);
}

// ---------------------------------------------------------------------------
std::optional<std::wstring> reg_string(HKEY root, const wchar_t* key, const wchar_t* value) {
  wchar_t buf[1024];
  DWORD size = sizeof(buf);
  if (RegGetValueW(root, key, value, RRF_RT_REG_SZ, nullptr, buf, &size) != ERROR_SUCCESS) return std::nullopt;
  return std::wstring(buf);
}

std::string unescape(std::string s) {
  std::string o;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size()) { o += s[++i]; continue; }
    o += s[i];
  }
  return o;
}

fs::path from_u8(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

void scan_steam(std::vector<App>& out) {
  auto sp = reg_string(HKEY_CURRENT_USER, L"Software\\Valve\\Steam", L"SteamPath");
  if (!sp) return;
  fs::path steam(*sp);
  std::string vdf = read_text(steam / "steamapps" / "libraryfolders.vdf");
  std::vector<fs::path> libs;
  std::set<std::string> lib_keys;
  auto add_lib = [&](fs::path p) {  // SteamPath uses '/', the .vdf uses '\\': normalise before deduplicating
    std::error_code ec;
    p = fs::weakly_canonical(p.make_preferred(), ec);
    if (lib_keys.insert(lower(u8(p))).second) libs.push_back(p);
  };
  add_lib(steam);
  std::regex path_re("\"path\"\\s+\"([^\"]*)\"");
  for (std::sregex_iterator it(vdf.begin(), vdf.end(), path_re), end; it != end; ++it) add_lib(from_u8(unescape((*it)[1])));
  std::set<std::string> seen;
  std::regex name_re("\"name\"\\s+\"([^\"]*)\""), dir_re("\"installdir\"\\s+\"([^\"]*)\""), id_re("\"appid\"\\s+\"(\\d+)\"");
  for (auto& lib : libs) {
    std::error_code ec;
    for (auto& e : fs::directory_iterator(lib / "steamapps", ec)) {
      std::string n = lower_name(e.path());
      if (n.rfind("appmanifest_", 0) != 0) continue;
      std::string acf = read_text(e.path());
      std::smatch nm, dm, im;
      if (!std::regex_search(acf, nm, name_re) || !std::regex_search(acf, dm, dir_re)) continue;
      std::regex_search(acf, im, id_re);
      std::string name = unescape(nm[1]);
      if (im.size() > 1 && im[1] == "228980") continue;  // Steamworks Common Redistributables
      std::string ln = lower(name);
      if (ln.find("redistributable") != std::string::npos || ln.find("proton") != std::string::npos ||
          ln.find("steam linux runtime") != std::string::npos)
        continue;
      fs::path dir = lib / "steamapps" / "common" / from_u8(unescape(dm[1]));
      if (!fs::is_directory(dir) || !seen.insert(lower(u8(dir))).second) continue;
      out.push_back({name, "Steam", dir});
    }
  }
}

void scan_epic(std::vector<App>& out) {
  wchar_t pd[MAX_PATH];
  if (!GetEnvironmentVariableW(L"ProgramData", pd, MAX_PATH)) return;
  fs::path dir = fs::path(pd) / "Epic" / "EpicGamesLauncher" / "Data" / "Manifests";
  std::regex name_re("\"DisplayName\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\""),
      loc_re("\"InstallLocation\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"");
  std::error_code ec;
  for (auto& e : fs::directory_iterator(dir, ec)) {
    if (lower(u8(e.path().extension())) != ".item") continue;
    std::string j = read_text(e.path());
    std::smatch nm, lm;
    if (!std::regex_search(j, nm, name_re) || !std::regex_search(j, lm, loc_re)) continue;
    fs::path loc = from_u8(unescape(lm[1]));
    if (fs::is_directory(loc)) out.push_back({unescape(nm[1]), "Epic", loc});
  }
}

std::vector<App> scan_all() {
  std::vector<App> apps;
  scan_steam(apps);
  scan_epic(apps);
  for (auto& a : apps) analyse(a);
  std::sort(apps.begin(), apps.end(), [](const App& x, const App& y) { return lower(x.name) < lower(y.name); });
  return apps;
}

std::string join(const std::set<std::string>& s) {
  std::string o;
  for (auto& x : s) o += (o.empty() ? "" : ",") + x;
  return o.empty() ? "-" : o;
}

// What VyrGPU can do for this application today.
std::string verdict(const App& a) {
  if (!a.anticheat.empty()) return "blocked: anti-cheat";
  if (!a.x64) return "unsupported: 32-bit";
  if (a.apis.count("D3D12"))
    return a.engine == "Unity"    ? "D3D12 (Unity: launch with -force-d3d12)"
           : a.engine == "Unreal" ? "D3D12 (Unreal: launch with -dx12)"
                                  : "D3D12";
  if (a.apis.count("D3D11")) return "D3D11 only: runs on GPU0, no gain yet";
  if (a.apis.count("Vulkan")) return "Vulkan: shown as the virtual GPU, work still runs on GPU0 (stage 1)";
  return "no D3D12 found";
}

// ---------------------------------------------------------------------------
fs::path self_dir() {
  wchar_t p[MAX_PATH];
  GetModuleFileNameW(nullptr, p, MAX_PATH);
  return fs::path(p).parent_path();
}

fs::path layer_dir() {
  for (fs::path c : {self_dir() / "layer", self_dir().parent_path() / "layer_bin", self_dir()}) {
    bool all = true;
    for (auto* f : kLayerFiles) all &= fs::exists(c / f) && (std::string(f) == "vyrgpu.dll" || imports_vyrgpu(c / f));
    if (all) return c;
  }
  return {};
}

std::optional<App> resolve(const std::string& arg) {
  fs::path p = from_u8(arg);
  std::error_code ec;
  if (fs::exists(p, ec)) {
    App a;
    p = fs::absolute(p);
    if (fs::is_directory(p)) a.dir = p;
    else a.dir = p.parent_path(), a.exe = p;
    a.name = u8(a.exe.empty() ? a.dir.filename() : a.exe.stem());
    a.store = "path";
    analyse(a);
    return a;
  }
  auto apps = scan_all();
  std::vector<App> hits;
  for (auto& a : apps)
    if (lower(a.name) == lower(arg)) return a;
  for (auto& a : apps)
    if (lower(a.name).find(lower(arg)) != std::string::npos) hits.push_back(a);
  if (hits.size() == 1) return hits[0];
  if (hits.empty()) fprintf(stderr, "No installed application matches \"%s\". Pass the path to its .exe instead.\n", arg.c_str());
  else {
    fprintf(stderr, "\"%s\" matches several applications:\n", arg.c_str());
    for (auto& h : hits) fprintf(stderr, "  %s\n", h.name.c_str());
  }
  return std::nullopt;
}

void print_app(const App& a, int idx) {
  printf("%3d  %-34.34s %-6s %-8s %-22s %s\n", idx, a.name.c_str(), a.store.c_str(), a.engine.c_str(), join(a.apis).c_str(),
         a.state.c_str());
  printf("     %s\n", verdict(a).c_str());
  if (!a.anticheat.empty()) {
    std::string s;
    for (auto& x : a.anticheat) s += (s.empty() ? "" : ", ") + x;
    printf("     anti-cheat: %s\n", s.c_str());
  }
  if (!a.exe.empty()) printf("     %s\n", u8(a.exe).c_str());
}

// ---------------------------------------------------------------------------
int cmd_gpus() {
  ComPtr<IDXGIFactory6> f;
  if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)))) { fprintf(stderr, "CreateDXGIFactory2 failed\n"); return 1; }
  unsigned long long total = 0;
  int n = 0;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter4> a;
    if (f->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC3 d{};
    a->GetDesc3(&d);
    if (d.Flags & DXGI_ADAPTER_FLAG3_SOFTWARE) continue;
    ComPtr<ID3D12Device> dev;
    bool d3d12 = SUCCEEDED(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
    if (d3d12) dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch));
    ComPtr<IDXGIOutput> o;
    bool display = SUCCEEDED(a->EnumOutputs(0, &o));
    bool used = d3d12 && !arch.UMA;
    printf("GPU %u: %s, %llu MiB dedicated%s%s%s\n", i, u8(std::wstring(d.Description)).c_str(),
           (unsigned long long)(d.DedicatedVideoMemory >> 20), display ? ", drives a display" : "",
           !d3d12 ? ", no D3D12" : arch.UMA ? ", integrated (not used)" : "", used ? "" : "");
    if (used) total += d.DedicatedVideoMemory >> 20, ++n;
  }
  if (n >= 2) printf("\nVyrGPU Virtual Graphics Adapter: %d GPUs, %llu MiB reported to applications.\n", n, total);
  else printf("\nVyrGPU needs at least two discrete D3D12 GPUs; found %d.\n", n);
  return 0;
}

int cmd_scan(const char* json_out, bool only_on) {
  auto apps = scan_all();
  int idx = 0;
  printf("  #  %-34s %-6s %-8s %-22s %s\n", "application", "store", "engine", "APIs", "VyrGPU");
  for (auto& a : apps) {
    if (only_on && a.state.rfind("on", 0) != 0) continue;
    print_app(a, ++idx);
  }
  if (!idx) printf("  (none)\n");
  if (json_out) {
    FILE* f = _wfopen(from_u8(json_out).c_str(), L"w");
    if (!f) { fprintf(stderr, "cannot write %s\n", json_out); return 1; }
    fprintf(f, "[\n");
    for (size_t i = 0; i < apps.size(); ++i) {
      auto& a = apps[i];
      std::string ac;
      for (auto& x : a.anticheat) ac += (ac.empty() ? "\"" : ", \"") + x + "\"";
      fprintf(f,
              "  {\"name\": \"%s\", \"store\": \"%s\", \"engine\": \"%s\", \"apis\": \"%s\", \"x64\": %s, "
              "\"anticheat\": [%s], \"vyrgpu\": \"%s\", \"verdict\": \"%s\", \"exe\": \"%s\"}%s\n",
              json_escape(a.name).c_str(), a.store.c_str(), a.engine.c_str(), join(a.apis).c_str(),
              a.x64 ? "true" : "false", ac.c_str(), json_escape(a.state).c_str(), json_escape(verdict(a)).c_str(),
              json_escape(u8(a.exe)).c_str(), i + 1 < apps.size() ? "," : "");
    }
    fprintf(f, "]\n");
    fclose(f);
  }
  return 0;
}

int cmd_enable(const std::string& target, const std::string& mode, const std::string& afr, bool force) {
  auto app = resolve(target);
  if (!app) return 1;
  App& a = *app;
  print_app(a, 1);
  if (!a.anticheat.empty()) {
    fprintf(stderr, "\nRefused: this application ships an anti-cheat system. VyrGPU is never used with it.\n");
    return 2;
  }
  if (a.exe.empty() || !a.x64) { fprintf(stderr, "\nRefused: no 64-bit executable found.\n"); return 2; }
  if (!a.apis.count("D3D12") && !force) {
    fprintf(stderr, "\nNot enabled: VyrGPU virtualizes Direct3D 12 and this application does not use it (%s).\n"
                    "The game would run on GPU0 only. Pass --force to install anyway.\n", join(a.apis).c_str());
    return 3;
  }
  if (a.state.rfind("conflict", 0) == 0) {
    fprintf(stderr, "\nNot enabled: %s. Those files belong to another tool (ReShade, DXVK, the game itself) and are "
                    "left untouched.\n", a.state.c_str());
    return 4;
  }
  fs::path src = layer_dir();
  if (src.empty()) { fprintf(stderr, "\nLayer DLLs not found next to vyr_manager (layer\\ or ..\\layer_bin\\).\n"); return 5; }
  fs::path dst = a.exe.parent_path();
  auto old = read_manifest(dst);
  // A file VyrGPU wrote earlier may only be replaced if it is still unchanged.
  for (auto& [f, h] : old)
    if (fs::exists(dst / f) && file_hash(dst / f) != h) {
      fprintf(stderr, "\nNot enabled: %s was changed after VyrGPU installed it; left untouched.\n", f.c_str());
      return 4;
    }
  std::map<std::string, uint64_t> man;
  std::error_code ec;
  std::vector<std::string> files(std::begin(kLayerFiles), std::end(kLayerFiles));
  for (auto* f : kOptionalFiles)
    if (fs::exists(src / f)) files.push_back(f);
  for (auto& f : files) {
    if (!fs::copy_file(src / f, dst / f, fs::copy_options::overwrite_existing, ec)) {
      fprintf(stderr, "\ncopy %s failed: %s\n", f.c_str(), ec.message().c_str());
      return 6;
    }
    man[f] = file_hash(dst / f);
  }
  {
    std::ofstream ini(dst / "vyrgpu.ini", std::ios::trunc);
    ini << "; Written by vyr_manager. Undo with: vyr_manager disable \"" << a.name << "\"\n";
    ini << "[vyrgpu]\nVYR_MODE=" << mode << "\nVYR_AFR=" << afr << "\n";
  }
  man["vyrgpu.ini"] = file_hash(dst / "vyrgpu.ini");
  {
    std::ofstream m(dst / kManifest, std::ios::trunc);
    m << "# Files written by vyr_manager (name, FNV-1a 64 hash). 'vyr_manager disable' deletes exactly these.\n";
    for (auto& [f, h] : man) {
      char hex[24];
      snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
      m << f << "\t" << hex << "\n";
    }
  }
  printf("\nVyrGPU enabled for %s (mode %s, AFR %s).\n  %s\n", a.name.c_str(), mode.c_str(), afr.c_str(),
         u8(dst).c_str());
  if (a.engine == "Unity") printf("  Unity games often start in D3D11: add -force-d3d12 to the game's launch options.\n");
  if (a.engine == "Unreal") printf("  Unreal games often start in D3D11: add -dx12 to the game's launch options.\n");
  return 0;
}

int cmd_disable(const std::string& target) {
  auto app = resolve(target);
  if (!app) return 1;
  App& a = *app;
  if (a.exe.empty()) { fprintf(stderr, "No executable found.\n"); return 1; }
  fs::path dst = a.exe.parent_path();
  auto man = read_manifest(dst);
  std::error_code ec;
  int removed = 0, kept = 0;
  if (man.empty()) {
    // Manual copy (no manifest): only files that are recognisably VyrGPU's.
    for (auto& f : all_layer_names()) {
      fs::path p = dst / f;
      if (!fs::exists(p)) continue;
      if (f == "vyrgpu.dll" || imports_vyrgpu(p)) removed += fs::remove(p, ec);
      else ++kept, printf("  kept %s (not from VyrGPU)\n", f.c_str());
    }
  } else {
    for (auto& [f, h] : man) {
      fs::path p = dst / f;
      if (!fs::exists(p)) continue;
      if (file_hash(p) == h) removed += fs::remove(p, ec);
      else ++kept, printf("  kept %s (changed since VyrGPU wrote it)\n", f.c_str());
    }
    fs::remove(dst / kManifest, ec);
  }
  for (auto* f : kLayerOutputs) removed += fs::remove(dst / f, ec);
  printf("VyrGPU disabled for %s: %d file(s) removed, %d kept.\n  %s\n", a.name.c_str(), removed, kept, u8(dst).c_str());
  return kept ? 7 : 0;
}

int usage() {
  printf("usage:\n"
         "  vyr_manager gpus\n"
         "  vyr_manager scan [--json FILE]\n"
         "  vyr_manager status\n"
         "  vyr_manager enable  <name | path> [--mode afr|primary|broadcast] [--afr auto|PATTERN] [--force]\n"
         "  vyr_manager disable <name | path>\n");
  return 1;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  SetConsoleOutputCP(CP_UTF8);
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) args.push_back(u8(std::wstring(argv[i])));
  if (args.empty()) return usage();
  const std::string& cmd = args[0];
  auto opt = [&](const char* k, const char* def) {
    for (size_t i = 1; i + 1 < args.size(); ++i)
      if (args[i] == k) return args[i + 1];
    return std::string(def);
  };
  auto flag = [&](const char* k) { return std::find(args.begin(), args.end(), k) != args.end(); };
  if (cmd == "gpus") return cmd_gpus();
  if (cmd == "scan") {
    std::string j = opt("--json", "");
    return cmd_scan(j.empty() ? nullptr : j.c_str(), false);
  }
  if (cmd == "status") return cmd_scan(nullptr, true);
  if ((cmd == "enable" || cmd == "disable") && args.size() >= 2) {
    if (cmd == "disable") return cmd_disable(args[1]);
    std::string mode = opt("--mode", "afr");
    if (mode != "afr" && mode != "primary" && mode != "broadcast") return usage();
    return cmd_enable(args[1], mode, opt("--afr", "auto"), flag("--force"));
  }
  return usage();
}
