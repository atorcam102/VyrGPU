// VyrGPU layer - D3D12GetInterface path: ID3D12SDKConfiguration1 and
// ID3D12DeviceFactory.
//
// Since the Agility SDK, an application can create its device without
// D3D12CreateDevice: D3D12GetInterface(CLSID_D3D12SDKConfiguration) ->
// ID3D12SDKConfiguration1::CreateDeviceFactory -> ID3D12DeviceFactory::
// CreateDevice (Unreal Engine 5 does this). Without these wrappers the
// runtime receives the virtual adapter, resolves it to GPU0 through the
// runtime-internal interfaces and silently returns a plain GPU0 device.
// Reference: https://learn.microsoft.com/windows/win32/api/d3d12/nn-d3d12-id3d12devicefactory
#include <intrin.h>

#include "vdevice.h"

namespace vyrl {

namespace {

// Values from d3d12.h (DEFINE_GUID); d3d12.lib does not export them.
constexpr GUID kClsidSdkConfiguration = {0x7cda6aca, 0xa03e, 0x49c8, {0x94, 0x58, 0x03, 0x34, 0xd2, 0x0e, 0x07, 0xce}};
constexpr GUID kClsidDeviceFactory = {0x114863bf, 0xc386, 0x4aee, {0xb3, 0x9d, 0x8f, 0x0b, 0xbb, 0x06, 0x29, 0x55}};

bool wants_virtual(IUnknown* adapter) {
  if (config().mode == Mode::Native) return false;
  return adapter ? is_vyr(adapter) : config().default_virtual;
}

template <class I>
class CBase : public I {
 public:
  virtual ~CBase() = default;
  ULONG STDMETHODCALLTYPE AddRef() override { return ++ref_; }
  ULONG STDMETHODCALLTYPE Release() override {
    ULONG r = --ref_;
    if (!r) delete this;
    return r;
  }

 protected:
  std::atomic<ULONG> ref_{1};
};

class VDeviceFactory : public CBase<ID3D12DeviceFactory> {
 public:
  explicit VDeviceFactory(ComPtr<ID3D12DeviceFactory> r) : r_(r) {}
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** pp) override {
    if (!pp) return E_POINTER;
    if (riid == __uuidof(IUnknown) || riid == __uuidof(ID3D12DeviceFactory)) {
      *pp = static_cast<ID3D12DeviceFactory*>(this);
      AddRef();
      return S_OK;
    }
    return r_->QueryInterface(riid, pp);
  }
  HRESULT STDMETHODCALLTYPE InitializeFromGlobalState() override { return r_->InitializeFromGlobalState(); }
  HRESULT STDMETHODCALLTYPE ApplyToGlobalState() override { return r_->ApplyToGlobalState(); }
  HRESULT STDMETHODCALLTYPE SetFlags(D3D12_DEVICE_FACTORY_FLAGS f) override { return r_->SetFlags(f); }
  D3D12_DEVICE_FACTORY_FLAGS STDMETHODCALLTYPE GetFlags() override { return r_->GetFlags(); }
  HRESULT STDMETHODCALLTYPE GetConfigurationInterface(REFCLSID c, REFIID i, void** pp) override {
    return r_->GetConfigurationInterface(c, i, pp);
  }
  HRESULT STDMETHODCALLTYPE EnableExperimentalFeatures(UINT n, const IID* ids, void* cfg, UINT* sizes) override {
    return r_->EnableExperimentalFeatures(n, ids, cfg, sizes);
  }
  HRESULT STDMETHODCALLTYPE CreateDevice(IUnknown* adapter, D3D_FEATURE_LEVEL fl, REFIID riid, void** pp) override {
    if (wants_virtual(adapter)) {
      VLOG("ID3D12DeviceFactory::CreateDevice on VyrGPU Virtual Graphics Adapter (%s)", pp ? "create" : "probe");
      // Physical devices come from the application's own factory, so they use
      // the D3D12 runtime (Agility SDK version and path) the application chose.
      return create_vdevice(adapter, fl, riid, pp, r_.Get());
    }
    return r_->CreateDevice(native_adapter_of(adapter), fl, riid, pp);
  }

 private:
  ComPtr<ID3D12DeviceFactory> r_;
};

class VSdkConfig : public CBase<ID3D12SDKConfiguration1> {
 public:
  explicit VSdkConfig(ComPtr<ID3D12SDKConfiguration1> r) : r_(r) {}
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** pp) override {
    if (!pp) return E_POINTER;
    if (riid == __uuidof(IUnknown) || riid == __uuidof(ID3D12SDKConfiguration) ||
        riid == __uuidof(ID3D12SDKConfiguration1)) {
      *pp = static_cast<ID3D12SDKConfiguration1*>(this);
      AddRef();
      return S_OK;
    }
    return r_->QueryInterface(riid, pp);
  }
  HRESULT STDMETHODCALLTYPE SetSDKVersion(UINT v, LPCSTR path) override { return r_->SetSDKVersion(v, path); }
  HRESULT STDMETHODCALLTYPE CreateDeviceFactory(UINT v, LPCSTR path, REFIID riid, void** pp) override {
    ComPtr<ID3D12DeviceFactory> f;
    HRESULT hr = r_->CreateDeviceFactory(v, path, IID_PPV_ARGS(&f));
    if (FAILED(hr)) return hr;
    VLOG("ID3D12SDKConfiguration1::CreateDeviceFactory (SDK %u, %s): factory wrapped", v, path ? path : "(null)");
    ComPtr<ID3D12DeviceFactory> w;
    w.Attach(new VDeviceFactory(f));
    return w->QueryInterface(riid, pp);
  }
  void STDMETHODCALLTYPE FreeUnusedSDKs() override { r_->FreeUnusedSDKs(); }

 private:
  ComPtr<ID3D12SDKConfiguration1> r_;
};

}  // namespace

HRESULT wrap_d3d12_interface(REFCLSID clsid, REFIID riid, void** pp) {
  if (!pp || !*pp) return S_OK;
  IUnknown* real = static_cast<IUnknown*>(*pp);
  ComPtr<IUnknown> w;
  if (clsid == kClsidSdkConfiguration) {
    ComPtr<ID3D12SDKConfiguration1> c;
    if (FAILED(real->QueryInterface(IID_PPV_ARGS(&c)))) return S_OK;  // pre-1.x runtime: nothing to virtualize
    w.Attach(static_cast<ID3D12SDKConfiguration1*>(new VSdkConfig(c)));
  } else if (clsid == kClsidDeviceFactory) {
    ComPtr<ID3D12DeviceFactory> f;
    if (FAILED(real->QueryInterface(IID_PPV_ARGS(&f)))) return S_OK;
    w.Attach(static_cast<ID3D12DeviceFactory*>(new VDeviceFactory(f)));
  } else {
    return S_OK;
  }
  void* out = nullptr;
  HRESULT hr = w->QueryInterface(riid, &out);
  if (FAILED(hr)) return S_OK;  // keep the real object rather than fail the call
  real->Release();
  *pp = out;
  return S_OK;
}

}  // namespace vyrl
