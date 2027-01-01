cmake_minimum_required(VERSION 3.24)
project(VyrGPU LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE)
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/W3;/EHsc;/permissive-;/utf-8>")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ---------------------------------------------------------------------------
# vyr_core: physical GPU discovery, PCIe/topology probing, transfer engine,
# logical resource space, cost model and scheduler.
# ---------------------------------------------------------------------------
add_library(vyr_core STATIC
  src/core/common.cpp
  src/core/gpu.cpp
  src/core/pci.cpp
  src/core/compute.cpp
  src/core/topology.cpp
  src/core/logical_space.cpp
  src/core/json.cpp
  src/core/host_memory.cpp
  src/core/scheduler.cpp
)
target_include_directories(vyr_core PUBLIC src)
target_link_libraries(vyr_core PUBLIC d3d12 dxgi d3dcompiler setupapi cfgmgr32 gdi32 psapi)

add_executable(logical_space_checks tests/logical_space_checks.cpp)
target_link_libraries(logical_space_checks PRIVATE vyr_core)

add_executable(vram_capacity_checks tests/vram_capacity_checks.cpp)
target_include_directories(vram_capacity_checks PRIVATE tools)
target_link_libraries(vram_capacity_checks PRIVATE vyr_core)

foreach(tool vyr_probe vyr_vram vyr_compute vyr_model vyr_diag)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE vyr_core)
endforeach()

# Per-application installer for the layer: GPU detection, store library scan,
# enable/disable with a file manifest.
add_executable(vyr_manager tools/vyr_manager.cpp)
target_link_libraries(vyr_manager PRIVATE d3d12 dxgi advapi32)
target_compile_definitions(vyr_manager PRIVATE _CRT_SECURE_NO_WARNINGS)

# ---------------------------------------------------------------------------
# Transparent virtual adapter layer (user-mode proxy for dxgi.dll / d3d12.dll)
# ---------------------------------------------------------------------------
add_subdirectory(layer)

# ---------------------------------------------------------------------------
# Development conformance app (plain D3D12; knows nothing about VyrGPU)
# ---------------------------------------------------------------------------
add_executable(dx12_spin tests/dx12_spin.cpp)
target_link_libraries(dx12_spin PRIVATE d3d12 dxgi d3dcompiler)
target_compile_definitions(dx12_spin PRIVATE _CRT_SECURE_NO_WARNINGS)

# Vulkan conformance app (plain Vulkan, loads vulkan-1.dll at run time; needs only the headers)
find_package(Vulkan QUIET)
if(Vulkan_FOUND)
  add_executable(vk_spin tests/vk_spin/vk_spin.cpp)
  target_link_libraries(vk_spin PRIVATE Vulkan::Headers)
  target_compile_definitions(vk_spin PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
