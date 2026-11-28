# VyrGPU transparent virtual adapter layer.
#
#  vyrgpu.dll : the virtualisation layer (all logic)
#  dxgi.dll   : app-local forwarder -> vyrgpu.dll (same exports as the system DLL)
#  d3d12.dll  : app-local forwarder -> vyrgpu.dll
#
# Deployment: copy the three DLLs next to an unmodified application's .exe.
# Windows' standard DLL search order loads them instead of System32's copies
# for that application only; vyrgpu.dll then loads the real system DLLs by
# full path. Nothing in the system is modified and no driver is installed.
enable_language(ASM_MASM)

add_library(vyrgpu SHARED
  layer_main.cpp
  vdevice.cpp
  vdevice_ext.cpp
  vlist.cpp
  vlist_ext.cpp
  vdxgi.cpp
  vd3d12config.cpp
  trampolines.asm
  vyrgpu.def
)
target_link_libraries(vyrgpu PRIVATE d3d12 dxgi)
target_compile_definitions(vyrgpu PRIVATE _CRT_SECURE_NO_WARNINGS)
# Map file: resolves VYR_CRASHLOG module+RVA addresses to functions.
target_link_options(vyrgpu PRIVATE /MAP)
set_target_properties(vyrgpu PROPERTIES OUTPUT_NAME vyrgpu)

foreach(fwd dxgi d3d12 d3d11)
  add_library(fwd_${fwd} SHARED fwd_${fwd}.cpp)
  set_target_properties(fwd_${fwd} PROPERTIES OUTPUT_NAME ${fwd}
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/layer_bin
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/layer_bin
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/layer_lib)
  add_dependencies(fwd_${fwd} vyrgpu)
endforeach()
set_target_properties(vyrgpu PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/layer_bin
  ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/layer_lib)

# ---------------------------------------------------------------------------
# Vulkan: app-local vulkan-1.dll shim in front of System32's Vulkan loader.
# Optional: needs only the Vulkan headers (Vulkan SDK). Regenerate the export
# plumbing with: python layer/vk/gen_vk_exports.py
find_package(Vulkan QUIET)
if(Vulkan_FOUND)
  add_library(vyr_vulkan SHARED vk/vyr_vk.cpp vk/vk_mirror.cpp vk/vk_trampolines.asm vk/vulkan-1.def)
  target_compile_options(vyr_vulkan PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/bigobj>")
  target_include_directories(vyr_vulkan PRIVATE vk)
  target_link_libraries(vyr_vulkan PRIVATE Vulkan::Headers)
  target_compile_definitions(vyr_vulkan PRIVATE _CRT_SECURE_NO_WARNINGS)
  set_target_properties(vyr_vulkan PROPERTIES OUTPUT_NAME vulkan-1
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/layer_bin
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/layer_lib)
else()
  message(STATUS "Vulkan SDK not found: the Vulkan shim (vulkan-1.dll) is not built")
endif()
