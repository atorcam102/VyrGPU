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
