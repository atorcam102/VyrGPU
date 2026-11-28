@echo off
rem Configure and build VyrGPU with MSVC + Ninja (Release).
rem Usage: build.cmd [--fresh] [extra cmake --build arguments]
setlocal
rem Force English compiler messages: Ninja tracks header dependencies by
rem parsing "Note: including file:" lines, which localized MSVC builds
rem translate; without this, headers changes did not trigger rebuilds.
set VSLANG=1033

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
if exist "%VSWHERE%" (
  for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
)
if not defined VSDIR set "VSDIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

cd /d "%~dp0"
if /i "%~1"=="--fresh" (
  shift
  if exist build\CMakeCache.txt cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release --fresh || exit /b 1
)
if not exist build\build.ninja (
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
)
cmake --build build %1 %2 %3 %4 || exit /b 1
