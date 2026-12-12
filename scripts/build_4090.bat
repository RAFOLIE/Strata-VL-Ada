@echo off
setlocal enabledelayedexpansion

set "REPO_ROOT=%~dp0.."
for %%I in ("%REPO_ROOT%") do set "REPO_ROOT=%%~fI"
set "BUILD_DIR=%REPO_ROOT%\build-4090"

rem Auto-detect Visual Studio 2022 vcvars64.bat
set "VCVARS="
for %%P in (
  "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
) do (
  if not defined VCVARS if exist %%~P set "VCVARS=%%~P"
)
if not defined VCVARS (
  echo [ERROR] Could not find Visual Studio 2022 vcvars64.bat
  exit /b 1
)
call "%VCVARS%" >nul

rem Auto-detect CUDA Toolkit (prefer CUDA_PATH, else latest v13.x / v12.x)
if not defined CUDA_PATH (
  for /d %%D in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.*" "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*") do (
    if exist "%%D\bin\nvcc.exe" set "CUDA_PATH=%%D"
  )
)
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo [ERROR] Could not find nvcc.exe under CUDA_PATH=%CUDA_PATH%
  exit /b 1
)
set "CUDA_CMAKE=%CUDA_PATH:\=/%"
set "PATH=%CUDA_PATH%\bin;%PATH%"

echo [strata-ada-vl] Repo: %REPO_ROOT%
echo [strata-ada-vl] CUDA: %CUDA_PATH%

if /i "%1"=="configure" goto :do_conf
if /i "%1"=="build" goto :do_build

:do_conf
cmake -G Ninja -S "%REPO_ROOT%\engine" -B "%BUILD_DIR%" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_GEOMETRY=q4_lite ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_PORTABLE=OFF ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_BUILD_HY4_FLASH=OFF ^
  -DSTRATA_KEEP_SYMBOLS=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=89-real ^
  -DCMAKE_CUDA_COMPILER="%CUDA_CMAKE%/bin/nvcc.exe" ^
  -DCUDAToolkit_ROOT="%CUDA_CMAKE%"
if errorlevel 1 exit /b 1
if /i "%1"=="configure" exit /b 0

:do_build
cmake --build "%BUILD_DIR%" --target strata
if errorlevel 1 exit /b 1

if exist "%REPO_ROOT%\data\draft_vocab.bin" copy /y "%REPO_ROOT%\data\draft_vocab.bin" "%BUILD_DIR%\" >nul
for %%D in (cublas64_13.dll cublasLt64_13.dll cudart64_13.dll) do (
  if exist "%CUDA_PATH%\bin\x64\%%D" copy /y "%CUDA_PATH%\bin\x64\%%D" "%BUILD_DIR%\" >nul
  if exist "%CUDA_PATH%\bin\%%D" copy /y "%CUDA_PATH%\bin\%%D" "%BUILD_DIR%\" >nul
)
echo [strata-ada-vl] Built: %BUILD_DIR%\strata.exe
"%BUILD_DIR%\strata.exe" --geometry
