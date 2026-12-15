@echo off
rem nvcc with the MSVC environment (Visual Studio Build Tools 2022) loaded. Usage: tools\nvcc.cmd <nvcc arguments>
rem Default install folders; change them here if Visual Studio or the CUDA Toolkit are installed elsewhere.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if defined CUDA_PATH ("%CUDA_PATH%\bin\nvcc.exe" %*) else ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" %*)
