# Runs cargo for this workspace on Windows with the same toolchain and paths as build-windows.ps1.
# Usage: pwsh -NoProfile -File scripts\cargo-windows.ps1 build --release -p psvi-replayd
#        pwsh -NoProfile -File scripts\cargo-windows.ps1 test --release -p psvi-pipeline --lib
# The emulator's shader bundle must exist (scripts\build-windows.ps1 builds it once).
$CargoArgs = $args
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$target = Join-Path $project 'target'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Llvm.Clang -property installationPath
if (!$vs) { throw 'Visual Studio C++ Build Tools with Clang are required.' }
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
$cmakeTools = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$env:PATH = "$vs\VC\Tools\Llvm\x64\bin;$cmakeTools\CMake\bin;$cmakeTools\Ninja;$env:VULKAN_SDK\Bin;$env:PATH"
$env:CARGO_TARGET_DIR = $target
$env:KYTY_SHADER_LIB_DIR = Join-Path $target 'kyty-build'
$env:KYTY_SHADER_INCLUDE_DIR = Join-Path $project 'kyty\src\graphics\shader_capi'
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $project
& cargo @CargoArgs
exit $LASTEXITCODE
