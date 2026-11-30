[CmdletBinding()]
# Jobs: the machine's hardware threads less two (it stays usable while building), 1 to 64.
param([ValidateRange(1, 64)][int]$Jobs = [Math]::Min(64, [Math]::Max(1, [Environment]::ProcessorCount - 2)))

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$target = Join-Path $project 'target'
$build = Join-Path $target 'kyty-build'
New-Item -ItemType Directory -Force -Path $target | Out-Null
Push-Location -LiteralPath $project
try {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Llvm.Clang -property installationPath
    if (!$vs) { throw 'Visual Studio C++ Build Tools with Clang are required.' }
    Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    $cmakeTools = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
    $env:PATH = "$vs\VC\Tools\Llvm\x64\bin;$cmakeTools\CMake\bin;$cmakeTools\Ninja;$env:VULKAN_SDK\Bin;$env:PATH"

    git -c 'url.https://git.disroot.org/.insteadOf=git@git.disroot.org:' submodule update --init --recursive --jobs 6
    if ($LASTEXITCODE) { throw 'Could not fetch the pinned emulator dependencies.' }
    cmake -S kyty -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl -DKYTY_BUILD_LAUNCHER=OFF -DBUILD_TESTING=OFF -DCMAKE_C_COMPILER_LAUNCHER= -DCMAKE_CXX_COMPILER_LAUNCHER=
    if ($LASTEXITCODE) { throw 'CMake configuration failed.' }
    cmake --build $build --target kyty_emulator kyty_shader_bundle --parallel $Jobs
    if ($LASTEXITCODE) { throw 'Emulator build failed.' }

    $env:CARGO_TARGET_DIR = $target
    $env:KYTY_SHADER_LIB_DIR = $build
    $env:KYTY_SHADER_INCLUDE_DIR = Join-Path $project 'kyty\src\graphics\shader_capi'
    cargo build --locked --release -p psvi-ffi --lib -j $Jobs
    if ($LASTEXITCODE) { throw 'PSVI build failed.' }
    Write-Host 'Build complete. Open Play GTA VI.cmd to start.'
} finally {
    Pop-Location
}
