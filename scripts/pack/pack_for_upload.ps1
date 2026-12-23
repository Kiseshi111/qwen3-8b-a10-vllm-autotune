# 本机打包实验包供魔搭 DSW 上传。在包根目录执行: .\scripts\pack\pack_for_upload.ps1
param(
    [string]$OutDir = "",
    [switch]$IncludeLogs
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $OutDir) {
    $OutDir = Join-Path $Root "dist"
}
$Name = "a10_cuda_autotune_upload"
$Stamp = Get-Date -Format "yyyyMMdd_HHmm"
$ZipPath = Join-Path $OutDir "${Name}_${Stamp}.zip"

$paths = @(
    "README.md", "configs", "prompts", "scripts", "docs",
    "results\tables", "results\env", "results\perf", "results\quality"
)
if ($IncludeLogs) {
    $paths += "results\logs"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }

$staging = Join-Path $env:TEMP "a10_cuda_pack_$Stamp"
$destRoot = Join-Path $staging "a10_cuda_autotune"
New-Item -ItemType Directory -Force -Path $destRoot | Out-Null

foreach ($rel in $paths) {
    $src = Join-Path $Root $rel
    if (-not (Test-Path $src)) { continue }
    $target = Join-Path $destRoot $rel
    Copy-Item -Recurse -Force $src $target
}

Compress-Archive -Path $destRoot -DestinationPath $ZipPath -CompressionLevel Optimal
Remove-Item -Recurse -Force $staging

Write-Host "OK: $ZipPath"
Write-Host "IncludeLogs: 带上完整 results/logs"