<#
.SYNOPSIS
  syandaV8 离线构建 / 导出 / 导入脚本

.DESCRIPTION
  构建机（联网）：  .\offline_build.ps1
      docker build -> docker save -> gzip -> sha256 清单
  目标机（离线）：  .\offline_build.ps1 -Mode Load -Archive .\dist\syandav8_d19_20261207.tar.gz
      docker load -> 校验 sha256 -> compose up

  加 -DryRun 只打印计划，不执行任何外部命令。

.PARAMETER Mode
  Build（默认）或 Load

.PARAMETER ImageTag
  镜像 tag，默认 syandav8:d20

.PARAMETER Base
  基础镜像，默认 python:3.12-slim

.PARAMETER Context
  构建上下文（含 Dockerfile 的目录），默认脚本所在目录的上一级

.PARAMETER OutDir
  离线包输出目录，默认 <Context>\dist

.PARAMETER Archive
  Load 模式下的 tar.gz 路径

.PARAMETER DryRun
  只打印计划
#>
[CmdletBinding()]
param(
    [ValidateSet('Build','Load')]
    [string]$Mode = 'Build',
    [string]$ImageTag = 'syandav8:d20',
    [string]$Base = 'python:3.12-slim',
    [string]$Context = '',
    [string]$OutDir = '',
    [string]$Archive = '',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

function Write-Step([string]$n, [string]$msg) {
    Write-Host ("[{0}] {1}" -f $n, $msg) -ForegroundColor Cyan
}

function Invoke-Plan([string]$desc, [scriptblock]$action) {
    if ($DryRun) {
        Write-Host ("      DRY-RUN: {0}" -f $desc) -ForegroundColor DarkGray
        return
    }
    Write-Host ("      RUN: {0}" -f $desc) -ForegroundColor DarkGray
    & $action
    if ($LASTEXITCODE -ne 0 -and $null -ne $LASTEXITCODE) {
        throw "命令失败（exit=$LASTEXITCODE）：$desc"
    }
}

if (-not $Context) { $Context = Split-Path -Parent $PSScriptRoot }
if (-not $OutDir)  { $OutDir  = Join-Path $Context 'dist' }

Write-Host '=== syandaV8 offline build ===' -ForegroundColor Green
Write-Host ("mode    : {0}" -f $Mode)
Write-Host ("image   : {0}" -f $ImageTag)
Write-Host ("base    : {0}" -f $Base)
Write-Host ("context : {0}" -f $Context)
Write-Host ("outdir  : {0}" -f $OutDir)
Write-Host ("dry-run : {0}" -f [bool]$DryRun)
Write-Host ''

Write-Step '0/5' '预检'
if (-not (Test-Path (Join-Path $Context 'Dockerfile'))) {
    throw "构建上下文里没有 Dockerfile：$Context"
}
$verFile = Join-Path $Context 'VERSION'
if (Test-Path $verFile) {
    Write-Host ("      VERSION = {0}" -f ((Get-Content $verFile -Raw).Trim()))
} else {
    Write-Host '      WARN: 没有 VERSION 文件，/health 的 version 会回退 D6' -ForegroundColor Yellow
}
# 1009 CLIP 视觉模型在仓库里拆成两段（单文件 175MB 超过 GitHub 100MB 限制）
$clip = Join-Path $Context 'cnn\rot1009_clip_visual_fp16.pt'
$clip0 = "$clip.part00"
$clip1 = "$clip.part01"
if (-not (Test-Path $clip) -and (Test-Path $clip0) -and (Test-Path $clip1)) {
    if ($DryRun) {
        Write-Host '      DRY-RUN: 合并 rot1009_clip_visual_fp16.pt.part00/01 -> .pt' -ForegroundColor DarkGray
    } else {
        Write-Host '      合并 1009 CLIP 视觉模型分段...' -ForegroundColor DarkGray
        $out = [System.IO.File]::Create($clip)
        try {
            foreach ($part in @($clip0, $clip1)) {
                $in = [System.IO.File]::OpenRead($part)
                try { $in.CopyTo($out) } finally { $in.Dispose() }
            }
        } finally { $out.Dispose() }
        Write-Host ("      -> {0:N1} MB" -f ((Get-Item $clip).Length / 1MB))
    }
}

if (-not $DryRun) {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw '本机没有 docker。离线包请在联网构建机上生成，或在目标机用 -Mode Load。'
    }
    Invoke-Plan 'docker version' { docker version --format '{{.Server.Version}}' }
}

if ($Mode -eq 'Load') {
    if (-not $Archive) {
        if ($DryRun) { $Archive = '<archive.tar.gz>' } else { throw 'Load 模式必须给 -Archive <tar.gz> 路径' }
    }
    if (-not $DryRun -and -not (Test-Path $Archive)) { throw "找不到离线包：$Archive" }

    Write-Step '1/3' '校验包完整性'
    $shaFile = "$Archive.sha256"
    if ($DryRun) {
        Write-Host '      DRY-RUN: 跳过 sha256 校验（包路径为占位）' -ForegroundColor DarkGray
    } elseif (Test-Path $shaFile) {
        $expect = (Get-Content $shaFile -Raw).Split()[0].Trim().ToLower()
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $Archive).Hash.ToLower()
        Write-Host ("      expect = {0}" -f $expect)
        Write-Host ("      actual = {0}" -f $actual)
        if ($expect -ne $actual) { throw 'sha256 不匹配，包可能在传输中损坏' }
        Write-Host '      sha256 OK' -ForegroundColor Green
    } else {
        Write-Host '      WARN: 没有 .sha256 旁文件，跳过校验' -ForegroundColor Yellow
    }

    Write-Step '2/3' '导入镜像'
    Invoke-Plan ("docker load -i {0}" -f $Archive) { docker load -i $Archive }

    Write-Step '3/3' '启动'
    $compose = Join-Path $Context 'docker-compose.yml'
    Invoke-Plan ("docker compose -f {0} up -d" -f $compose) { docker compose -f $compose up -d }

    Write-Host ''
    Write-Host '启动后验收：' -ForegroundColor Green
    Write-Host '  curl http://127.0.0.1:15666/health'
    Write-Host ("  powershell -File {0} -BaseUrl http://127.0.0.1:15666" -f (Join-Path $PSScriptRoot 'smoke_remote.ps1'))
    exit 0
}

Write-Step '1/5' '准备输出目录'
Invoke-Plan ("New-Item -ItemType Directory -Force {0}" -f $OutDir) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

Write-Step '2/5' '构建镜像'
Invoke-Plan ("docker build -t {0} --build-arg BASE={1} {2}" -f $ImageTag, $Base, $Context) {
    docker build -t $ImageTag --build-arg BASE=$Base $Context
}

Write-Step '3/5' '导出镜像'
$stamp = Get-Date -Format 'yyyyMMdd'
$tar = Join-Path $OutDir ("{0}_{1}.tar" -f ($ImageTag -replace '[:/]', '_'), $stamp)
$gz = "$tar.gz"
if (-not $DryRun) {
    Invoke-Plan ("docker save -o {0} {1}" -f $tar, $ImageTag) { docker save -o $tar $ImageTag }
    Write-Host '      压缩中（约 3.5-4.5 GB，耗时数分钟）...' -ForegroundColor DarkGray
    $in  = [System.IO.File]::OpenRead($tar)
    $out = [System.IO.File]::Create($gz)
    $gzs = New-Object System.IO.Compression.GZipStream($out, [System.IO.Compression.CompressionLevel]::Optimal)
    try { $in.CopyTo($gzs) } finally { $gzs.Dispose(); $out.Dispose(); $in.Dispose() }
    Write-Host ("      tar={0} MB  gz={1} MB" -f [math]::Round((Get-Item $tar).Length / 1MB, 1), [math]::Round((Get-Item $gz).Length / 1MB, 1))
    Remove-Item -LiteralPath $tar -Force
} else {
    Write-Host ("      DRY-RUN: docker save -o {0} {1}" -f $tar, $ImageTag) -ForegroundColor DarkGray
    Write-Host ("      DRY-RUN: gzip -> {0}" -f $gz) -ForegroundColor DarkGray
}

Write-Step '4/5' '生成 sha256 清单'
if (-not $DryRun) {
    $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $gz).Hash.ToLower()
    "$h  $(Split-Path -Leaf $gz)" | Set-Content -LiteralPath "$gz.sha256" -Encoding ASCII
    Write-Host ("      {0}  {1}" -f $h, (Split-Path -Leaf $gz))
    @(
        "image    : $ImageTag",
        "base     : $Base",
        "built_at : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')",
        "archive  : $(Split-Path -Leaf $gz)",
        "sha256   : $h",
        "usage    : .\offline_build.ps1 -Mode Load -Archive <包>"
    ) | Set-Content -LiteralPath (Join-Path $OutDir 'BUILD_INFO.txt') -Encoding UTF8
}

Write-Step '5/5' '完成'
if ($DryRun) {
    Write-Host '      DRY-RUN 结束，未执行任何 docker 命令。' -ForegroundColor Yellow
} else {
    Write-Host ("      离线包：{0}" -f $gz) -ForegroundColor Green
    Write-Host ("      校验值：{0}.sha256" -f $gz)
    Write-Host '      拷到目标机后执行：' -ForegroundColor Green
    Write-Host ("        .\offline_build.ps1 -Mode Load -Archive .\{0}" -f (Split-Path -Leaf $gz))
}
