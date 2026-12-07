<#
.SYNOPSIS
  syandaV8 部署后验收：健康检查 + 类型清单 + 可选逐型最小请求。

.DESCRIPTION
  默认只做只读探测（/health、/ready、/types、/metrics），不触发推理。
  加 -WithInfer 才对 26 型逐个发最小 /solve 请求（真实推理，慢；部分类型缺
  words/icons 会返回参数错误，按 WARN 记，不算部署失败）。

  判定口径：
    PASS = HTTP 通 + code=0 + types=26
    WARN = 服务正常但该型缺参数/超时
    FAIL = 连接失败 / HTTP 非 200 / JSON 解析失败 / types 数量不对

.PARAMETER BaseUrl
  服务地址，默认 http://127.0.0.1:15666

.PARAMETER SkipInfer
  跳过推理阶段（默认行为，显式写给 CI 用）

.PARAMETER WithInfer
  对 26 型逐个发最小请求

.PARAMETER Strict
  -WithInfer 时任何非 code=0 都记 FAIL（发布门禁用）

.PARAMETER TimeoutSec
  只读探测超时，默认 30
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = 'http://127.0.0.1:15666',
    [switch]$SkipInfer,
    [switch]$WithInfer,
    [switch]$Strict,
    [int]$TimeoutSec = 30
)

$ErrorActionPreference = 'Stop'
$BaseUrl = $BaseUrl.TrimEnd('/')

$script:pass = 0
$script:warn = 0
$script:fail = 0
$script:fails = New-Object System.Collections.ArrayList
$script:warns = New-Object System.Collections.ArrayList

function Add-Pass([string]$m) { $script:pass++; Write-Host ("  PASS  {0}" -f $m) -ForegroundColor Green }
function Add-Warn([string]$m) { $script:warn++; [void]$script:warns.Add($m); Write-Host ("  WARN  {0}" -f $m) -ForegroundColor Yellow }
function Add-Fail([string]$m) { $script:fail++; [void]$script:fails.Add($m); Write-Host ("  FAIL  {0}" -f $m) -ForegroundColor Red }

function Invoke-Api {
    param([string]$Method, [string]$Path, $Body, [int]$Timeout = $TimeoutSec)
    $uri = "$BaseUrl$Path"
    $p = @{
        Uri             = $uri
        Method          = $Method
        TimeoutSec      = $Timeout
        UseBasicParsing = $true
        ErrorAction     = 'Stop'
    }
    if ($null -ne $Body) {
        $json = $Body | ConvertTo-Json -Depth 8 -Compress
        $p['Body']        = [System.Text.Encoding]::UTF8.GetBytes($json)
        $p['ContentType'] = 'application/json; charset=utf-8'
    }
    $resp = Invoke-WebRequest @p
    $bytes = $resp.RawContentStream.ToArray()
    $text = [System.Text.Encoding]::UTF8.GetString($bytes)
    return [pscustomobject]@{
        Status = [int]$resp.StatusCode
        Text   = $text
        Json   = ($text | ConvertFrom-Json)
    }
}

$tinyPng = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='

Write-Host "=== syandaV8 acceptance: $BaseUrl ===" -ForegroundColor Cyan
Write-Host ''

Write-Host '[1/4] /health'
try {
    $r = Invoke-Api -Method GET -Path '/health'
    if ($r.Status -ne 200) { Add-Fail "/health HTTP $($r.Status)" }
    elseif ($r.Json.code -ne 0) { Add-Fail "/health code=$($r.Json.code) message=$($r.Json.message)" }
    else {
        $d = $r.Json.data
        Write-Host ("      service={0} version={1} types={2} status={3}" -f $d.service, $d.version, $d.types, $d.status)
        Add-Pass '/health code=0'
        if ($d.service -match '^syand[am]V8$') {
            if ($d.service -eq 'syandmV8') { Add-Warn 'service 字段是历史拼写 syandmV8（应为 syandaV8）' }
            else { Add-Pass "service=$($d.service)" }
        } else { Add-Fail "service 字段异常：$($d.service)" }
        if ($d.types -eq 26) { Add-Pass 'types=26' } else { Add-Fail "types=$($d.types)，期望 26" }
        if ($d.version) {
            Add-Pass "version=$($d.version)"
            $localVer = Join-Path (Split-Path -Parent $PSScriptRoot) 'VERSION'
            if (Test-Path $localVer) {
                $v = (Get-Content $localVer -Raw).Trim()
                if ($v -and $v -ne $d.version) { Add-Warn "服务 version=$($d.version) 与本机 VERSION=$v 不一致" }
            }
        } else { Add-Fail 'version 为空' }
    }
} catch {
    Add-Fail "/health 请求失败：$($_.Exception.Message)"
}

Write-Host '[2/4] /ready'
try {
    $r = Invoke-Api -Method GET -Path '/ready'
    if ($r.Status -eq 200 -and $r.Json.ready -eq $true) {
        Add-Pass "/ready ok (version=$($r.Json.version))"
    } elseif ($r.Status -eq 503) {
        Add-Fail "/ready 503 模型缺失：$($r.Json.problems -join '; ')"
    } else {
        Add-Fail "/ready 异常 HTTP $($r.Status)"
    }
} catch {
    Add-Fail "/ready 请求失败：$($_.Exception.Message)"
}

Write-Host '[3/4] /types'
$codes = @()
try {
    $r = Invoke-Api -Method GET -Path '/types'
    if ($r.Json.code -ne 0) { Add-Fail "/types code=$($r.Json.code)" }
    else {
        $codes = @($r.Json.data.types)
        Write-Host ("      共 {0} 型" -f $codes.Count)
        $codes | ForEach-Object { Write-Host ("        {0,-5} {1}" -f $_.code, $_.name) }
        if ($codes.Count -eq 26) { Add-Pass 'types 列表 26 条' } else { Add-Fail "types 列表 $($codes.Count) 条，期望 26" }
    }
} catch {
    Add-Fail "/types 请求失败：$($_.Exception.Message)"
}
try {
    $m = Invoke-Api -Method GET -Path '/metrics'
    if ($m.Json.code -eq 0) { Add-Pass "/metrics ok total=$($m.Json.data.total_requests) uptime=$($m.Json.data.uptime_s)s" }
    else { Add-Warn "/metrics code=$($m.Json.code)" }
} catch {
    Add-Warn "/metrics 请求失败：$($_.Exception.Message)"
}

Write-Host '[4/4] 逐型推理'
if ($SkipInfer -or -not $WithInfer) {
    Write-Host '      已跳过（未加 -WithInfer）。只读探测结束。' -ForegroundColor DarkGray
} else {
    $wordsTypes = @(1005, 1015, 1022)
    $iconTypes  = @(1006, 1017, 1023)
    $bgTypes    = @(1004, 1010, 1011, 1012, 1020)
    $extraMap = @{
        1007 = @{ phrase = 'abc' }
        1008 = @{ question = '请选择包含动物的图片' }
        1014 = @{ ques = '' }
        1016 = @{ count = 3 }
        1018 = @{ positions = @() }
        1019 = @{ positions = @() }
        1025 = @{ kind = 'line'; color = 'red' }
        1026 = @{ icons = @(); words = @(); positions = @() }
    }
    foreach ($c in $codes) {
        $code = [int]$c.code
        $body = @{ type = $code; image = $tinyPng; extra = @{} }
        if ($wordsTypes -contains $code) { $body.extra['words'] = @('测', '试') }
        if ($iconTypes -contains $code) { $body.extra['icons'] = @($tinyPng) }
        if ($bgTypes -contains $code) { $body.gap_image = $tinyPng }
        if ($extraMap.ContainsKey($code)) {
            foreach ($k in $extraMap[$code].Keys) { $body.extra[$k] = $extraMap[$code][$k] }
        }
        $t0 = Get-Date
        try {
            $r = Invoke-Api -Method POST -Path '/solve' -Body $body -Timeout 180
            $ms = [int]((Get-Date) - $t0).TotalMilliseconds
            if ($r.Json.code -eq 0) {
                Add-Pass ("{0} {1} {2}ms" -f $code, $c.name, $ms)
            } elseif ($r.Json.code -in @(-101, -100)) {
                if ($Strict) { Add-Fail ("{0} 参数类错误 code={1}" -f $code, $r.Json.code) }
                else { Add-Warn ("{0} 参数类错误 code={1}（合成图缺上下文，属预期）" -f $code, $r.Json.code) }
            } elseif ($r.Json.code -eq -504) {
                if ($Strict) { Add-Fail ("{0} 超时 -504" -f $code) } else { Add-Warn ("{0} 超时 -504，检查 INFER_TIMEOUT" -f $code) }
            } elseif ($r.Json.code -eq -429) {
                Add-Fail ("{0} 触发限流 -429" -f $code)
            } else {
                if ($Strict) { Add-Fail ("{0} code={1} message={2}" -f $code, $r.Json.code, $r.Json.message) }
                else { Add-Warn ("{0} code={1} message={2}" -f $code, $r.Json.code, $r.Json.message) }
            }
        } catch {
            Add-Fail ("{0} 请求异常：{1}" -f $code, $_.Exception.Message)
        }
    }
}

Write-Host ''
Write-Host '=== 汇总 ===' -ForegroundColor Cyan
Write-Host ("PASS={0}  WARN={1}  FAIL={2}" -f $script:pass, $script:warn, $script:fail)
if ($script:warns.Count -gt 0) {
    Write-Host '--- WARN 明细 ---' -ForegroundColor Yellow
    $script:warns | ForEach-Object { Write-Host ("  - {0}" -f $_) }
}
if ($script:fails.Count -gt 0) {
    Write-Host '--- FAIL 明细 ---' -ForegroundColor Red
    $script:fails | ForEach-Object { Write-Host ("  - {0}" -f $_) }
    exit 1
}
if ($script:warn -eq 0) { Write-Host 'RESULT: ALL PASS' -ForegroundColor Green } else { Write-Host 'RESULT: PASS (with warnings)' -ForegroundColor Yellow }
exit 0