<#
.SYNOPSIS
Download a Wikipedia ZIM file into data/kiwix for the kiwix service (ticket M0-06).

.DESCRIPTION
The default is a 6 MB French selection, enough for kiwix-serve to start and pass
its health check. For real use, pick a full file from
https://download.kiwix.org/zim/wikipedia/ (e.g. wikipedia_fr_all_nopic_2026-05.zim,
12 GB, or wikipedia_fr_all_mini_2026-11.zim, 5.3 GB). Wikipedia content is
CC BY-SA 4.0; files stay in data/, which git ignores.

The file is checked against the SHA-256 published by Kiwix before it is kept.
Works with Windows PowerShell 5.1 and PowerShell 7 (Windows, Linux, macOS).

.EXAMPLE
scripts/fetch-kiwix.ps1

.EXAMPLE
scripts/fetch-kiwix.ps1 -Name wikipedia_fr_all_nopic_2026-05.zim
#>
param(
    [string]$Name = "wikipedia_fr_climate-change_mini_2026-10.zim",
    [string]$BaseUrl = "https://download.kiwix.org/zim/wikipedia"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # the progress bar makes downloads very slow in 5.1

$root = Split-Path -Parent $PSScriptRoot
$target = Join-Path (Join-Path $root "data") "kiwix"
New-Item -ItemType Directory -Force -Path $target | Out-Null

$file = Join-Path $target $Name
if (Test-Path $file) {
    Write-Host "Already present: $file"
    exit 0
}

$url = "$BaseUrl/$Name"
$part = "$file.part"
Write-Host "Downloading $url"
Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing

$checksum = (Invoke-WebRequest -Uri "$url.sha256" -UseBasicParsing).Content
if ($checksum -is [byte[]]) { $checksum = [System.Text.Encoding]::ASCII.GetString($checksum) }
$expected = ($checksum.Trim() -split '\s+')[0]
$actual = (Get-FileHash -Algorithm SHA256 -Path $part).Hash
if ($actual -ne $expected) {
    Remove-Item -Path $part -Force
    throw "SHA-256 mismatch for ${Name}: expected $expected, got $actual. File removed."
}

Move-Item -Path $part -Destination $file
$size = [math]::Round((Get-Item $file).Length / 1MB, 1)
Write-Host "Saved $file ($size MB, SHA-256 verified)"
Write-Host "Restart kiwix to serve it: docker compose up -d --wait kiwix"
