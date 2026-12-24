# Copies the nets of the nn-exp run called <Name> into bench-depth/nn/weights/<Name>/ (commit that folder to keep them).
#   .\bench-depth\nn\keep.ps1 t9a
param([Parameter(Mandatory)][string]$Name, [string]$Repo = "marginal23326/strongsnake")
$ErrorActionPreference = "Stop"
$runs = gh run list -R $Repo -w nn-exp.yml -L 300 --json databaseId,displayTitle | ConvertFrom-Json
$run = $runs | Where-Object { $_.displayTitle.StartsWith("exp $Name |") } | Select-Object -First 1
if (-not $run) { throw "no nn-exp run called $Name" }
$tmp = Join-Path ([IO.Path]::GetTempPath()) "nnw_$Name"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
gh run download $run.databaseId -R $Repo -p "weights-$Name-*" -D $tmp
if ($LASTEXITCODE) { throw "download of run $($run.databaseId) failed" }
$dir = Join-Path $PSScriptRoot "weights/$Name"
New-Item -ItemType Directory -Force $dir | Out-Null
Get-ChildItem $tmp -Recurse -File -Filter "nn_*" | Copy-Item -Destination $dir
Remove-Item $tmp -Recurse -Force
Get-ChildItem $dir
