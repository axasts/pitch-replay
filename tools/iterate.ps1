# Re-extract the 1-minute test clip (detections are cached) and audit it.
# Usage: .\tools\iterate.ps1 v1
param([Parameter(Mandatory)] [string]$Name, [int]$Tile = 960, [string]$Video = "..\videos\Prova 2 hq.mp4")
$env:SDL_VIDEODRIVER = "dummy"
$out = "build\iter-$Name"
# Reuse the detector cache of an earlier run so only the cheap stages rerun.
if (-not (Test-Path "$out\.cache") -and (Test-Path "build\prova2-1min\.cache")) {
    New-Item -ItemType Directory -Force $out | Out-Null
    Copy-Item -Recurse "build\prova2-1min\.cache" "$out\.cache"
}
.\.venv\Scripts\pitch-replay extract $Video -o $out --fixed-camera calib\home-camera.json `
    --tile-size $Tile --start 0 --end 60 --device cuda --roles calib\roles-prova2.json 2>&1 |
    Select-String "usable|error" | ForEach-Object { $_.Line }
.\.venv\Scripts\pitch-replay audit $out --json "$out-audit.json" | Select-Object -First 25
