# Extract and audit short clips from other moments of the match (held out
# from the tuning minute). Usage: .\tools\validate.ps1 [-Starts 65,80,...]
param([double[]]$Starts = @(65, 80, 95, 110, 125, 135), [double]$Length = 5,
      [int]$Tile = 960, [string]$Video = "..\videos\Prova 2 hq.mp4")
$env:SDL_VIDEODRIVER = "dummy"
foreach ($s in $Starts) {
    $out = "build\val-$s"
    .\.venv\Scripts\pitch-replay extract $Video -o $out --fixed-camera calib\home-camera.json `
        --tile-size $Tile --start $s --end ($s + $Length) --device cuda `
        --roles calib\roles-prova2.json 2>&1 | Out-Null
    .\.venv\Scripts\pitch-replay audit $out --json "$out-audit.json" | Out-Null
}
.\.venv\Scripts\python tools\summarise_audits.py build\val-*-audit.json
