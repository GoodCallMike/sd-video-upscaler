<#
  SD-to-HD AI upscale (1080p by default) with the "F" settings (natural detail, light grain, dark-scene safe).

  Run from any PowerShell window:
    powershell -ExecutionPolicy Bypass -File "...\pipeline\convert.ps1" "D:\TV\episode.mkv"
    powershell -ExecutionPolicy Bypass -File "...\convert.ps1" "D:\TV\Season 2"            # every .mkv in the folder
    powershell -ExecutionPolicy Bypass -File "...\convert.ps1" "D:\TV\episode.mkv" -Test   # 10 second test clip at 15:00
    ... -Encoder auto                      # GPU encoder (NVIDIA / Intel / AMD / Apple) if there is one, else libx265
    ... -Resolution 4K                     # 720, 1080 (default), 1440 or 4K; width follows the picture's shape
    ... -Model "C:\models\4x-Foo.pth"      # any upscaling model spandrel can load, instead of realesr-general

  Output goes to an "Upscaled" folder next to the pipeline folder (or -OutDir), named <original>.AI-Upscale.mkv.
  The black bars are detected per file. The original is never modified.
#>
param(
  [Parameter(Mandatory, Position = 0)] [string] $In,
  [string] $OutDir = (Join-Path (Split-Path $PSScriptRoot) "Upscaled"),
  [int] $Crf = 20,
  [ValidateSet("720", "1080", "1440", "2160", "4K")] [string] $Resolution = "1080",
  [ValidateSet("auto", "auto-av1", "libx265", "libsvtav1", "hevc_nvenc", "av1_nvenc", "hevc_qsv", "av1_qsv", "hevc_amf", "av1_amf", "hevc_videotoolbox")] [string] $Encoder = "libx265",
  [string] $Model = "",
  [double] $Grain = 1,
  [switch] $Test
)
# "Continue": ffmpeg and the upscaler print progress on stderr, which "Stop" would treat as a failure.
# Real failures are caught through $LASTEXITCODE below.
$ErrorActionPreference = "Continue"
$Here = $PSScriptRoot
$Height = if ($Resolution -eq "4K") { 2160 } else { [int]$Resolution }
$Py = "$HOME\sd2hd-venv\Scripts\python.exe"
$env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")

function Get-Crop([string] $src) {
  # Most common crop over a minute from the middle of the file.
  $dur = [double](ffprobe -v error -show_entries format=duration -of csv=p=0 $src)
  $at = [math]::Max(0, [math]::Floor($dur / 3))
  $crops = ffmpeg -hide_banner -ss $at -i $src -t 60 -vf "format=yuv420p,cropdetect=limit=0.1:round=2" -an -sn -f null - 2>&1 |
    Select-String "crop=(\d+:\d+:\d+:\d+)" | ForEach-Object { $_.Matches[0].Groups[1].Value }
  ($crops | Group-Object | Sort-Object Count -Descending | Select-Object -First 1).Name
}

function Convert-One([string] $src) {
  New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
  $tag = if ($Height -eq 1080) { "" } else { ".${Resolution}" + $(if ($Resolution -ne "4K") { "p" } else { "" }) }
  $name = [IO.Path]::GetFileNameWithoutExtension($src) + ($(if ($Test) { ".TEST" } else { "" })) + "$tag.AI-Upscale.mkv"
  $dst = Join-Path $OutDir $name
  $tmp = "$dst.tmp.mkv"

  Write-Host "[1/3] Finding black bars..."
  $crop = Get-Crop $src
  $cw, $ch = $crop.Split(":")[0..1] | ForEach-Object { [int]$_ }
  # Feed the AI a 720-line picture with the source's own shape (960x720 for 4:3).
  # Crops a few pixels off true 4:3 (common with stretched SD) snap to exactly 960x720 -> 1440x1080 (2880x2160 at 4K).
  $ratio = $cw / $ch
  $w = if ($ratio -gt 1.27 -and $ratio -lt 1.40) { 960 } else { [math]::Round(720 * $ratio / 2) * 2 }
  $vf = "crop=$crop,scale=${w}:720:flags=spline,setsar=1"
  Write-Host "      crop $crop, output $dst"
  Write-Host "[2/3] Upscaling and encoding..."

  $extra = if ($Test) { @("--ss", "900", "--t", "10") } else { @() }
  if ($Model) { $extra += @("--model", (Resolve-Path $Model).Path) }
  & $Py "$Here\esrgan_upscale.py" $src $tmp --vf $vf --mux $src --encoder $Encoder --crf $Crf --height $Height `
    --denoise 0 --blend 0.25 --grain $Grain --x265 "no-sao=1:aq-strength=1.3:psy-rdoq=2:deblock=-2,-2" `
    --models $Here @extra
  if ($LASTEXITCODE) { throw "upscale failed on $src" }

  Write-Host "[3/3] Adding AAC audio track..."
  # AAC as the default track (plays everywhere), original audio kept as track 2.
  ffmpeg -v error -y -i $tmp -map 0:v -map 0:a:0 -map 0:a:0 -map 0:s? -c:v copy -c:s copy `
    -c:a:0 aac -b:a:0 256k -c:a:1 copy -metadata:s:a:0 title="AAC Stereo" -metadata:s:a:1 title="Original audio" `
    -disposition:a:0 default -disposition:a:1 0 $dst
  if ($LASTEXITCODE) { throw "audio remux failed on $src" }
  Remove-Item $tmp
  Write-Host ("Finished: {0} ({1:N0} MB)" -f $name, ((Get-Item $dst).Length / 1MB)) -ForegroundColor Green
}

$files = @(if (Test-Path $In -PathType Container) { Get-ChildItem $In -Filter *.mkv | ForEach-Object FullName } else { $In })
$start = Get-Date
for ($i = 0; $i -lt $files.Count; $i++) {
  Write-Host ""
  Write-Host ("=== File {0} of {1}: {2}" -f ($i + 1), $files.Count, [IO.Path]::GetFileName($files[$i])) -ForegroundColor Cyan
  Convert-One $files[$i]
}
Write-Host ""
Write-Host ("All done: {0} file(s) in {1:hh\:mm\:ss}" -f $files.Count, ((Get-Date) - $start)) -ForegroundColor Green
