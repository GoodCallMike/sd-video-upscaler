<#
  SD to HD (1080p by default) on Windows / NVIDIA: crop + shrink to native SD, Real-ESRGAN, encode, in one pass.

  One-time setup (PowerShell):
    winget install Gyan.FFmpeg          # ffmpeg + ffprobe on PATH (reopen the terminal after)
    winget install Python.Python.3.13
    py -3.13 -m venv $HOME\sd2hd-venv
    & $HOME\sd2hd-venv\Scripts\Activate.ps1
    # RTX 50xx (Blackwell) needs a CUDA 12.8+ build of PyTorch; the plain PyPI wheel is CPU-only on Windows.
    pip install torch --index-url https://download.pytorch.org/whl/cu130
    pip install numpy
    python -c "import torch; print(torch.cuda.get_device_name(0))"   # should print the RTX 5090
    # Put realesr-general-x4v3.pth and realesr-general-wdn-x4v3.pth next to this script.

  Usage:
    .\run_episode.ps1 -In "D:\TV\Tales...S02E04...mkv" -Out "D:\TV\out\S02E04.mkv" -Start 900 -Duration 10   # test clip
    .\run_episode.ps1 -In "D:\TV\Tales...S02E04...mkv" -Out "D:\TV\out\S02E04.mkv"                          # full episode
    .\run_episode.ps1 -In "D:\TV\Season 2" -Out "D:\TV\out\Season 2"                                        # every .mkv in a folder

  -Mode fake-hd (default, SD already stretched to HD with black bars, like the sample),
        film (true 480i from film: inverse telecine), video (true 480i video: bob deinterlace).
  -Encoder libx265 (default, best quality per GB), hevc_nvenc (several times faster on the 5090),
           auto (first working GPU encoder, else libx265) or any other choice listed in the README.
  -Resolution 720, 1080 (default), 1440 or 4K output height; width keeps the aspect ratio.
  -Model   path to any upscaling model spandrel can load, instead of realesr-general.
#>
param(
  [Parameter(Mandatory)] [string] $In,
  [Parameter(Mandatory)] [string] $Out,
  [ValidateSet("fake-hd", "film", "video")] [string] $Mode = "fake-hd",
  [string] $Crop = "1438:1036:242:22",
  [double] $Denoise = 0.5,
  [int] $Crf = 18,
  [ValidateSet("720", "1080", "1440", "2160", "4K")] [string] $Resolution = "1080",
  [ValidateSet("auto", "auto-av1", "libx265", "libsvtav1", "hevc_nvenc", "av1_nvenc", "hevc_qsv", "av1_qsv", "hevc_amf", "av1_amf", "hevc_videotoolbox")] [string] $Encoder = "libx265",
  [string] $Model = "",
  [double] $Start = -1,
  [double] $Duration = -1
)
$ErrorActionPreference = "Stop"
$Here = $PSScriptRoot
$Height = if ($Resolution -eq "4K") { 2160 } else { [int]$Resolution }

function Convert-One([string] $src, [string] $dst) {
  New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
  $vf = switch ($Mode) {
    "fake-hd" { "crop=$Crop,scale=720:540:flags=spline,setsar=1" }
    "film"    { "fieldmatch,yadif=deint=interlaced,decimate,scale=720:540:flags=spline,setsar=1" }
    "video"   { "bwdif=mode=send_field:parity=auto,scale=720:540:flags=spline,setsar=1" }
  }
  $extra = @()
  if ($Start -ge 0)    { $extra += @("--ss", $Start) }
  if ($Duration -gt 0) { $extra += @("--t", $Duration) }
  if ($Model)          { $extra += @("--model", (Resolve-Path $Model).Path) }

  # One pass: ffmpeg decode + prefilter -> Real-ESRGAN on the GPU -> encoder, audio/subs copied.
  Write-Host "$([IO.Path]::GetFileName($src)) -> $dst"
  python "$Here\esrgan_upscale.py" $src $dst --vf $vf --mux $src --encoder $Encoder --crf $Crf --height $Height `
    --denoise $Denoise --models $Here @extra
  if ($LASTEXITCODE) { throw "failed on $src" }
}

if (Test-Path $In -PathType Container) {
  foreach ($f in Get-ChildItem $In -Filter *.mkv) {
    Convert-One $f.FullName (Join-Path $Out $f.Name)
  }
} else {
  Convert-One $In $Out
}
