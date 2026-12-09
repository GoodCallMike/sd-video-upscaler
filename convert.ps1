<#
  SD-to-HD AI upscale (1080p by default) with the "F" settings (natural detail, light grain, dark-scene safe).
  Windows shortcut for convert.py: same options, PowerShell spelling. All the work happens in convert.py.

  Run from any PowerShell window:
    powershell -ExecutionPolicy Bypass -File "...\pipeline\convert.ps1" "D:\TV\episode.mkv"
    powershell -ExecutionPolicy Bypass -File "...\convert.ps1" "D:\TV\Season 2"            # every .mkv in the folder
    powershell -ExecutionPolicy Bypass -File "...\convert.ps1" "D:\TV\episode.mkv" -Test   # 10 second test clip at 15:00
    ... -Encoder auto                      # GPU encoder (NVIDIA / Intel / AMD / Apple) if there is one, else libx265
    ... -Resolution 4K                     # 720, 1080 (default), 1440 or 4K; width follows the picture's shape
    ... -Model "C:\models\4x-Foo.pth"      # any upscaling model spandrel can load, instead of realesr-general

  Output goes to an "Upscaled" folder next to the pipeline folder (or -OutDir), named <original>.AI-Upscale.mkv.
  The black bars are detected per file. The original is never modified.
  Uses the Python in $HOME\sd2hd-venv if it exists, else the python on PATH.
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
# Pick up ffmpeg if it was installed (e.g. with winget) after this window was opened.
$env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
$Py = "$HOME\sd2hd-venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

$argv = @("$PSScriptRoot\convert.py", $In, "--out-dir", $OutDir, "--crf", $Crf, "--resolution", $Resolution,
          "--encoder", $Encoder, "--grain", $Grain.ToString([Globalization.CultureInfo]::InvariantCulture))
if ($Model) { $argv += @("--model", $Model) }
if ($Test)  { $argv += "--test" }
& $Py @argv
exit $LASTEXITCODE
