# SD to 1080p AI upscaler

Upscales standard-definition video to 1080p with Real-ESRGAN (`realesr-general-x4v3`), driven through ffmpeg pipes in a single pass: decode, crop and prefilter, upscale on the GPU, encode, and copy audio and subtitles.

- `esrgan_upscale.py`: the upscaler. Runs on CUDA, Apple Silicon (MPS) or CPU with only PyTorch and numpy.
- `convert.ps1`: one-command wrapper. Detects black bars per file, upscales with natural-detail settings, and adds an AAC audio track.
- `run_episode.ps1`: earlier wrapper with manual crop and deinterlace modes (`fake-hd`, `film`, `video`).

## Setup

See the comment block at the top of `run_episode.ps1` for one-time setup (ffmpeg, Python venv, PyTorch with CUDA). Download the two model files next to the scripts:

- https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
- https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth

## Usage

```powershell
powershell -ExecutionPolicy Bypass -File .\convert.ps1 "D:\TV\episode.mkv" -Test   # 10 second test clip
powershell -ExecutionPolicy Bypass -File .\convert.ps1 "D:\TV\Season 2"            # every .mkv in a folder
```

Output goes to an `Upscaled` folder next to this one (or `-OutDir`). The original file is never modified.
