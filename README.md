# SD to 1080p AI upscaler

Upscales standard-definition video (DVD rips, old TV episodes, SD content stretched into an HD frame) to 1080p with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)'s `realesr-general-x4v3` model.

Everything happens in one pass through ffmpeg pipes, with no temporary image files:

1. ffmpeg decodes the source, crops off black bars and scales the picture back to its native SD size.
2. PyTorch runs Real-ESRGAN on each frame (4x), then resizes to 1080 lines on the GPU.
3. ffmpeg encodes the result (HEVC) and copies the audio and subtitle tracks from the source.

The original file is never modified.

## What's in the repo

| File | What it does |
| --- | --- |
| `esrgan_upscale.py` | The upscaler. Runs on NVIDIA (CUDA), Apple Silicon (MPS) or CPU with only PyTorch and numpy. |
| `convert.ps1` | Recommended Windows wrapper. Detects black bars per file, uses tuned "natural detail" settings, and adds an AAC stereo track next to the original audio. |
| `run_episode.ps1` | Older Windows wrapper with a fixed crop and deinterlacing modes for true interlaced sources. |

## Requirements

- **ffmpeg and ffprobe** on your PATH.
- **Python 3.10 or newer** with **PyTorch** and **numpy**.
- **A GPU is strongly recommended.** An NVIDIA card with a CUDA build of PyTorch is the main target. Apple Silicon works through MPS. CPU works but is very slow.
- **Disk space** for the output: a half-hour episode came out around 850 MB at `convert.ps1`'s defaults.

## Setup (Windows, NVIDIA)

```powershell
winget install Gyan.FFmpeg          # reopen the terminal afterwards so ffmpeg is on PATH
winget install Python.Python.3.13
py -3.13 -m venv $HOME\sd2hd-venv
& $HOME\sd2hd-venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install numpy
python -c "import torch; print(torch.cuda.get_device_name(0))"   # should print your GPU
```

The plain `pip install torch` wheel is CPU-only on Windows, so use the CUDA index URL above. RTX 50-series (Blackwell) cards need a CUDA 12.8 or newer build. `convert.ps1` expects the venv at `$HOME\sd2hd-venv`.

Then download the two model files and put them next to the scripts:

- [realesr-general-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth)
- [realesr-general-wdn-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth)

## Setup (macOS or Linux)

```bash
# macOS: brew install ffmpeg      Debian/Ubuntu: sudo apt install ffmpeg
python3 -m venv ~/sd2hd-venv && source ~/sd2hd-venv/bin/activate
pip install torch numpy          # on Linux with NVIDIA, use the CUDA index URL from pytorch.org
```

Download the same two model files next to `esrgan_upscale.py`, then use the Python script directly (see below).

## Usage (Windows)

Always start with a test clip to check the look before committing to a full episode:

```powershell
# 10 second test clip from 15:00 into the episode
powershell -ExecutionPolicy Bypass -File .\convert.ps1 "D:\TV\episode.mkv" -Test

# Full episode
powershell -ExecutionPolicy Bypass -File .\convert.ps1 "D:\TV\episode.mkv"

# Every .mkv in a folder
powershell -ExecutionPolicy Bypass -File .\convert.ps1 "D:\TV\Season 2"
```

Output goes to an `Upscaled` folder next to the folder holding the scripts, named `<original>.AI-Upscale.mkv`. Pass `-OutDir` to put it somewhere else.

`convert.ps1` options:

| Option | Default | Meaning |
| --- | --- | --- |
| `-OutDir` | `..\Upscaled` | Where finished files go. |
| `-Crf` | `20` | x265 quality. Lower is better quality and bigger files; 16 to 22 is the useful range. |
| `-Grain` | `1` | Fine film grain added back after upscaling, which hides the waxy AI look. 0 turns it off; 2 to 4 is heavy. |
| `-Test` | off | Encode only 10 seconds starting at 15:00. |

`run_episode.ps1` is the older wrapper. It uses a fixed `-Crop` instead of detection, and its `-Mode` handles sources that aren't simply stretched SD: `fake-hd` (default, SD stretched into an HD frame with black bars), `film` (true 480i from film, inverse telecine) or `video` (true 480i video, bob deinterlace). It also offers `-Encoder hevc_nvenc` and `-Start` / `-Duration` for test clips.

## Usage (any platform, Python directly)

```bash
python esrgan_upscale.py in.mkv out.mkv \
    --vf "crop=1438:1036:242:22,scale=720:540:flags=spline" \
    --mux in.mkv --encoder libx265 --crf 20 \
    --denoise 0 --blend 0.25 --grain 1 \
    --ss 900 --t 10            # drop these two for the full file
```

To find the crop for your file, run `ffmpeg -ss 600 -i in.mkv -t 60 -vf cropdetect -f null -` and use the `crop=` value it settles on. Then scale to the native SD size (720x540 for 4:3, or 960x720 to keep a bit more detail).

| Option | Default | Meaning |
| --- | --- | --- |
| `--vf` | none | ffmpeg filter applied before upscaling: crop, deinterlace, scale back to native SD. |
| `--denoise` | `0.5` | Blends the two models. 0 keeps grain and texture; 1 scrubs noise and compression artifacts hardest but looks smoother. |
| `--blend` | `0` | Mixes back this fraction (0 to 1) of a plain bicubic upscale to keep the original texture. 0.25 looks natural. |
| `--grain` | `0` | Adds fine luma grain, in 8-bit code values. |
| `--encoder` | `ffv1` | `libx265` gives the best quality per GB. `hevc_nvenc` is several times faster on NVIDIA but bigger. `ffv1` is a lossless intermediate. |
| `--crf` | `18` | Quality for libx265 / hevc_nvenc. |
| `--x265` | none | Extra x265 parameters, such as `no-sao=1:aq-strength=1.3`. |
| `--mux` | none | Copy audio and subtitles from this file (usually the input). |
| `--height` | `1080` | Output height. Width keeps the aspect ratio. |
| `--ss`, `--t` | none | Start time and duration in seconds, for test clips. |
| `--frames` | `0` | Stop after N frames, for testing. |
| `--device` | `auto` | `cuda`, `mps` or `cpu`. |
| `--models` | script folder | Folder containing the two `.pth` files. |

## Speed

On an RTX 5090 with `convert.ps1`'s defaults (960x720 upscaled to 1440x1080, libx265 `-preset slow`), a half-hour episode of about 50,000 frames ran at roughly 16 fps and took about 50 minutes. `--encoder hevc_nvenc` moves encoding onto the GPU and is faster, at the cost of somewhat larger files. Slower GPUs will take proportionally longer, and CPU-only runs take many hours per episode.

## Credits

The model and weights are from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang et al. (BSD-3-Clause). `esrgan_upscale.py` reimplements its `SRVGGNetCompact` network so the official weights load without installing basicsr.
