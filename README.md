# SD to HD AI upscaler

Upscales standard-definition video (DVD rips, old TV episodes, SD content stretched into an HD frame) to 1080p (or 720p, 1440p or 4K) with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)'s `realesr-general-x4v3` model.

Everything happens in one pass through ffmpeg pipes, with no temporary image files:

1. ffmpeg decodes the source, crops off black bars and scales the picture back to its native SD size.
2. PyTorch runs Real-ESRGAN on each frame (4x), then resizes to 1080 lines (or the resolution you pick) on the GPU.
3. ffmpeg encodes the result (HEVC or AV1, in software or on your GPU) and copies the audio and subtitle tracks from the source.

The same `convert.py` command works on Windows, macOS and Linux, and there's an optional point-and-click [GUI](#gui-optional) on top of it.

You can swap in a different upscaling model (see [Using your own model](#using-your-own-model)) and pick a hardware encoder for NVIDIA, Intel, AMD or Apple (see [Encoders](#encoders)).

The original file is never modified.

## What's in the repo

| File | What it does |
| --- | --- |
| `convert.py` | The recommended way to run it, on any platform. Detects black bars per file, uses tuned "natural detail" settings, and adds an AAC stereo track next to the original audio. Does one file or a whole folder. |
| `gui.py` | Optional browser-based GUI on top of `convert.py` (needs `pip install gradio`). |
| `esrgan_upscale.py` | The upscaler. Runs on NVIDIA (CUDA), Apple Silicon (MPS) or CPU with only PyTorch and numpy (plus spandrel if you use your own model). Picks the output resolution, model and encoder. |
| `convert.ps1` | Windows shortcut for `convert.py` with PowerShell-style options. Uses the venv at `$HOME\sd2hd-venv` automatically. |
| `run_episode.ps1` | Older Windows wrapper with a fixed crop and deinterlacing modes for true interlaced sources. Takes the same `-Resolution`, `-Encoder` and `-Model` options. |

## Requirements

- **ffmpeg and ffprobe** on your PATH. For GPU encoding, a build that includes the hardware encoders (the gyan.dev Windows builds and Homebrew's ffmpeg do).
- **Python 3.10 or newer** with **PyTorch** and **numpy**. **spandrel** is optional, only for [your own models](#using-your-own-model), and **gradio** only for the [GUI](#gui-optional).
- **A GPU is strongly recommended.** An NVIDIA card with a CUDA build of PyTorch is the main target. Apple Silicon works through MPS. CPU works but is very slow.
- **Disk space** for the output: a half-hour episode came out around 850 MB at `convert.py`'s defaults (1080p, libx265). 4K files are roughly three times that.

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

The plain `pip install torch` wheel is CPU-only on Windows, so use the CUDA index URL above. RTX 50-series (Blackwell) cards need a CUDA 12.8 or newer build. `convert.ps1` uses the venv at `$HOME\sd2hd-venv` if it exists, else the `python` on your PATH.

Then download the two model files and put them next to the scripts:

- [realesr-general-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth)
- [realesr-general-wdn-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth)

## Setup (macOS or Linux)

```bash
# macOS: brew install ffmpeg      Debian/Ubuntu: sudo apt install ffmpeg
python3 -m venv ~/sd2hd-venv && source ~/sd2hd-venv/bin/activate
pip install torch numpy          # on Linux with NVIDIA, use the CUDA index URL from pytorch.org
```

Download the same two model files next to `convert.py` and `esrgan_upscale.py`, then run `convert.py` (see [Usage](#usage)).

Optional, only for [your own models](#using-your-own-model): `pip install spandrel`. On Windows with a CUDA build of PyTorch, add `--extra-index-url https://download.pytorch.org/whl/cu130` so pip keeps your CUDA PyTorch instead of swapping in the CPU-only build.

## Usage

Run `convert.py` with the Python that has PyTorch (your venv). Always start with a test clip to check the look before committing to a full episode:

```bash
# 10 second test clip from 15:00 into the episode
python convert.py "D:\TV\episode.mkv" --test          # Windows
python convert.py ~/TV/episode.mkv --test             # macOS / Linux

# Full episode
python convert.py ~/TV/episode.mkv

# Every .mkv in a folder
python convert.py "~/TV/Season 2"

# 4K, encoded on whatever GPU this machine has
python convert.py ~/TV/episode.mkv --resolution 4K --encoder auto

# Your own model, AV1 on an NVIDIA RTX 40/50-series card
python convert.py ~/TV/episode.mkv --model ~/models/4x-SomeModel.safetensors --encoder av1_nvenc
```

On Windows, `convert.ps1` does the same thing with PowerShell-style options and finds the venv for you, so you don't have to activate it:

```powershell
powershell -ExecutionPolicy Bypass -File .\convert.ps1 "D:\TV\episode.mkv" -Test
powershell -ExecutionPolicy Bypass -File .\convert.ps1 "D:\TV\Season 2" -Resolution 4K -Encoder auto
```

Output goes to an `Upscaled` folder next to the folder holding the scripts, named `<original>.AI-Upscale.mkv` (with `.TEST` for test clips, and the resolution, such as `.4K`, for anything other than 1080p). Pass `--out-dir` (`-OutDir`) to put it somewhere else.

Options (`convert.py` spelling first, `convert.ps1` spelling second):

| Option | Default | Meaning |
| --- | --- | --- |
| `--out-dir` / `-OutDir` | `../Upscaled` | Where finished files go. |
| `--crf` / `-Crf` | `20` | Quality. Lower is better quality and bigger files; 16 to 22 is the useful range. |
| `--resolution` / `-Resolution` | `1080` | Output height: `720`, `1080`, `1440` or `4K` (`2160`). Width follows the picture's shape. Files other than 1080p get the resolution in their name, such as `.4K.AI-Upscale.mkv`. |
| `--encoder` / `-Encoder` | `libx265` | Any choice from [Encoders](#encoders). `auto` uses your GPU's encoder if it has one. |
| `--model` / `-Model` | none | Path to [your own model](#using-your-own-model) instead of realesr-general. |
| `--grain` / `-Grain` | `1` | Fine film grain added back after upscaling, which hides the waxy AI look. 0 turns it off; 2 to 4 is heavy. |
| `--test` / `-Test` | off | Encode only 10 seconds starting at 15:00. |

## GUI (optional)

`gui.py` is a small point-and-click front end that runs `convert.py` for you. It opens a page in your browser where you paste or browse to a video or folder, pick the resolution, encoder, model, quality and grain, and watch a progress bar with the time left. The Stop button ends the run, including the upscaler and ffmpeg.

```bash
pip install gradio          # once, in the same venv as PyTorch
python gui.py               # opens http://127.0.0.1:7860
```

On Windows with a CUDA build of PyTorch, add `--extra-index-url https://download.pytorch.org/whl/cu130` to the `pip install` so pip doesn't swap in the CPU-only PyTorch. The page only listens on your own computer, not on your network. Model files you drop next to the scripts show up in the Model list; you can also type the path to any other model there. "Test clip" is ticked by default, so untick it for the full run.

`run_episode.ps1` is the older wrapper. It uses a fixed `-Crop` instead of detection, and its `-Mode` handles sources that aren't simply stretched SD: `fake-hd` (default, SD stretched into an HD frame with black bars), `film` (true 480i from film, inverse telecine) or `video` (true 480i video, bob deinterlace). It also takes `-Resolution`, `-Encoder`, `-Model`, and `-Start` / `-Duration` for test clips.

## Advanced: running the upscaler directly

`convert.py` picks the crop and settings for you. To control every step yourself, call `esrgan_upscale.py` directly:

```bash
python esrgan_upscale.py in.mkv out.mkv \
    --vf "crop=1438:1036:242:22,scale=720:540:flags=spline" \
    --mux in.mkv --encoder libx265 --crf 20 \
    --denoise 0 --blend 0.25 --grain 1 \
    --ss 900 --t 10            # drop these two for the full file

# Same, but 4K with your own model and the first working GPU encoder
python esrgan_upscale.py in.mkv out.mkv --vf "..." --mux in.mkv \
    --model 4x-SomeModel.safetensors --height 2160 --encoder auto
```

To find the crop for your file, run `ffmpeg -ss 600 -i in.mkv -t 60 -vf cropdetect -f null -` and use the `crop=` value it settles on. Then scale to the native SD size (720x540 for 4:3, or 960x720 to keep a bit more detail).

| Option | Default | Meaning |
| --- | --- | --- |
| `--vf` | none | ffmpeg filter applied before upscaling: crop, deinterlace, scale back to native SD. |
| `--denoise` | `0.5` | Blends the two models. 0 keeps grain and texture; 1 scrubs noise and compression artifacts hardest but looks smoother. |
| `--blend` | `0` | Mixes back this fraction (0 to 1) of a plain bicubic upscale to keep the original texture. 0.25 looks natural. |
| `--grain` | `0` | Adds fine luma grain, in 8-bit code values. |
| `--encoder` | `ffv1` | See [Encoders](#encoders). `ffv1` is a lossless intermediate. |
| `--crf` | `18` | Quality, lower is better. One number for every encoder; each maps it to its own scale. |
| `--model` | none | Use [your own model](#using-your-own-model) instead of realesr-general. |
| `--x265` | none | Extra x265 parameters, such as `no-sao=1:aq-strength=1.3`. |
| `--mux` | none | Copy audio and subtitles from this file (usually the input). |
| `--height` | `1080` | Output height, such as 720, 1080, 1440 or 2160 for 4K. Width keeps the aspect ratio. |
| `--ss`, `--t` | none | Start time and duration in seconds, for test clips. |
| `--frames` | `0` | Stop after N frames, for testing. |
| `--device` | `auto` | `cuda`, `mps` or `cpu`. |
| `--models` | script folder | Folder containing the two realesr-general `.pth` files. |

## Output resolution

`--resolution` (`convert.py`, or `-Resolution` in PowerShell) or `--height` (`esrgan_upscale.py`) sets the final height; the width follows the picture's shape, so a 4:3 show comes out 1440x1080 at 1080p and 2880x2160 at 4K.

- **4K** is close to what the default 4x model produces on its own: `convert.py` feeds it 720 lines, which come out at 2880 lines and are scaled down to 2160. It won't add detail beyond what the model invents, but it avoids your TV's own upscaler. In a test clip, 4K files were about 2.8 times the size of 1080p and libx265 took about 4 times as long, so a GPU encoder (`--encoder auto`) makes more sense there: it ran over 10 times faster than libx265 at 4K, for a somewhat bigger file.
- **720p and 1440p** shrink the 4x result, which is cheap and looks clean.
- **Custom models with a smaller scale cap the useful resolution.** A 2x model makes 1440 lines from a 720-line input, so asking for 4K stretches that the rest of the way with a plain resize. The script prints a note when that happens.

## Encoders

Pick one with `--encoder` (Python) or `-Encoder` (PowerShell). All of them write 10-bit video.

| Encoder | Hardware | Notes |
| --- | --- | --- |
| `libx265` | any CPU | HEVC. Best quality per GB, slowest. |
| `libsvtav1` | any CPU | AV1. Smaller files than x265 at similar quality; plays on newer devices. |
| `hevc_nvenc` | NVIDIA GTX 10-series or newer | HEVC on the GPU. Much faster, files somewhat bigger. |
| `av1_nvenc` | NVIDIA RTX 40-series or newer | AV1 on the GPU. Smaller than `hevc_nvenc` at the same quality. |
| `hevc_qsv` | Intel Quick Sync (6th-gen Core or newer, Arc) | HEVC. *Untested.* |
| `av1_qsv` | Intel Arc, Core Ultra | AV1. *Untested.* |
| `hevc_amf` | AMD Radeon RX 5000 or newer | HEVC. *Untested.* |
| `av1_amf` | AMD Radeon RX 7000 or newer | AV1. *Untested.* |
| `hevc_videotoolbox` | Apple Silicon Mac | HEVC. Apple has no AV1 encoder. *Untested.* |
| `auto` | | First HEVC hardware encoder that works on this machine (NVIDIA, Intel, AMD, Apple, in that order), else `libx265`. |
| `auto-av1` | | Same for AV1 (NVIDIA, Intel, AMD), else `libsvtav1`. |
| `ffv1` | any CPU | Lossless intermediate, very large. |

The hardware encoders need an ffmpeg build that includes them (the gyan.dev Windows builds and Homebrew's ffmpeg do) and a current GPU driver. `auto` checks each one with a tiny test encode, because ffmpeg lists encoders whether or not the hardware is present.

`--crf` means roughly the same thing for each encoder: libx265 and libsvtav1 use it as their CRF, NVENC as `-cq`, Quick Sync as `-global_quality`, AMF as the QVBR quality level, and VideoToolbox as `-q:v` (converted to its 1 to 100 scale, higher is better). AV1 encoders get `crf + 4` on their 0 to 63 scale, which measured about the same quality as HEVC at `crf` in a noticeably smaller file. Only the NVIDIA and software encoders were tested; the Intel, AMD and Apple settings follow ffmpeg's documented options, so check a test clip first.

## Using your own model

`--model path/to/model.pth` (or `-Model` in the PowerShell scripts) replaces realesr-general with any single-image upscaling model that [spandrel](https://github.com/chaiNNer-org/spandrel) can load: ESRGAN and Real-ESRGAN (including community models such as those on [OpenModelDB](https://openmodeldb.info/)), SwinIR, HAT, DAT, OmniSR, SPAN, Real-CUGAN and more, in `.pth`, `.pt`, `.ckpt` or `.safetensors` form. Install it once with `pip install spandrel` (see the setup note above).

The architecture and scale are detected from the file, so 1x, 2x and 4x models all work: the result is always resized to `--height`. The model runs in half precision when it supports it. `--denoise` only applies to the built-in realesr-general pair and is ignored with `--model`; `--blend` and `--grain` still work.

Things to know:

- Transformer models (SwinIR, HAT, DAT) are far slower than the default compact model and need much more VRAM; at 960x720 input a large one can run out of memory on smaller GPUs.
- Pick models trained for live-action or compressed video if your source is live action; anime models will look painted.
- Only load model files from sources you trust. spandrel loads `.pth` files through a restricted unpickler, but `.safetensors` files carry no code at all and are safer still.

## Speed

On an RTX 5090 with `convert.py`'s defaults (960x720 upscaled to 1440x1080, libx265 `-preset slow`), a half-hour episode of about 50,000 frames ran at roughly 16 fps and took about 50 minutes, with libx265 as the bottleneck. `--encoder auto` (`hevc_nvenc` on NVIDIA) moves encoding onto the GPU: a 10 second test clip ran at about 30 fps, at the cost of somewhat larger files. At 4K, libx265 is about 4 times slower than at 1080p, while `hevc_nvenc` stays fast (see [Output resolution](#output-resolution)). Custom transformer models are much slower than the default model. Slower GPUs will take proportionally longer, and CPU-only runs take many hours per episode.

## Credits

The model and weights are from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang et al. (BSD-3-Clause). `esrgan_upscale.py` reimplements its `SRVGGNetCompact` network so the official weights load without installing basicsr. Custom models are loaded with [spandrel](https://github.com/chaiNNer-org/spandrel) (MIT).
