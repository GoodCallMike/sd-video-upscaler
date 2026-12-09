#!/usr/bin/env python3
"""
Real-ESRGAN "general v3" video upscaler driven through ffmpeg pipes.

Runs on NVIDIA (CUDA), Apple Silicon (MPS) or CPU with only PyTorch + numpy.
Uses realesr-general-x4v3, the live-action model from the Real-ESRGAN authors,
blended with its "wdn" (weak-denoise) twin so you can dial how much noise and
compression mush gets scrubbed:  --denoise 0 = keep grain, 1 = scrub hard.

Decodes the source with ffmpeg (optionally cropping/resizing it back to native SD
with --vf), upscales 4x, resizes to --height (default 1080; 720, 1440, 2160 for 4K) on the GPU, and pipes
straight into the final encoder, copying audio and subtitles. One pass, no temp files.

  pip install torch numpy   (RTX 50xx: needs a CUDA 12.8+ build, see README)
  python esrgan_upscale.py in.mkv out.mkv --vf "crop=1438:1036:242:22,scale=720:540:flags=spline" \
      --mux in.mkv --encoder libx265 --denoise 0.5 [--ss 900 --t 10]
  python esrgan_upscale.py prep.mkv upscaled.mkv          # lossless, for 04_encode_mux.sh

Model files (download once, next to this script or pass --models):
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth

Any other upscaling model (ESRGAN, Real-ESRGAN, SwinIR, HAT, DAT, OmniSR, SPAN, ...) can be
dropped in with --model path/to/model.pth (or .safetensors). That needs `pip install spandrel`,
which detects the architecture and scale (1x, 2x, 4x, ...) from the file.
"""
import argparse, json, os, queue, subprocess, sys, threading, time

os.environ.setdefault("SVT_LOG", "2")  # SVT-AV1: warnings and errors only

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SRVGGNetCompact(nn.Module):
    """Same layout as basicsr's SRVGGNetCompact so the official weights load as-is."""

    def __init__(self, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body += [nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1)]
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def load_model(models_dir, denoise, device, half):
    def params(name):
        sd = torch.load(os.path.join(models_dir, name), map_location="cpu", weights_only=True)
        return sd.get("params", sd)

    # Real-ESRGAN's own "denoise strength" trick: interpolate the two networks
    # (x4v3 = full denoise, wdn = weak denoise), same as its inference script.
    a = params("realesr-general-x4v3.pth")
    b = params("realesr-general-wdn-x4v3.pth")
    mixed = {k: denoise * a[k] + (1 - denoise) * b[k] for k in a}
    net = SRVGGNetCompact()
    net.load_state_dict(mixed, strict=True)
    net.eval().to(device)
    return net.half() if half else net


def load_custom_model(path, device, half):
    """Load any single-image SR model spandrel knows. Returns (callable, scale, dtype, label)."""
    try:
        import spandrel
    except ImportError:
        sys.exit("--model needs spandrel: pip install spandrel (see README)")
    desc = spandrel.ModelLoader().load_from_file(path)
    if not isinstance(desc, spandrel.ImageModelDescriptor):
        sys.exit(f"{path}: {desc.architecture.name} is not a single-image upscaling model")
    if desc.input_channels != 3 or desc.output_channels != 3:
        sys.exit(f"{path}: needs an RGB model, this one has {desc.input_channels} input channels")
    dtype = torch.float32
    if half and desc.supports_half:
        dtype = torch.float16
    elif half and device == "cuda" and desc.supports_bfloat16:
        dtype = torch.bfloat16
    desc.to(device).eval()
    desc.model.to(dtype)
    label = f"{os.path.basename(path)} ({desc.architecture.name}, {desc.scale}x, {str(dtype)[6:]})"
    # The descriptor pads the frame to the model's size requirements and crops the result.
    return desc, desc.scale, dtype, label


# Encoder choices. "crf" is one quality number for all of them (lower = better, ~16..24 useful);
# each encoder maps it onto its own scale. AV1 encoders get crf+4 on their 0..63 scales, which
# measured about the same SSIM as HEVC at the given value, in a smaller file.
def encoder_args(name, crf, x265=""):
    av1 = crf + 4
    return {
        "ffv1": ["-c:v", "ffv1", "-level", "3", "-slices", "16", "-pix_fmt", "yuv444p10le"],
        "libx265": ["-c:v", "libx265", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p10le",
                    "-x265-params", "aq-mode=3:psy-rd=1.5:deblock=-1,-1" + (":" + x265 if x265 else "")],
        "libsvtav1": ["-c:v", "libsvtav1", "-preset", "4", "-crf", str(av1), "-pix_fmt", "yuv420p10le",
                      "-svtav1-params", "tune=0:film-grain=0"],
        # NVIDIA (GTX 10xx+ for HEVC, RTX 40xx+ for AV1)
        "hevc_nvenc": ["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(crf),
                       "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "p010le"],
        "av1_nvenc": ["-c:v", "av1_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(av1),
                      "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "p010le"],
        # Intel Quick Sync (6th gen+ for HEVC 10-bit, Arc / Core Ultra for AV1). ICQ quality is 1..51.
        "hevc_qsv": ["-c:v", "hevc_qsv", "-preset", "veryslow", "-global_quality", str(crf),
                     "-look_ahead_depth", "40", "-extbrc", "1", "-profile:v", "main10", "-pix_fmt", "p010le"],
        "av1_qsv": ["-c:v", "av1_qsv", "-preset", "veryslow", "-global_quality", str(crf),
                    "-look_ahead_depth", "40", "-extbrc", "1", "-pix_fmt", "p010le"],
        # AMD AMF (RX 5000+ for HEVC, RX 7000+ for AV1). QVBR quality level is 1..51.
        "hevc_amf": ["-c:v", "hevc_amf", "-usage", "transcoding", "-quality", "quality", "-rc", "qvbr",
                     "-qvbr_quality_level", str(crf), "-b:v", "20M", "-maxrate", "60M",
                     "-profile:v", "main10", "-pix_fmt", "p010le"],
        "av1_amf": ["-c:v", "av1_amf", "-usage", "transcoding", "-quality", "quality", "-rc", "qvbr",
                    "-qvbr_quality_level", str(crf), "-b:v", "20M", "-maxrate", "60M", "-pix_fmt", "p010le"],
        # Apple VideoToolbox (Apple Silicon; -q:v is 1..100, higher = better). Apple has no AV1 encoder.
        "hevc_videotoolbox": ["-c:v", "hevc_videotoolbox", "-q:v", str(max(1, min(100, 105 - 2 * crf))),
                              "-profile:v", "main10", "-pix_fmt", "p010le"],
    }[name]


ENCODERS = ["ffv1", "libx265", "libsvtav1", "hevc_nvenc", "av1_nvenc", "hevc_qsv", "av1_qsv",
            "hevc_amf", "av1_amf", "hevc_videotoolbox"]
# "auto" tries hardware in this order and falls back to software.
AUTO = {"auto": ["hevc_nvenc", "hevc_qsv", "hevc_amf", "hevc_videotoolbox", "libx265"],
        "auto-av1": ["av1_nvenc", "av1_qsv", "av1_amf", "libsvtav1"]}


def encoder_works(name):
    """ffmpeg lists hardware encoders whether or not the hardware is there, so try a tiny encode."""
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=24",
                            "-frames:v", "5", *encoder_args(name, 20), "-f", "null", "-"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def pick_encoder(choice):
    if choice not in AUTO:
        return choice
    for name in AUTO[choice]:
        if encoder_works(name):
            return name
    sys.exit(f"--encoder {choice}: no working encoder found (is ffmpeg on PATH?)")


def probe(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", path])
    s = json.loads(out)["streams"][0]
    return s["width"], s["height"], s["r_frame_rate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--denoise", type=float, default=0.5, help="0 keeps grain/noise, 1 removes the most")
    ap.add_argument("--height", type=int, default=1080, help="output height, e.g. 720, 1080, 1440 or 2160 for 4K (width keeps aspect)")
    ap.add_argument("--models", default=os.path.dirname(os.path.abspath(__file__)),
                    help="folder holding the two realesr-general .pth files (default model)")
    ap.add_argument("--model", default=None,
                    help="use this model file instead (.pth/.safetensors, any arch spandrel supports; "
                         "scale is detected). --denoise only applies to the default model")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (testing)")
    ap.add_argument("--vf", default="", help="ffmpeg prefilter to get to clean native SD, e.g. "
                    "crop=1438:1036:242:22,scale=720:540:flags=spline (skip if input is a prep.mkv)")
    ap.add_argument("--ss", default=None, help="start time in the source (test clips)")
    ap.add_argument("--t", default=None, help="duration (test clips)")
    ap.add_argument("--mux", default=None, help="copy audio + subtitles from this file (usually the input)")
    ap.add_argument("--encoder", default="ffv1", choices=ENCODERS + list(AUTO),
                    help="ffv1 = lossless intermediate; everything else = finished file. auto picks the "
                         "first working HEVC hardware encoder (NVIDIA, Intel, AMD, Apple), else libx265; "
                         "auto-av1 does the same for AV1, else libsvtav1")
    ap.add_argument("--crf", type=int, default=18, help="quality, lower = better (mapped per encoder)")
    ap.add_argument("--x265", default="", help="extra x265 params appended to the defaults, e.g. no-sao=1:aq-strength=1.2")
    ap.add_argument("--blend", type=float, default=0.0,
                    help="mix back this much of a plain bicubic upscale (0..1) to keep original texture")
    ap.add_argument("--grain", type=float, default=0.0,
                    help="add fine luma grain, strength in 8-bit code values (e.g. 2..4)")
    args = ap.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else \
                      "mps" if torch.backends.mps.is_available() else "cpu"
    half = args.device in ("cuda", "mps")
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = True
    if args.model:
        net, scale, dtype, label = load_custom_model(args.model, args.device, half)
    else:
        net = load_model(args.models, args.denoise, args.device, half).to(memory_format=torch.channels_last)
        scale, dtype = 4, torch.float16 if half else torch.float32
        label = f"realesr-general-x4v3, denoise={args.denoise}"
    args.encoder = pick_encoder(args.encoder)

    seek = (["-ss", args.ss] if args.ss else []) + (["-t", args.t] if args.t else [])
    vf = (args.vf + "," if args.vf else "") + "format=rgb48le"

    # Size after the prefilter: decode one frame as PPM and read its header.
    ppm = subprocess.check_output(["ffmpeg", "-v", "error", *seek, "-i", args.input, "-map", "0:v:0",
                                   "-vf", vf, "-frames:v", "1", "-c:v", "ppm", "-f", "image2pipe", "-"])
    w, h = map(int, ppm.split()[1:3])
    fps = probe(args.input)[2]
    # Expected frame count, only for the progress bar.
    num, den = map(int, fps.split("/"))
    dur = float(args.t) if args.t else float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", args.input])) \
        - (float(args.ss) if args.ss else 0)
    total = args.frames or max(1, round(dur * num / den))
    ow = round(w * args.height / h / 2) * 2
    oh = args.height
    if oh > h * scale:
        print(f"note: {oh} lines is more than this {scale}x model makes from {h} lines ({h * scale}); "
              f"the rest is a plain bicubic resize", file=sys.stderr)
    print(f"{w}x{h} -> {scale}x -> {ow}x{oh} on {args.device}, {label}, encoder {args.encoder}",
          file=sys.stderr)

    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", *seek, "-i", args.input, "-map", "0:v:0", "-vf", vf,
         "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"], stdout=subprocess.PIPE)
    vcodec = encoder_args(args.encoder, args.crf, args.x265)
    mux = ["-map", "0:v"]
    if args.mux:
        mux = [*seek, "-i", args.mux, "-map", "0:v", "-map", "1:a?", "-map", "1:s?", "-c:a", "copy", "-c:s", "copy"]
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le",
         "-s", f"{ow}x{oh}", "-r", fps, "-i", "-", *mux, *vcodec,
         "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", args.output],
        stdin=subprocess.PIPE)

    # Reader and writer threads keep the GPU busy while ffmpeg decodes/encodes.
    frame_bytes = w * h * 3 * 2
    inq, outq = queue.Queue(maxsize=8), queue.Queue(maxsize=8)

    def reader():
        n = 0
        while not (args.frames and n >= args.frames):
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            inq.put(np.frombuffer(buf, np.uint16).reshape(h, w, 3))
            n += 1
        inq.put(None)

    def writer():
        while (y := outq.get()) is not None:
            enc.stdin.write(y.tobytes())

    threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer)]
    for t in threads:
        t.start()

    n, t0 = 0, time.time()
    while (frame := inq.get()) is not None:
        x = torch.from_numpy(frame.astype(np.int32)).to(args.device, non_blocking=True)
        x = (x.permute(2, 0, 1).unsqueeze(0).float() / 65535.0).contiguous(memory_format=torch.channels_last)
        y = net(x.to(dtype)).float()
        y = F.interpolate(y, size=(oh, ow), mode="bicubic", antialias=True, align_corners=False)
        if args.blend:
            base = F.interpolate(x.float(), size=(oh, ow), mode="bicubic", align_corners=False)
            y = (1 - args.blend) * y + args.blend * base
        if args.grain:
            # Same noise on R, G and B so it reads as luma grain, not color speckle.
            y = y + torch.randn(1, 1, oh, ow, device=y.device) * (args.grain / 255.0)
        y = (y.clamp(0, 1) * 65535.0 + 0.5).squeeze(0).permute(1, 2, 0).to(torch.int32).cpu().numpy()
        outq.put(y.astype(np.uint16))
        n += 1
        if n % 25 == 0:
            el = time.time() - t0
            rate = n / el
            pct = min(n / total, 1.0)
            eta = max(total - n, 0) / rate
            bar = "#" * int(pct * 30) + "-" * (30 - int(pct * 30))
            print(f"\r[{bar}] {pct:6.1%}  {n}/{total} frames  {rate:5.1f} fps  "
                  f"elapsed {el // 60:.0f}:{el % 60:02.0f}  left {eta // 60:.0f}:{eta % 60:02.0f}   ",
                  end="", file=sys.stderr, flush=True)
    outq.put(None)
    threads[1].join()
    dec.kill()
    enc.stdin.close()
    enc.wait()
    el = time.time() - t0
    print(f"\ndone: {n} frames in {el // 60:.0f}:{el % 60:02.0f}", file=sys.stderr)


if __name__ == "__main__":
    main()
