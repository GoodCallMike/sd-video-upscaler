#!/usr/bin/env python3
"""
Real-ESRGAN "general v3" video upscaler driven through ffmpeg pipes.

Runs on NVIDIA (CUDA), Apple Silicon (MPS) or CPU with only PyTorch + numpy.
Uses realesr-general-x4v3, the live-action model from the Real-ESRGAN authors,
blended with its "wdn" (weak-denoise) twin so you can dial how much noise and
compression mush gets scrubbed:  --denoise 0 = keep grain, 1 = scrub hard.

Decodes the source with ffmpeg (optionally cropping/resizing it back to native SD
with --vf), upscales 4x, downsizes to --height (default 1080) on the GPU, and pipes
straight into the final encoder, copying audio and subtitles. One pass, no temp files.

  pip install torch numpy   (RTX 50xx: needs a CUDA 12.8+ build, see README)
  python esrgan_upscale.py in.mkv out.mkv --vf "crop=1438:1036:242:22,scale=720:540:flags=spline" \
      --mux in.mkv --encoder libx265 --denoise 0.5 [--ss 900 --t 10]
  python esrgan_upscale.py prep.mkv upscaled.mkv          # lossless, for 04_encode_mux.sh

Model files (download once, next to this script or pass --models):
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth
"""
import argparse, json, os, queue, subprocess, sys, threading, time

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
    ap.add_argument("--height", type=int, default=1080, help="output height after the 4x model (width keeps aspect)")
    ap.add_argument("--models", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (testing)")
    ap.add_argument("--vf", default="", help="ffmpeg prefilter to get to clean native SD, e.g. "
                    "crop=1438:1036:242:22,scale=720:540:flags=spline (skip if input is a prep.mkv)")
    ap.add_argument("--ss", default=None, help="start time in the source (test clips)")
    ap.add_argument("--t", default=None, help="duration (test clips)")
    ap.add_argument("--mux", default=None, help="copy audio + subtitles from this file (usually the input)")
    ap.add_argument("--encoder", default="ffv1", choices=["ffv1", "libx265", "hevc_nvenc"],
                    help="ffv1 = lossless intermediate; libx265/hevc_nvenc = finished file")
    ap.add_argument("--crf", type=int, default=18)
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
    net = load_model(args.models, args.denoise, args.device, half)
    net = net.to(memory_format=torch.channels_last)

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
    print(f"{w}x{h} -> 4x -> {ow}x{oh} on {args.device}, denoise={args.denoise}", file=sys.stderr)

    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", *seek, "-i", args.input, "-map", "0:v:0", "-vf", vf,
         "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"], stdout=subprocess.PIPE)
    vcodec = {
        "ffv1": ["-c:v", "ffv1", "-level", "3", "-slices", "16", "-pix_fmt", "yuv444p10le"],
        "libx265": ["-c:v", "libx265", "-preset", "slow", "-crf", str(args.crf), "-pix_fmt", "yuv420p10le",
                    "-x265-params", "aq-mode=3:psy-rd=1.5:deblock=-1,-1" + (":" + args.x265 if args.x265 else "")],
        "hevc_nvenc": ["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(args.crf),
                       "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "p010le"],
    }[args.encoder]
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
        x = x.half() if half else x
        y = net(x).float()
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
