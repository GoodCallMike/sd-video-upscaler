#!/usr/bin/env python3
"""
SD-to-HD AI upscale (1080p by default) with the "F" settings (natural detail, light grain,
dark-scene safe). Works the same on Windows, macOS and Linux.

  python convert.py "D:/TV/episode.mkv"
  python convert.py "~/TV/Season 2"                 # every .mkv in the folder
  python convert.py episode.mkv --test              # 10 second test clip at 15:00
  ... --encoder auto                                # GPU encoder (NVIDIA / Intel / AMD / Apple) if there is one, else libx265
  ... --resolution 4K                               # 720, 1080 (default), 1440 or 4K; width follows the picture's shape
  ... --model ~/models/4x-Foo.pth                   # any upscaling model spandrel can load, instead of realesr-general

Output goes to an "Upscaled" folder next to the folder holding this script (or --out-dir),
named <original>.AI-Upscale.mkv. The black bars are detected per file. The original is never modified.

Run it with the Python that has PyTorch installed (your venv); it runs esrgan_upscale.py with that same Python.
"""
import argparse, collections, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RESOLUTIONS = ["720", "1080", "1440", "2160", "4K"]
ENCODERS = ["auto", "auto-av1", "libx265", "libsvtav1", "hevc_nvenc", "av1_nvenc", "hevc_qsv", "av1_qsv",
            "hevc_amf", "av1_amf", "hevc_videotoolbox"]
# Tuned "F" settings: keep texture, light bicubic blend, x265 tweaks that hold up in dark scenes.
X265 = "no-sao=1:aq-strength=1.3:psy-rdoq=2:deblock=-2,-2"


def run(cmd, what):
    if subprocess.run(cmd).returncode:
        sys.exit(f"{what} failed")


def duration(src):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "csv=p=0", src], text=True)
    return float(out.strip() or 0)


def detect_crop(src):
    """Most common crop over a minute from a third of the way into the file."""
    at = max(0, int(duration(src) // 3))
    r = subprocess.run(["ffmpeg", "-hide_banner", "-ss", str(at), "-i", src, "-t", "60",
                        "-vf", "format=yuv420p,cropdetect=limit=0.1:round=2", "-an", "-sn", "-f", "null", "-"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    crops = re.findall(r"crop=(\d+:\d+:\d+:\d+)", r.stderr)
    if crops:
        return collections.Counter(crops).most_common(1)[0][0]
    # No bars found (or a very short file): use the whole frame.
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "stream=width,height", "-of", "csv=p=0", src], text=True)
    w, h = out.strip().split(",")[:2]
    return f"{w}:{h}:0:0"


def has_audio(src):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a",
                                   "-show_entries", "stream=index", "-of", "csv=p=0", src], text=True)
    return bool(out.strip())


def convert_one(src, args, height):
    os.makedirs(args.out_dir, exist_ok=True)
    tag = "" if height == 1080 else "." + args.resolution + ("" if args.resolution == "4K" else "p")
    name = os.path.splitext(os.path.basename(src))[0] + (".TEST" if args.test else "") + tag + ".AI-Upscale.mkv"
    dst = os.path.join(args.out_dir, name)
    tmp = dst + ".tmp.mkv"

    print("[1/3] Finding black bars...", flush=True)
    crop = detect_crop(src)
    cw, ch = map(int, crop.split(":")[:2])
    # Feed the AI a 720-line picture with the source's own shape (960x720 for 4:3).
    # Crops a few pixels off true 4:3 (common with stretched SD) snap to exactly 960x720 -> 1440x1080 (2880x2160 at 4K).
    ratio = cw / ch
    w = 960 if 1.27 < ratio < 1.40 else round(720 * ratio / 2) * 2
    vf = f"crop={crop},scale={w}:720:flags=spline,setsar=1"
    print(f"      crop {crop}, output {dst}", flush=True)
    print("[2/3] Upscaling and encoding...", flush=True)

    extra = ["--ss", "900", "--t", "10"] if args.test else []
    if args.model:
        extra += ["--model", os.path.abspath(os.path.expanduser(args.model))]
    run([sys.executable, os.path.join(HERE, "esrgan_upscale.py"), src, tmp, "--vf", vf, "--mux", src,
         "--encoder", args.encoder, "--crf", str(args.crf), "--height", str(height),
         "--denoise", "0", "--blend", "0.25", "--grain", str(args.grain), "--x265", X265,
         "--models", HERE, *extra], f"upscale of {src}")

    if has_audio(tmp):
        print("[3/3] Adding AAC audio track...", flush=True)
        # AAC as the default track (plays everywhere), original audio kept as track 2.
        run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-map", "0:v", "-map", "0:a:0", "-map", "0:a:0", "-map", "0:s?",
             "-c:v", "copy", "-c:s", "copy", "-c:a:0", "aac", "-b:a:0", "256k", "-c:a:1", "copy",
             "-metadata:s:a:0", "title=AAC Stereo", "-metadata:s:a:1", "title=Original audio",
             "-disposition:a:0", "default", "-disposition:a:1", "0", dst], f"audio remux of {src}")
        os.remove(tmp)
    else:
        print("[3/3] No audio track, skipping AAC.", flush=True)
        os.replace(tmp, dst)
    print(f"Finished: {name} ({os.path.getsize(dst) / 2**20:,.0f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="SD-to-HD AI upscale of one video or every .mkv in a folder.")
    ap.add_argument("input", help="a video file, or a folder (every .mkv in it)")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(HERE), "Upscaled"),
                    help="where finished files go (default: an Upscaled folder next to this script's folder)")
    ap.add_argument("--crf", type=int, default=20, help="quality, lower = better and bigger (16..22 useful)")
    ap.add_argument("--resolution", type=str.upper, choices=RESOLUTIONS, default="1080",
                    help="output height: 720, 1080, 1440 or 4K (2160); width follows the picture's shape")
    ap.add_argument("--encoder", choices=ENCODERS, default="libx265",
                    help="auto = your GPU's HEVC encoder if it has one, else libx265 (see README)")
    ap.add_argument("--model", default="", help="path to any upscaling model spandrel can load")
    ap.add_argument("--grain", type=float, default=1, help="fine film grain added back; 0 = off, 2..4 = heavy")
    ap.add_argument("--test", action="store_true", help="encode only 10 seconds starting at 15:00")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} is not on PATH (see Requirements in the README)")
    if not args.model:
        missing = [f for f in ("realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth")
                   if not os.path.isfile(os.path.join(HERE, f))]
        if missing:
            sys.exit(f"missing {', '.join(missing)} next to {os.path.basename(__file__)} "
                     f"(download links are in the README)")
    elif not os.path.isfile(os.path.expanduser(args.model)):
        sys.exit(f"--model {args.model}: file not found")

    src = os.path.abspath(os.path.expanduser(args.input))
    args.out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    height = 2160 if args.resolution == "4K" else int(args.resolution)
    if os.path.isdir(src):
        files = sorted(os.path.join(src, f) for f in os.listdir(src)
                       if f.lower().endswith(".mkv") and not f.lower().endswith((".ai-upscale.mkv", ".tmp.mkv")))
        if not files:
            sys.exit(f"no .mkv files in {src}")
    elif os.path.isfile(src):
        files = [src]
    else:
        sys.exit(f"{args.input}: no such file or folder")

    start = time.time()
    for i, f in enumerate(files, 1):
        print(f"\n=== File {i} of {len(files)}: {os.path.basename(f)}", flush=True)
        convert_one(f, args, height)
    el = int(time.time() - start)
    print(f"\nAll done: {len(files)} file(s) in {el // 3600:02d}:{el % 3600 // 60:02d}:{el % 60:02d}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
