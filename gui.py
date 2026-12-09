#!/usr/bin/env python3
"""
Optional point-and-click front end for convert.py. Opens a page in your browser where you pick a file
or folder, the resolution, encoder and model, and watch the progress. It runs convert.py underneath,
so the results are exactly the same as on the command line.

  pip install gradio
  python gui.py                 # opens http://127.0.0.1:7860 in your browser

It only listens on this computer (127.0.0.1), not on your network.
"""
import os, re, signal, subprocess, sys

try:
    import gradio as gr
except ImportError:
    sys.exit("The GUI needs Gradio: pip install gradio (see README)")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from convert import ENCODERS, RESOLUTIONS  # noqa: E402  (same choices as the command line)

BUILTIN = "realesr-general (built-in)"
DEFAULT_OUT = os.path.join(os.path.dirname(HERE), "Upscaled")
MODEL_EXT = (".pth", ".pt", ".ckpt", ".safetensors")
PROGRESS = re.compile(r"\]\s+([\d.]+)%\s+(\d+)/(\d+) frames\s+([\d.]+) fps.*left (\d+:\d+)")
FILE = re.compile(r"=== File (\d+) of (\d+): (.*)")


def model_choices():
    """The built-in model plus any other model files sitting next to the scripts."""
    found = sorted(f for f in os.listdir(HERE) if f.lower().endswith(MODEL_EXT)
                   and not f.startswith("realesr-general"))
    return [BUILTIN] + found


def stop(proc):
    """Stop convert.py and everything it started (the upscaler and ffmpeg)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        os.killpg(proc.pid, signal.SIGTERM)
    proc.wait()


def upscale(src, out_dir, resolution, encoder, model, crf, grain, test, progress=gr.Progress()):
    src = (src or "").strip().strip('"')
    if not src:
        raise gr.Error("Pick a video file or a folder first.")
    if not os.path.exists(os.path.expanduser(src)):
        raise gr.Error(f"Not found: {src}")
    cmd = [sys.executable, "-u", os.path.join(HERE, "convert.py"), src,
           "--resolution", resolution, "--encoder", encoder, "--crf", str(int(crf)), "--grain", str(grain)]
    if out_dir and out_dir.strip():
        cmd += ["--out-dir", out_dir.strip().strip('"')]
    if model and model != BUILTIN:
        cmd += ["--model", model if os.path.isabs(os.path.expanduser(model)) else os.path.join(HERE, model)]
    if test:
        cmd.append("--test")

    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"}, **kw)
    log, line, status = [], b"", "Starting..."
    file_i, file_n = 1, 1
    progress(0, desc=status)
    try:
        # Read in small chunks: the upscaler redraws its progress bar with \r, not \n.
        while chunk := proc.stdout.read1(4096):
            pieces = re.split(rb"[\r\n]", line + chunk)
            line = pieces.pop()
            for raw in pieces:
                text = raw.decode("utf-8", "replace").rstrip()
                if not text:
                    continue
                if m := PROGRESS.search(text):
                    pct = float(m.group(1)) / 100
                    status = (f"File {file_i} of {file_n}: {pct:.1%}, {m.group(2)}/{m.group(3)} frames, "
                              f"{m.group(4)} fps, {m.group(5)} left")
                    progress((file_i - 1 + pct) / file_n, desc=status)
                    continue
                if m := FILE.search(text):
                    file_i, file_n = int(m.group(1)), int(m.group(2))
                    status = f"File {file_i} of {file_n}: {m.group(3)}"
                    progress((file_i - 1) / file_n, desc=status)
                log.append(text)
            yield status, "\n".join(log[-300:])
        proc.wait()
    finally:
        stop(proc)  # also runs when the Stop button cancels this generator
    if line:
        log.append(line.decode("utf-8", "replace").rstrip())
    if proc.returncode:
        yield f"Failed (exit code {proc.returncode}). See the log below.", "\n".join(log[-300:])
    else:
        yield "Done. " + (log[-1] if log else ""), "\n".join(log[-300:])


def build():
    with gr.Blocks(title="SD to HD AI upscaler") as app:
        gr.Markdown("# SD to HD AI upscaler\nPaste the path of a video, or of a folder to do every `.mkv` in it. "
                    "Start with **Test clip** to check the look before a full run.")
        with gr.Row():
            src = gr.Textbox(label="Video file or folder", placeholder="e.g. D:\\TV\\episode.mkv or ~/TV/Season 2",
                             scale=3)
            out_dir = gr.Textbox(label="Output folder", value=DEFAULT_OUT, scale=2)
        with gr.Accordion("Browse for the video", open=False):
            browser = gr.FileExplorer(root_dir=os.path.expanduser("~"), file_count="single",
                                      ignore_glob="**/.*", label="Your home folder")
            browser.change(lambda p: p or gr.skip(), browser, src)
        with gr.Row():
            resolution = gr.Dropdown(RESOLUTIONS, value="1080", label="Resolution (height)")
            encoder = gr.Dropdown(ENCODERS, value="libx265", label="Encoder",
                                  info="auto = your GPU's encoder if it has one")
            model = gr.Dropdown(model_choices(), value=BUILTIN, label="Model", allow_custom_value=True,
                                info="Or type the path to any model spandrel can load")
        with gr.Row():
            crf = gr.Slider(12, 30, value=20, step=1, label="Quality (CRF, lower = better and bigger)")
            grain = gr.Slider(0, 4, value=1, step=0.5, label="Film grain")
            test = gr.Checkbox(value=True, label="Test clip (10 seconds from 15:00)")
        with gr.Row():
            go = gr.Button("Upscale", variant="primary")
            halt = gr.Button("Stop", variant="stop")
        status = gr.Textbox(label="Status", interactive=False)
        log = gr.Textbox(label="Log", lines=14, max_lines=14, interactive=False, autoscroll=True)
        run = go.click(upscale, [src, out_dir, resolution, encoder, model, crf, grain, test], [status, log])
        halt.click(None, cancels=[run])
    return app


if __name__ == "__main__":
    build().queue().launch(server_name="127.0.0.1", inbrowser=True)
