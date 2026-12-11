#!/usr/bin/env python3
"""fix-repeats: replace repeated (duplicated) frames in a video with RIFE-interpolated frames.

Some AI video generators deliver files labelled 24 fps where about 1 frame in 4 is a copy of the
frame before it, so motion really runs at ~18 fps and stutters. This tool finds those repeats,
replaces each one with a frame interpolated by RIFE between its real neighbours, and re-encodes
the video with the original audio. Frame count, length and audio sync are unchanged.

Needs: Python 3.8+, ffmpeg and ffprobe on PATH, and rife-ncnn-vulkan
(https://github.com/nihui/rife-ncnn-vulkan/releases). No Python packages.

    python3 fix_repeats.py input.mp4 output.mp4 --rife ~/tools/rife-ncnn-vulkan-20221029-macos
    python3 fix_repeats.py input.mp4 --dry-run          # only report what would be filled
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter

__version__ = "0.1.0"

# Defaults, tuned on 720p AI-generated footage. Units: mean absolute luma difference (0-255 scale)
# between consecutive full-resolution frames.
REPEAT = 0.4  # a frame this close to the previous one is a repeat
MOTION = 1.0  # the frames on both sides of a run must move at least this much (else it is a still shot)
MAX_HOLD = 3  # runs longer than this are deliberate holds, not repeats
CUT = 0.1  # colour-histogram distance (0-1) above which two frames are treated as a cut

HIST_W, HIST_H = 96, 54  # cut detection works on small frames


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode != 0:
        err = r.stderr.decode(errors="replace") if isinstance(r.stderr, bytes) else r.stderr
        sys.exit(f"command failed: {' '.join(cmd[:3])} ...\n{err[-1500:]}")
    return r


# ---------------------------------------------------------------- measuring the video


def probe(path):
    """Frame rate (as ffmpeg's rational string), frame count and whether there is audio."""
    out = run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
               "stream=codec_type,r_frame_rate,nb_read_frames", "-of", "json", path], text=True).stdout
    streams = json.loads(out).get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video:
        sys.exit(f"no video stream in {path}")
    return {
        "fps": video["r_frame_rate"],
        "frames": int(video.get("nb_read_frames", 0)),
        "audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def luma_diffs(path):
    """d[k] = mean |luma(k) - luma(k-1)| at full resolution, on a 0-255 scale; d[0] = None.

    Luma is converted to full range first, so the thresholds mean the same for limited-range
    (most MP4s) and full-range sources.
    """
    out = run(["ffmpeg", "-v", "error", "-i", path, "-vf",
               "scale=out_range=full,format=gray,"
               "tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
               "-f", "null", "-"], text=True).stdout
    return [None] + [float(v) for v in re.findall(r"YAVG=([0-9.]+)", out)]


def hist_diffs(path):
    """h[k] = colour-histogram distance (0-1) between frames k-1 and k; h[0] = 0.

    Histograms barely change with motion, so the doubled jump after a repeated frame does not look
    like a cut, while a real cut changes the colours of the whole frame.
    """
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={HIST_W}:{HIST_H}:flags=area",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
    size = HIST_W * HIST_H * 3
    pixels = HIST_W * HIST_H
    hists = []
    for i in range(len(raw) // size):
        f = raw[i * size:(i + 1) * size]
        h = [0] * 48
        for c in range(3):  # 16 bins per channel
            for v in f[c::3]:
                h[c * 16 + (v >> 4)] += 1
        hists.append(h)
    return [0.0] + [sum(abs(a - b) for a, b in zip(hists[k - 1], hists[k])) / (6 * pixels)
                    for k in range(1, len(hists))]


# ---------------------------------------------------------------- planning


def parse_ranges(text):
    """'10-20,35,40-41' -> set of frame numbers (inclusive ranges)."""
    frames = set()
    for part in filter(None, (p.strip() for p in (text or "").split(","))):
        a, _, b = part.partition("-")
        frames.update(range(int(a), int(b or a) + 1))
    return frames


def plan_fills(d, h, repeat=REPEAT, motion=MOTION, max_hold=MAX_HOLD, cut=CUT, cuts=None, skip=frozenset()):
    """Decide which frames to replace and between which real frames to interpolate them.

    d, h: per-frame luma and histogram differences (index 0 unused).
    cuts: explicit list of cut frames (a cut frame is the first frame of a new shot); if None they
    are detected from h. Returns a dict with the cuts, the fills and the skipped runs with reasons.
    """
    n = len(d)
    if cuts is None:
        cuts = [k for k in range(1, n) if h[k] > cut]
    cutset = set(cuts)
    fills, skipped = [], []
    k = 1
    while k < n:
        if d[k] < repeat and k not in cutset:
            s = k
            while k + 1 < n and d[k + 1] < repeat and (k + 1) not in cutset:
                k += 1
            e = k  # repeated frames s..e
            a, b = s - 1, e + 1  # real frames on either side
            why = None
            if b >= n:
                why = "end of video"
            elif any(c in cutset for c in range(s, b + 1)):
                why = "next to a cut"
            elif skip & set(range(s, e + 1)):
                why = "in a skipped range"
            elif (d[a] if a >= 1 else 0) < motion or d[b] < motion:
                why = "still shot"
            elif e - s + 1 > max_hold:
                why = "long hold"
            if why:
                skipped.append({"frames": [s, e], "why": why})
            else:
                L = e - s + 1
                for i, f in enumerate(range(s, e + 1), 1):
                    fills.append({"frame": f, "a": a, "b": b, "t": round(i / (L + 1), 4)})
        k += 1
    return {"frames": n, "cuts": cuts, "fills": fills, "skipped": skipped}


# ---------------------------------------------------------------- doing it


def find_rife(arg):
    """Return (binary, folder) for rife-ncnn-vulkan from --rife, $RIFE_NCNN_VULKAN or PATH."""
    cand = arg or os.environ.get("RIFE_NCNN_VULKAN") or shutil.which("rife-ncnn-vulkan")
    if not cand:
        sys.exit("rife-ncnn-vulkan not found: pass --rife <folder or binary> or set RIFE_NCNN_VULKAN.\n"
                 "Download: https://github.com/nihui/rife-ncnn-vulkan/releases")
    cand = os.path.expanduser(cand)
    binary = os.path.join(cand, "rife-ncnn-vulkan") if os.path.isdir(cand) else cand
    if not os.path.isfile(binary):
        sys.exit(f"rife-ncnn-vulkan binary not found at {binary}")
    return binary, os.path.dirname(os.path.abspath(binary))


def extract(path, folder):
    run(["ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough", "-start_number", "0",
         os.path.join(folder, "%06d.png")])
    return len([f for f in os.listdir(folder) if f.endswith(".png")])


def interpolate(plan, base, out, binary, model, gpu):
    name = lambda i: os.path.join(base, f"{i:06d}.png")
    t0 = time.time()
    total = len(plan["fills"])
    for n, x in enumerate(plan["fills"], 1):
        cmd = [binary, "-0", name(x["a"]), "-1", name(x["b"]), "-o", os.path.join(out, f"{x['frame']:06d}.png"),
               "-m", model, "-s", str(x["t"])]
        if gpu is not None:
            cmd += ["-g", str(gpu)]
        run(cmd)
        if n % 25 == 0 or n == total:
            log(f"  {n}/{total} frames interpolated ({time.time() - t0:.0f}s)")
    return time.time() - t0


def encode(frames, fps, src, has_audio, output, crf, preset):
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", fps, "-start_number", "0",
           "-i", os.path.join(frames, "%06d.png")]
    if has_audio:
        cmd += ["-i", src, "-map", "0:v:0", "-map", "1:a", "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p"]
    if output.lower().endswith((".mp4", ".mov", ".m4v")):
        cmd += ["-movflags", "+faststart"]
    run(cmd + [output])


# ---------------------------------------------------------------- command line


def main(argv=None):
    p = argparse.ArgumentParser(prog="fix-repeats", description=__doc__.split("\n\n")[0])
    p.add_argument("input", help="video to fix")
    p.add_argument("output", nargs="?", help="where to write the fixed video (not needed with --dry-run)")
    p.add_argument("--rife", help="rife-ncnn-vulkan folder or binary (else $RIFE_NCNN_VULKAN or PATH)")
    p.add_argument("--model", default="rife-v4.6", help="model folder name or path (default: rife-v4.6)")
    p.add_argument("--gpu", type=int, help="GPU id passed to rife-ncnn-vulkan (-g)")
    p.add_argument("--repeat-threshold", type=float, default=REPEAT, help=f"luma difference below which a frame is a repeat (default {REPEAT})")
    p.add_argument("--motion-threshold", type=float, default=MOTION, help=f"motion needed on both sides of a run (default {MOTION})")
    p.add_argument("--max-hold", type=int, default=MAX_HOLD, help=f"longest run of repeats to fill (default {MAX_HOLD})")
    p.add_argument("--cut-threshold", type=float, default=CUT, help=f"histogram distance treated as a cut (default {CUT})")
    p.add_argument("--cuts", help="your own cut list instead of detection, e.g. '47,101,149' (first frame of each new shot)")
    p.add_argument("--skip", help="frame ranges to leave alone, e.g. '231-281,900-950'")
    p.add_argument("--crf", type=int, default=15, help="x264 quality of the output (default 15)")
    p.add_argument("--preset", default="slow", help="x264 preset (default slow)")
    p.add_argument("--plan", help="also write the plan (cuts, fills, skips) to this JSON file")
    p.add_argument("--dry-run", action="store_true", help="only detect and report; do not interpolate or encode")
    p.add_argument("--keep-frames", help="keep the extracted and fixed PNG frames in this folder")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    a = p.parse_args(argv)

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found on PATH")
    if not a.dry_run and not a.output:
        p.error("output is required unless --dry-run is given")
    if a.output and os.path.abspath(a.output) == os.path.abspath(a.input):
        p.error("output must be a different file from input")

    info = probe(a.input)
    log(f"{a.input}: {info['frames']} frames at {info['fps']} fps, audio: {'yes' if info['audio'] else 'no'}")
    log("measuring frame differences ...")
    d = luma_diffs(a.input)
    h = hist_diffs(a.input)
    if not (len(d) == len(h) == info["frames"]):
        sys.exit(f"frame counts disagree (probe {info['frames']}, luma {len(d)}, histogram {len(h)}); "
                 "is the input variable frame rate?")

    cuts = [int(c) for c in a.cuts.split(",") if c.strip()] if a.cuts else None
    plan = plan_fills(d, h, a.repeat_threshold, a.motion_threshold, a.max_hold, a.cut_threshold,
                      cuts, frozenset(parse_ranges(a.skip)))
    repeats = sum(1 for k in range(1, len(d)) if d[k] < a.repeat_threshold)
    log(f"repeated frames: {repeats} of {len(d)}  |  cuts: {len(plan['cuts'])}  |  to fill: {len(plan['fills'])}")
    if plan["skipped"]:
        log("left alone: " + ", ".join(f"{n} {w}" for w, n in Counter(s["why"] for s in plan["skipped"]).most_common()))
    if a.plan:
        with open(a.plan, "w") as f:
            json.dump(plan, f, indent=1)
        log(f"plan written to {a.plan}")
    if a.dry_run:
        return 0
    if not plan["fills"]:
        log("nothing to fill; copying the input unchanged")
        shutil.copyfile(a.input, a.output)
        return 0

    binary, rife_dir = find_rife(a.rife)
    model = a.model if os.path.isdir(a.model) else os.path.join(rife_dir, a.model)
    if not os.path.isdir(model):
        sys.exit(f"model folder not found: {model}")

    work = a.keep_frames or tempfile.mkdtemp(prefix="fix-repeats-")
    base, out = os.path.join(work, "original"), os.path.join(work, "fixed")
    os.makedirs(base, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    try:
        log("extracting frames ...")
        if extract(a.input, base) != info["frames"]:
            sys.exit("extracted frame count does not match the probe; is the input variable frame rate?")
        for f in os.listdir(base):
            shutil.copy2(os.path.join(base, f), os.path.join(out, f))
        log(f"interpolating with {os.path.basename(model)} ...")
        secs = interpolate(plan, base, out, binary, model, a.gpu)
        log("encoding ...")
        encode(out, info["fps"], a.input, info["audio"], a.output, a.crf, a.preset)
    finally:
        if not a.keep_frames:
            shutil.rmtree(work, ignore_errors=True)
    log(f"done: {len(plan['fills'])} frames replaced in {secs:.0f}s -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
