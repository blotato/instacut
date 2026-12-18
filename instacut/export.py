"""Render the kept ranges into a new video file with ffmpeg.

This is the only step that re-encodes. Each kept range is opened as its own
seeked input (`-ss start -t length -i file`), so ffmpeg never decodes the parts
we throw away; the concat filter joins them and Apple's hardware encoder
(VideoToolbox) writes the result.
"""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable

import av


def find_ffmpeg() -> str:
    path = shutil.which("ffmpeg") or next(
        (p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg") if shutil.which(p)), None)
    if not path:
        raise RuntimeError("ffmpeg not found. Install it with: brew install ffmpeg")
    return path


def _video_bitrate(path: str) -> int:
    with av.open(path) as c:
        v = c.streams.video[0]
        rate = v.bit_rate or (c.bit_rate or 0)
    return max(int(rate * 1.15), 2_000_000)   # a little headroom over the source


def build_command(src: str, dst: str, keep: list[tuple[float, float]], gain_db: float = 0.0) -> list[str]:
    cmd = [find_ffmpeg(), "-y", "-v", "error", "-nostats", "-progress", "pipe:1"]
    for s, e in keep:
        cmd += ["-ss", f"{s:.3f}", "-t", f"{e - s:.3f}", "-i", src]
    pads = "".join(f"[{i}:v:0][{i}:a:0]" for i in range(len(keep)))
    # Normalise: one fixed gain (measured in core.loudness_gain), then a limiter
    # at -1 dBFS so the loudest peaks can't clip.
    audio = f"volume={gain_db:.2f}dB,alimiter=limit=0.891:level=0" if gain_db else "anull"
    cmd += [
        "-filter_complex", f"{pads}concat=n={len(keep)}:v=1:a=1[v][a0];[a0]{audio}[a]",
        "-map", "[v]", "-map", "[a]",
        "-c:v", "h264_videotoolbox", "-b:v", str(_video_bitrate(src)), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        dst,
    ]
    return cmd


def export(src: str, dst: str, keep: list[tuple[float, float]], gain_db: float = 0.0,
           on_progress: Callable[[float], None] = lambda _: None) -> None:
    """Write `keep` ranges of `src` to `dst`. Calls on_progress(0..1) as it goes."""
    if not keep:
        raise ValueError("Nothing to export: every part of the video is cut.")
    total = sum(e - s for s, e in keep)
    proc = subprocess.Popen(build_command(src, dst, keep, gain_db), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith("out_time_us="):
            try:
                on_progress(min(1.0, int(line.split("=")[1]) / 1e6 / total))
            except ValueError:
                pass
    err = proc.stderr.read() if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(err.strip().splitlines()[-1] if err.strip() else "ffmpeg failed")
    on_progress(1.0)
