"""Deadline-bounded subprocesses and locating this project's own commands."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT = Path(os.environ.get("MEDIA_DOWNLOADER_PROJECT") or Path(__file__).resolve().parents[2])


def remaining(deadline: float | None) -> float:
    """Seconds left before a Unix wall-clock ``deadline``; infinite when there is none."""
    return float("inf") if deadline is None else max(0.0, deadline - time.time())


def run(command, timeout=300, deadline: float | None = None):
    """Run ``command`` and return (stdout, stderr tail, exit code); 124 on timeout or a spent deadline.
    The whole process group is killed on timeout, so uv's children do not linger."""
    if remaining(deadline) < 1:
        return "", "collection deadline reached", 124
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=min(timeout, remaining(deadline)))
        return out, err[-4000:], p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        return out, "timeout: " + err[-2000:], 124


def _here() -> bool:
    return importlib.util.find_spec("yt_dlp") is not None


def ytdlp() -> list[str]:
    """yt-dlp from this interpreter when installed, else through uv in this project."""
    return [sys.executable, "-m", "yt_dlp"] if _here() else ["uv", "run", "--project", str(PROJECT), "yt-dlp"]


def media_download() -> list[str]:
    return [sys.executable, "-m", "media_downloader"] if _here() else \
        ["uv", "run", "--project", str(PROJECT), "media-download"]
