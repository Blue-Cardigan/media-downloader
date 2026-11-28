"""Post-download analysis of a local media file: speech transcription and video frames.

- `transcribe` sends 16 kHz mono chunks to Cloudflare Workers AI Whisper (`@cf/openai/whisper-large-v3-turbo`, the
  model Forest uses) and returns text plus per-word timestamps on the file's own clock. Credentials come from
  `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` (environment, or a dotenv file). Billing is per audio minute;
  `max_dollars` refuses a file whose estimate exceeds it before any request is sent.
- `extract_frames` writes JPEG frames with exact timestamps from one ffmpeg pass: every N seconds, at scene cuts, or
  at given times. An optional contact sheet tiles them for quick viewing.
- `analyse` (exported from the package) runs either or both and writes `<stem>.transcript.json` and `<stem>.frames/` beside the file.

Everything except the Whisper request runs locally with ffmpeg and ffprobe.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import wave

import requests

from .api import DownloadError

MODEL = "@cf/openai/whisper-large-v3-turbo"
DOLLARS_PER_MINUTE = 0.000513  # Workers AI list price for this model (Forest's study8 budget uses the same rate)
API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/" + MODEL
SAMPLE_RATE = 16000
_PTS = re.compile(r"pts_time:\s*([0-9.]+)")


def _run(args, timeout, what):
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    except FileNotFoundError:
        raise DownloadError("missing_dependency", f"{args[0]} is not on PATH") from None
    except subprocess.TimeoutExpired:
        raise DownloadError("timeout", f"{what} exceeded {timeout:g} s", retryable=True) from None
    if result.returncode:
        tail = (result.stderr or "").strip().splitlines()[-3:]
        raise DownloadError("analysis_failed", f"{what} failed: {' | '.join(tail)}")
    return result


def duration(path, timeout=60) -> float:
    out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
               timeout, "ffprobe").stdout.strip()
    try:
        value = float(out)
    except ValueError:
        raise DownloadError("analysis_failed", f"no duration for {path}") from None
    if not math.isfinite(value) or value < 0:
        raise DownloadError("analysis_failed", f"bad duration {out!r} for {path}")
    return value


# ---- credentials ----

def _dotenv(path) -> dict:
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def credentials(account_id=None, api_token=None, env_file=None) -> tuple[str, str]:
    """Explicit values, then the environment, then `env_file`. Never logged or returned in results."""
    file_values = _dotenv(env_file) if env_file else {}
    account = account_id or os.environ.get("CLOUDFLARE_ACCOUNT_ID") or file_values.get("CLOUDFLARE_ACCOUNT_ID")
    token = api_token or os.environ.get("CLOUDFLARE_API_TOKEN") or file_values.get("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        raise DownloadError("missing_credentials",
                            "transcription needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN (environment or --env-file)")
    return account, token


# ---- transcription ----

def _decode(media, directory, chunk_seconds, timeout):
    audio = Path(directory) / "audio.wav"
    _run(["ffmpeg", "-v", "error", "-y", "-i", str(media), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
          "-c:a", "pcm_s16le", str(audio)], timeout, "audio decode")
    chunks = []
    with wave.open(str(audio), "rb") as source:
        while data := source.readframes(int(chunk_seconds * SAMPLE_RATE)):
            path = Path(directory) / f"chunk-{len(chunks):04d}.wav"
            with wave.open(str(path), "wb") as out:
                out.setparams(source.getparams())
                out.writeframes(data)
            chunks.append((path, len(chunks) * chunk_seconds, len(data) / 2 / SAMPLE_RATE))
    return chunks


def _words(result, offset):
    """Per-word timings from either response shape (`words`, or `segments[].words`), shifted by the chunk offset."""
    source = result.get("words")
    if source is None:
        source = [w for s in result.get("segments") or [] for w in s.get("words") or []]
    words = []
    for w in source:
        text = w.get("word", w.get("w", w.get("text")))
        start, end = w.get("start"), w.get("end")
        if isinstance(text, str) and isinstance(start, (int, float)) and isinstance(end, (int, float)):
            words.append({"w": text.strip(), "start": round(start + offset, 3), "end": round(end + offset, 3)})
    return words


def _segments(result, offset):
    return [{"start": round(s["start"] + offset, 3), "end": round(s["end"] + offset, 3),
             "text": str(s.get("text", "")).strip()}
            for s in result.get("segments") or []
            if isinstance(s.get("start"), (int, float)) and isinstance(s.get("end"), (int, float))]


def _drop_repeats(words, segments, gap=1.0):
    """Whisper sometimes repeats a line just before a chunk cut. Drop a segment that repeats the previous segment's
    text and starts within `gap` seconds of its end, together with the words inside it."""
    keep, dropped = [], []
    for s in segments:
        prev = keep[-1] if keep else None
        if prev and s["text"] and s["text"].lower() == prev["text"].lower() and s["start"] - prev["end"] < gap:
            dropped.append(s)
            continue
        keep.append(s)
    words = [w for w in words if not any(d["start"] <= w["start"] < d["end"] for d in dropped)]
    return words, keep


def _request(session, url, token, body, timeout, attempts=3, sleep=time.sleep):
    for attempt in range(attempts):
        try:
            response = session.post(url, data=body, timeout=timeout, headers={
                "Authorization": "Bearer " + token, "Content-Type": "application/json"})
        except requests.RequestException:
            response = None
        if response is not None and response.status_code < 500 and response.status_code != 429:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            if response.ok and payload.get("success", True) is not False:
                return payload.get("result", payload)
            errors = payload.get("errors") or [{"message": f"HTTP {response.status_code}"}]
            message = "; ".join(str(e.get("message", e)) for e in errors)
            code = "access_denied" if response.status_code in (401, 403) else "transcription_failed"
            raise DownloadError(code, f"Whisper request refused: {message}")
        if attempt + 1 < attempts:
            sleep(2 ** attempt)
    raise DownloadError("transcription_failed", f"Whisper request failed after {attempts} attempts", retryable=True)


def transcribe(media, *, language=None, account_id=None, api_token=None, env_file=None, chunk_seconds=30,
               workers=4, max_dollars=1.0, timeout=600, session=None) -> dict:
    """Transcribe the speech in a local audio or video file. Returns {model, language, text, words, segments,
    audio_seconds, chunks, cost_usd_estimate}; word and segment times are seconds from the start of the file.
    Chunks are cut every `chunk_seconds`, so a word spoken across a cut may be split or dropped."""
    if not 1 <= chunk_seconds <= 30:
        raise DownloadError("invalid_argument", "chunk_seconds must be between 1 and 30")
    media = Path(media)
    if not media.is_file():
        raise DownloadError("invalid_argument", f"no such file: {media}")
    account, token = credentials(account_id, api_token, env_file)
    seconds = duration(media)
    cost = seconds / 60 * DOLLARS_PER_MINUTE
    if cost > max_dollars:
        raise DownloadError("budget_exceeded", f"estimated ${cost:.4f} exceeds max_dollars ${max_dollars:g}")
    session = session or requests.Session()
    url = API.format(account=account)
    with tempfile.TemporaryDirectory(prefix="media-analyse-") as directory:
        chunks = _decode(media, directory, chunk_seconds, timeout)

        def one(chunk):
            path, offset, _length = chunk
            body = {"audio": base64.b64encode(path.read_bytes()).decode("ascii"), "task": "transcribe"}
            if language:
                body["language"] = language
            return offset, _request(session, url, token, json.dumps(body), timeout)

        with ThreadPoolExecutor(max(1, min(workers, len(chunks) or 1))) as pool:
            results = list(pool.map(one, chunks))
    words = [w for offset, r in results for w in _words(r, offset)]
    segments = [s for offset, r in results for s in _segments(r, offset)]
    words, segments = _drop_repeats(words, segments)
    text = " ".join(s["text"] for s in segments if s["text"]) if segments else " ".join(
        str(r.get("text", "")).strip() for _, r in results if str(r.get("text", "")).strip())
    detected = next((r.get("transcription_info", {}).get("language") for _, r in results
                     if isinstance(r.get("transcription_info"), dict)), None)
    return {"model": MODEL, "language": language or detected, "text": text, "words": words, "segments": segments,
            "audio_seconds": round(seconds, 3), "chunks": len(results), "cost_usd_estimate": round(cost, 6)}


# ---- frames ----

def _select_filter(every, scene):
    if scene is not None:
        return f"select='gt(scene,{scene})'"
    return f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{every})'"


def extract_frames(media, out_dir, *, every=None, scene=None, times=None, max_side=1080, quality=3, sheet=False,
                   sheet_columns=6, sheet_rows=2, timeout=900) -> dict:
    """Write JPEG frames to `out_dir` and an index `frames.json` of {t, path}. Exactly one of `every` (seconds),
    `scene` (ffmpeg scene score threshold, e.g. 0.3; the first frame is always kept) or `times` (seconds) applies;
    with none given, one frame per second. `sheet=True` also tiles the frames into `sheet-NN.jpg` contact sheets."""
    if sum(x is not None for x in (every, scene, times)) > 1:
        raise DownloadError("invalid_argument", "give only one of every, scene and times")
    if every is None and scene is None and times is None:
        every = 1.0
    if every is not None and not every > 0:
        raise DownloadError("invalid_argument", "every must be positive")
    if scene is not None and not 0 < scene < 1:
        raise DownloadError("invalid_argument", "scene must be between 0 and 1")
    media, out = Path(media), Path(out_dir)
    if not media.is_file():
        raise DownloadError("invalid_argument", f"no such file: {media}")
    scale = f"scale=w={max_side}:h={max_side}:force_original_aspect_ratio=decrease"
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".frames-", dir=out.parent))  # same volume, so the publish is a rename
    try:
        frames = []
        if times is not None:
            for k, t in enumerate(sorted(float(x) for x in times)):
                path = staging / f"frame-{k + 1:04d}.jpg"
                _run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(media), "-frames:v", "1",
                      "-vf", scale, "-q:v", str(quality), str(path)], timeout, "frame extraction")
                if path.is_file() and path.stat().st_size:
                    frames.append({"t": round(t, 3), "path": path.name})
        else:
            select = _select_filter(every, scene)
            if scene is not None:  # keep the opening frame too
                select = select.replace("select='", "select='eq(n,0)+")
            result = _run(["ffmpeg", "-v", "info", "-y", "-i", str(media), "-an", "-vf",
                           f"{select},{scale},showinfo", "-fps_mode", "vfr", "-q:v", str(quality),
                           str(staging / "frame-%04d.jpg")], timeout, "frame extraction")
            stamps = [float(m.group(1)) for line in result.stderr.splitlines()
                      if "showinfo" in line and (m := _PTS.search(line))]
            files = sorted(staging.glob("frame-*.jpg"))
            if len(stamps) != len(files):
                raise DownloadError("analysis_failed", f"{len(files)} frames but {len(stamps)} timestamps")
            frames = [{"t": round(t, 3), "path": f.name} for t, f in zip(stamps, files)]
        sheets = []
        if sheet and frames:
            per = sheet_columns * sheet_rows
            _run(["ffmpeg", "-v", "error", "-y", "-framerate", "1", "-i", str(staging / "frame-%04d.jpg"),
                  "-vf", f"scale=360:-2,tile={sheet_columns}x{sheet_rows}", "-q:v", "4",
                  str(staging / "sheet-%02d.jpg")], timeout, "contact sheet")
            sheets = [{"path": p.name, "first_t": frames[k * per]["t"]}
                      for k, p in enumerate(sorted(staging.glob("sheet-*.jpg")))]
        index = {"source": str(media.resolve()), "mode": "times" if times is not None else
                 "scene" if scene is not None else "every", "every": every, "scene": scene,
                 "frames": frames, "sheets": sheets}
        (staging / "frames.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
        if out.exists():
            shutil.rmtree(out)
        staging.rename(out)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    index["dir"] = str(out.resolve())
    return index


# ---- both ----

def analyse(media, *, transcribe_speech=False, frames=False, out_dir=None, frame_options=None,
            transcribe_options=None) -> dict:
    """Run the requested analyses on one file; outputs go beside it (or in `out_dir`) as `<stem>.transcript.json`
    and `<stem>.frames/`. Returns {"transcript": {...path, summary}, "frames": {...}} for what ran."""
    media = Path(media)
    base = Path(out_dir) if out_dir else media.parent
    stem = media.name.rsplit(".", 1)[0]
    result = {}
    if transcribe_speech:
        transcript = transcribe(media, **(transcribe_options or {}))
        path = base / f"{stem}.transcript.json"
        base.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(transcript, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        result["transcript"] = {"path": str(path.resolve()), "words": len(transcript["words"]),
                                "text": transcript["text"], "cost_usd_estimate": transcript["cost_usd_estimate"]}
    if frames:
        index = extract_frames(media, base / f"{stem}.frames", **(frame_options or {}))
        result["frames"] = {"dir": index["dir"], "count": len(index["frames"]), "sheets": len(index["sheets"])}
    return result
