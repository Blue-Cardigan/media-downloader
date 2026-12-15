"""Screen-recording and asset analysis for post building.

``analyse_asset`` gives an asset's facts (kind, duration, size, fps, audio), a
contact sheet and frames for video, timed transcript words when transcription is
enabled, and the asset's tap events. Events live in a sidecar beside the asset,
``<stem>.events.json``: a JSON list of ``{"t": seconds, "kind": "tap" | ...}``
written by whatever made the recording. ``event_cues`` turns events inside a clip
into sound-effect cues on the edit timeline.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif"}
AUDIO_SUFFIXES = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".flac", ".opus"}
EVENTS_SUFFIX = ".events.json"
DEFAULT_SOUNDS = {"tap": "tap", "double-tap": "double-tap", "correct": "correct", "wrong": "wrong",
                  "reveal": "reveal-whoosh"}


def kind(path) -> str:
    suffix = Path(path).suffix.lower()
    return "image" if suffix in IMAGE_SUFFIXES else "audio" if suffix in AUDIO_SUFFIXES else "video"


def media_facts(path) -> dict:
    """duration, width, height, fps and has_audio from ffprobe."""
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                                  capture_output=True, text=True, check=True).stdout)
    s = next((s for s in p.get("streams", []) if s.get("codec_type") == "video"), {})
    rate = s.get("avg_frame_rate", "0/1").split("/")
    return dict(duration=float(p.get("format", {}).get("duration", 0)), width=s.get("width"), height=s.get("height"),
                fps=float(rate[0]) / (float(rate[1] if len(rate) > 1 else 1) or 1),
                has_audio=any(s.get("codec_type") == "audio" for s in p.get("streams", [])))


def events_path(asset) -> Path:
    asset = Path(asset)
    return asset.with_name(asset.name.rsplit(".", 1)[0] + EVENTS_SUFFIX)


def load_events(asset):
    """Events from the asset's sidecar (a list, or {"events": [...]}), sorted by time; entries without a
    numeric t >= 0 and a string kind are dropped. None when there is no sidecar."""
    path = events_path(asset)
    if not path.is_file():
        return None
    events = json.loads(path.read_text())
    if isinstance(events, dict):
        events = events.get("events")
    if not isinstance(events, list):
        raise ValueError(f"{path.name}: events must be a list or {{\"events\": [...]}}")
    events = [e for e in events if isinstance(e, dict) and type(e.get("t")) in (int, float) and e["t"] >= 0
              and isinstance(e.get("kind"), str)]
    return sorted(events, key=lambda e: e["t"])


def event_cues(events, *, clip_in=0.0, clip_out=None, at=0.0, speed=1.0, sounds=None, offset=0.0):
    """Sound cues for events inside [clip_in, clip_out) of a source placed at timeline time ``at`` and
    played at ``speed``: timeline time = at + (t - clip_in) / speed + offset. Events whose kind has no
    sound in ``sounds`` (default DEFAULT_SOUNDS) are skipped."""
    if speed <= 0:
        raise ValueError("speed must be positive")
    sounds = DEFAULT_SOUNDS if sounds is None else sounds
    cues = []
    for e in events or []:
        if e["t"] < clip_in or (clip_out is not None and e["t"] >= clip_out) or e["kind"] not in sounds:
            continue
        cues.append({"at": round(at + (e["t"] - clip_in) / speed + offset, 3), "sound": sounds[e["kind"]],
                     "kind": e["kind"], "source_t": e["t"]})
    return cues


def _words(transcript_path):
    try:
        doc = json.loads(Path(transcript_path).read_text())
    except (OSError, ValueError):
        return None
    words = [{"w": str(w["w"]), "start": w["start"], "end": w["end"]} for w in doc.get("words") or []
             if isinstance(w, dict) and "w" in w and "start" in w and "end" in w]
    return sorted(words, key=lambda w: w["start"]) or None


def analyse_asset(source, out_dir, *, frame_every=1.0, scene=None, contact_sheet=True, transcribe=None,
                  max_dollars=0.2, relative_to=None, facts=None, run=None):
    """Analyse one asset into ``out_dir`` and write ``out_dir/analysis.json``. Returns the entry:
    {src, kind, duration, width, height, fps (audio/video), has_audio, scenes, contact_sheets, transcript_words,
    events (when a sidecar exists)}. Video frames use ``frame_every`` seconds, or ffmpeg scene changes when
    ``scene`` (0..1) is given, in which case the frame times are also the scene list. Transcription defaults
    to on when Cloudflare credentials are in the environment."""
    from .. import analysis
    source, out = Path(source), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(relative_to) if relative_to else out
    entry = {"src": source.name, "kind": kind(source), "duration": None, "width": None, "height": None,
             "has_audio": False, "scenes": [], "contact_sheets": [], "transcript_words": None}
    events = load_events(source)
    if events is not None:
        entry["events"] = events
    if entry["kind"] == "image":
        from PIL import Image, ImageOps
        with Image.open(source) as im:
            im = ImageOps.exif_transpose(im)
            entry.update(width=im.width, height=im.height)
    else:
        f = facts or media_facts(source)
        entry.update({k: f[k] for k in ("duration", "width", "height", "has_audio", "fps")})
        if entry["kind"] == "video":
            if transcribe is None:
                transcribe = bool(os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN"))
            frame_options = {"sheet": contact_sheet, **({"scene": scene} if scene is not None else {"every": frame_every})}
            result = (run or analysis.analyse)(source, transcribe_speech=transcribe and entry["has_audio"],
                                               frames=True, out_dir=out, frame_options=frame_options,
                                               transcribe_options={"max_dollars": max_dollars})
            frames_dir = Path(result["frames"]["dir"])
            index = json.loads((frames_dir / "frames.json").read_text())
            if scene is not None:
                entry["scenes"] = sorted({float(f["t"]) for f in index.get("frames", [])})
            entry["contact_sheets"] = [str((frames_dir / s["path"]).resolve().relative_to(root.resolve()))
                                       for s in index.get("sheets", [])]
            if "transcript" in result:
                entry["transcript_words"] = _words(result["transcript"]["path"])
    (out / "analysis.json").write_text(json.dumps(entry, indent=2) + "\n")
    return entry


def analyse_assets(assets_dir, out_dir, *, relative_to=None, exclude=(), **options):
    """Analyse every asset in ``assets_dir`` (skipping hidden files, JSON files such as event sidecars,
    and names in ``exclude``) into
    ``out_dir/<stem>/`` and write ``out_dir/analysis.json`` = {"assets": [...]}."""
    assets_dir, out_dir = Path(assets_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [p for p in sorted(assets_dir.iterdir())
               if p.is_file() and not p.name.startswith(".") and p.suffix.lower() != ".json" and p.name not in exclude]
    entries = []
    for source in sources:
        # Include the extension in the directory if two assets share a stem.
        name = source.stem + ("_" + source.suffix[1:] if any(p.stem == source.stem and p != source for p in sources)
                              else "")
        entries.append(analyse_asset(source, out_dir / name, relative_to=relative_to or out_dir, **options))
    summary = {"assets": entries}
    (out_dir / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
