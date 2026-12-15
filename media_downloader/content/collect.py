"""YouTube Shorts discovery, post metadata collection and review media.

Discovery returns a title inventory for editorial review; the curated channel list
is each project's own file, never chosen by a keyword score. Every stage takes an
optional Unix wall-clock ``deadline`` and a ``progress`` callback for status files.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

from . import runner
from .store import decode, now, upsert

VIDEO_EXT = {".mp4", ".webm", ".mov", ".mkv", ".m4v"}
YOUNG_SECONDS = 172800  # posts under two days old are excluded by resonance scoring


def yt_json(args, timeout=240, deadline=None):
    """Run yt-dlp and return (JSON documents from stdout, error text or None)."""
    out, err, code = runner.run([*runner.ytdlp(), "--no-warnings", "--ignore-errors", "--socket-timeout", "15",
                                 "--retries", "1", "--extractor-retries", "1", *args], timeout, deadline)
    docs = []
    for line in out.splitlines():
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if isinstance(doc, dict):
            docs.append(doc)
    return docs, (err if code else None)


def compact(entry):
    return {k: entry.get(k) for k in ("id", "title", "url", "webpage_url", "channel", "channel_id", "channel_url",
                                      "channel_follower_count", "uploader_id", "uploader_url", "description",
                                      "timestamp", "upload_date", "duration", "view_count", "like_count",
                                      "comment_count")}


def published(doc):
    if doc.get("timestamp") is not None:
        return datetime.fromtimestamp(doc["timestamp"], timezone.utc).isoformat()
    if doc.get("upload_date"):
        return datetime.strptime(doc["upload_date"], "%Y%m%d").replace(tzinfo=timezone.utc).isoformat()
    return None


def discover_channels(queries, *, max_candidates=48, per_query=6, results=40, listing=30, deadline=None,
                      log=print, search=None):
    """Search ``queries`` and list each candidate channel's recent Shorts. Returns an inventory dict
    (searches, candidates, failures) for a person to review; nothing is written."""
    search = search or yt_json
    failures, searches, candidates = [], [], {}

    def one(q):
        docs, error = search(["--flat-playlist", "-J", f"ytsearch{results}:" + q], 240, deadline)
        return q, docs, error

    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(one, q) for q in queries]):
            q, docs, error = future.result()
            if error:
                failures.append(dict(query=q, error=error))
            entries = [compact(e) for doc in docs for e in doc.get("entries", []) if e]
            searches.append(dict(query=q, entries=entries))
            log(f"search {q}: {len(entries)} results")
            for rank, entry in enumerate(entries):
                url = entry.get("channel_url") or entry.get("uploader_url")
                if not url and entry.get("channel_id"):
                    url = "https://www.youtube.com/channel/" + entry["channel_id"]
                if not url:
                    continue
                c = candidates.setdefault(url, dict(url=url, channel=entry.get("channel"), queries=[],
                                                    search_titles=[], rank=0))
                if q not in c["queries"]:
                    c["queries"].append(q)
                c["search_titles"].append(entry["title"])
                c["rank"] += 1 / (rank + 4)
    # Balance query coverage before filling by recurrence; excluded candidates
    # remain in the saved search inventory.
    selected = []
    for q in queries:
        for c in sorted((c for c in candidates.values() if q in c["queries"]), key=lambda c: -c["rank"])[:per_query]:
            if c not in selected:
                selected.append(c)
    for c in sorted(candidates.values(), key=lambda c: -c["rank"]):
        if len(selected) >= max_candidates:
            break
        if c not in selected:
            selected.append(c)
    selected = selected[:max_candidates]

    def shorts(c):
        docs, error = search(["--flat-playlist", "-J", "--playlist-end", str(listing),
                              c["url"].rstrip("/") + "/shorts"], 120, deadline)
        c = dict(c)
        c["shorts"] = [compact(e) for doc in docs for e in doc.get("entries", []) if e]
        if docs:
            c["handle"] = docs[0].get("uploader_id")
            c["channel_url"] = docs[0].get("uploader_url") or c["url"]
        if error:
            c["error"] = error
        return c

    reviewed = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(shorts, c) for c in selected]):
            c = future.result()
            reviewed.append(c)
            if c.get("error"):
                failures.append(dict(channel=c["url"], error=c["error"]))
            log(f"candidate {c.get('handle') or c['channel']}: {len(c['shorts'])} shorts")
    return dict(created_at=now(), searches=searches, candidates=reviewed, failures=failures,
                editorial_review_required=True)


def validate_channels(channels, subjects, *, min_weight=0.0, max_weight=1.0):
    """Check a curated list of {handle '@...', url, niche (a subject value), neighbour_weight, why}."""
    if not isinstance(channels, list):
        raise ValueError("channel list must be a JSON list")
    seen = set()
    for c in channels:
        if not isinstance(c, dict) or not isinstance(c.get("handle"), str) or not c["handle"].startswith("@"):
            raise ValueError("channel handle must start with @")
        if c["handle"].casefold() in seen:
            raise ValueError("duplicate channel handle")
        seen.add(c["handle"].casefold())
        weight = c.get("neighbour_weight")
        if c.get("niche") not in subjects or type(weight) not in (int, float) or not min_weight <= weight <= max_weight:
            raise ValueError("invalid channel niche or neighbour weight")
        if not c.get("why") or not str(c.get("url", "")).startswith("https://www.youtube.com/"):
            raise ValueError("channel requires a URL and editorial why")
    return channels


def load_channels(path, subjects, **bounds):
    return validate_channels(json.loads(Path(path).expanduser().read_text()), subjects, **bounds)


def _status(progress, data):
    if progress:
        progress(data)


def collect_channels(con, channels, *, per_channel=40, deadline=None, log=print, progress=None, fetch=None,
                     origin="youtube-collect"):
    """Upsert each channel as a page (page_id ``yt:@handle``) and its recent Shorts as posts with metrics.
    Returns {posts, missing_channels, failures}."""
    fetch = fetch or yt_json
    failures, missing, count = [], [], 0
    for channel in channels:
        page_id = "yt:" + channel["handle"]
        old = con.execute("SELECT added_at FROM pages WHERE page_id=?", (page_id,)).fetchone()
        upsert(con, "pages", dict(page_id=page_id, platform="youtube", url=channel["url"], title=channel["handle"],
                                  neighbour_weight=channel["neighbour_weight"], niche=channel["niche"], origin=origin,
                                  notes=channel["why"], added_at=old["added_at"] if old else now()), "page_id")
        con.commit()
        if runner.remaining(deadline) < 1:
            missing.append(channel["handle"])
            continue
        base = channel["url"].rstrip("/").removesuffix("/shorts") + "/shorts"
        docs, error = fetch(["--flat-playlist", "-J", "--playlist-end", str(per_channel), base], 240, deadline)
        entries = [e for doc in docs for e in doc.get("entries", []) if e][:per_channel]
        if error:
            failures.append(dict(channel=channel["handle"], stage="listing", error=error))
        urls = ["https://www.youtube.com/watch?v=" + e["id"] for e in entries]
        # -J emits one object per URL; one video's full metadata also carries the
        # channel subscriber count observed now.
        metadata = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(fetch, ["-J", "--skip-download", "--ignore-no-formats-error", *urls[i:i + 6]],
                                360, deadline) for i in range(0, len(urls), 6)]
            for future in as_completed(jobs):
                full, error = future.result()
                metadata.extend(full)
                if error:
                    failures.append(dict(channel=channel["handle"], stage="metadata", error=error))
        observed = now()
        followers = next((d["channel_follower_count"] for d in metadata if d.get("channel_follower_count") is not None),
                         None)
        if followers is not None:
            con.execute("UPDATE pages SET followers=?,followers_observed_at=? WHERE page_id=?",
                        (followers, observed, page_id))
        for doc in metadata:
            if not doc.get("id"):
                continue
            post_id = "yt:" + doc["id"]
            old_post = con.execute("SELECT extra FROM posts WHERE post_id=?", (post_id,)).fetchone()
            extra = decode(old_post["extra"], {}) if old_post else {}
            date = published(doc)
            extra["too_young"] = bool(date and (datetime.now(timezone.utc) - datetime.fromisoformat(date))
                                      .total_seconds() < YOUNG_SECONDS)
            extra["youtube_id"] = doc["id"]
            caption = doc.get("description") or ""
            upsert(con, "posts", dict(
                post_id=post_id, page_id=page_id, url="https://www.youtube.com/shorts/" + doc["id"],
                publishing_format="reel-short", title=doc.get("title"), caption=caption, published_at=date,
                observed_at=observed, likes=doc.get("like_count"), comments=doc.get("comment_count"),
                views=doc.get("view_count"), followers_at_obs=followers, duration_s=doc.get("duration"),
                slide_count=1, caption_chars=len(caption), hashtag_count=len(re.findall(r"#\w+", caption)),
                sampling_frame="channel-recent", extra=json.dumps(extra)), "post_id")
            count += 1
        got = {d.get("id") for d in metadata}
        for e in entries:
            if e["id"] not in got:
                failures.append(dict(channel=channel["handle"], video_id=e["id"], stage="metadata",
                                     error="full metadata unavailable"))
        if not entries:
            missing.append(channel["handle"])
        con.commit()
        log(f"{channel['handle']}: {len(metadata)}/{len(entries)} full metadata; followers={followers}")
        _status(progress, dict(posts=count, missing_channels=missing, failures=failures, channels=channels))
    result = dict(posts=count, missing_channels=missing, failures=failures, channels=channels)
    _status(progress, result)
    return result


def all_paths(value):
    """Existing local file paths found anywhere in version-tolerant downloader JSON."""
    found = []
    if isinstance(value, dict):
        for v in value.values():
            found.extend(all_paths(v))
    elif isinstance(value, list):
        for v in value:
            found.extend(all_paths(v))
    elif isinstance(value, str) and value.startswith("/"):
        p = Path(value)
        try:
            if p.is_file():
                found.append(p.resolve())
        except OSError:
            pass  # an absolute-looking metadata string need not be a path
    return list(dict.fromkeys(found))


def transcript_text(data):
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        return " ".join(filter(None, (transcript_text(e) for e in data)))
    if isinstance(data, dict):
        if isinstance(data.get("text"), str):
            return data["text"]
        if "segments" in data:
            return transcript_text(data["segments"])
        if "words" in data:
            return " ".join(w.get("w", w.get("word", "")) for w in data["words"])
    return ""


def can_transcribe():
    return all(os.environ.get(k) for k in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"))


def fetch_media(con, page_ids, output_dir, *, per_page=25, deadline=None, transcribe=None, max_dollars=0.05,
                batch=9, max_height=480, scene=0.3, log=print, progress=None, run=None):
    """Download review media (video, scene frames, contact sheet, optional transcript) for each page's newest
    posts that lack it, and record media, preview and transcript on the posts. Returns a summary dict."""
    run = run or runner.run
    transcribe = can_transcribe() if transcribe is None else transcribe
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    todo, failures, succeeded, deferred = [], [], 0, 0
    for page_id in page_ids:
        for r in con.execute("SELECT * FROM posts WHERE page_id=? ORDER BY published_at DESC,post_id LIMIT ?",
                             (page_id, per_page)):
            paths = decode(r["media"], [])
            if r["preview"] and Path(r["preview"]).is_file() and any(Path(p).is_file() for p in paths) \
                    and (not transcribe or r["transcript"]):
                continue
            todo.append(dict(r))
    # Interleave pages so a deadline still leaves broad audience coverage.
    ranks, ranked = {}, []
    for r in todo:
        rank = ranks.get(r["page_id"], 0)
        ranks[r["page_id"]] = rank + 1
        ranked.append((rank, r["page_id"], r))
    todo = [r for _, _, r in sorted(ranked, key=lambda x: (x[0], x[1]))]

    def summary(attempted):
        return dict(requested=len(todo), attempted=attempted, succeeded=succeeded, deferred=deferred,
                    transcription_enabled=transcribe, failures=failures)

    for start in range(0, len(todo), batch):
        group = todo[start:start + batch]
        if runner.remaining(deadline) < 5:
            deferred = len(todo) - start
            break
        command = [*runner.media_download(), *[r["url"] for r in group], "--output-dir", str(output), "--mode",
                   "video", "--max-height", str(max_height), "--workers", "3", "--retries", "2", "--frames",
                   "--frame-scene", str(scene), "--contact-sheet"]
        if transcribe:
            command += ["--transcribe", "--max-dollars", str(max_dollars)]
        stdout, stderr, code = run(command, 600, deadline)
        try:
            payload = json.loads(stdout)
        except ValueError:
            payload = {}
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            results = [payload] if len(group) == 1 else []
        for i, r in enumerate(group):
            result = next((x for x in results if isinstance(x, dict) and x.get("url") == r["url"]), None)
            if result is None:
                result = results[i] if i < len(results) else {}
            paths = all_paths(result)
            videos = [p for p in paths if p.suffix.lower() in VIDEO_EXT]
            # The id in the published basename recovers files after an interrupted
            # batch whose aggregate JSON was never emitted.
            ident = r["post_id"].split(":", 1)[-1]
            if not videos:
                videos = [p for p in output.glob("*" + ident + "*") if p.suffix.lower() in VIDEO_EXT and p.is_file()]
            sheets = [p for p in paths if p.name.startswith("sheet-") and p.suffix.lower() == ".jpg"]
            for video in videos:
                sheets.extend(sorted(video.with_suffix(".frames").glob("sheet-*.jpg")))
            transcripts = [p for p in paths if p.name.endswith(".transcript.json")]
            transcripts += [video.with_suffix(".transcript.json") for video in videos
                            if video.with_suffix(".transcript.json").is_file()]
            transcript = next((transcript_text(decode(p.read_text(), {})) for p in transcripts), "")
            extra = decode(r["extra"], {})
            errors = []
            if not videos or not sheets:
                errors.append(result.get("error") or result.get("message") or stderr
                              or f"download incomplete (exit {code})")
            if result.get("analysis_error"):
                errors.append(result["analysis_error"])
            if transcribe and not transcript:
                errors.append("requested transcript unavailable")
            if errors:
                extra["download_error"] = errors
                failures.append(dict(post_id=r["post_id"], error=errors))
            else:
                extra.pop("download_error", None)
                succeeded += 1
            con.execute("UPDATE posts SET media=?,preview=COALESCE(?,preview),transcript=COALESCE(?,transcript),"
                        "extra=? WHERE post_id=?",
                        (json.dumps([str(p) for p in videos]) if videos else r["media"],
                         str(sheets[0].resolve()) if sheets else None, transcript or None, json.dumps(extra),
                         r["post_id"]))
        con.commit()
        attempted = min(start + batch, len(todo))
        log(f"media attempted={attempted}/{len(todo)} succeeded={succeeded} failures={len(failures)}")
        _status(progress, summary(attempted))
    result = summary(len(todo) - deferred)
    _status(progress, result)
    return result


def corpus_report(con, labeller="codex-visual"):
    """Per-page coverage (posts, metrics, previews, transcripts) and corpus totals."""
    pages = [dict(r) for r in con.execute(
        """SELECT p.page_id,p.platform,p.followers,count(s.post_id) posts,
        sum(CASE WHEN s.likes IS NOT NULL OR s.comments IS NOT NULL OR s.views IS NOT NULL OR s.score IS NOT NULL
            THEN 1 ELSE 0 END) with_metrics,
        sum(CASE WHEN s.preview IS NOT NULL THEN 1 ELSE 0 END) with_preview,
        sum(CASE WHEN s.transcript IS NOT NULL AND s.transcript!='' THEN 1 ELSE 0 END) with_transcript
        FROM pages p LEFT JOIN posts s ON s.page_id=p.page_id GROUP BY p.page_id ORDER BY p.platform,p.page_id""")]
    totals = {k: sum(p[k] or 0 for p in pages) for k in ("posts", "with_metrics", "with_preview", "with_transcript")}
    totals["pages"] = len(pages)
    totals["visual_labels"] = con.execute("SELECT count(distinct post_id) FROM labels WHERE labeller=?",
                                          (labeller,)).fetchone()[0]
    totals["youtube_too_young"] = sum(bool(decode(r[0], {}).get("too_young"))
                                      for r in con.execute("SELECT extra FROM posts WHERE page_id LIKE 'yt:%'"))
    return dict(pages=pages, totals=totals)
