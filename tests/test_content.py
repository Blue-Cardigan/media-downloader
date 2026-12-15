import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from media_downloader.content import collect, labels, recording, resonance, store, taste
from media_downloader.content import taxonomy as tx

TAXONOMY = {"version": "t1",
            "categorical": {"subject": {"values": ["maps", "flags", "history"]},
                            "publishing_format": {"values": ["reel-short", "image-single"]}},
            "ordinal": {"spice": {"min": 0, "max": 3}}}


def iso(days_ago, base=datetime(2026, 12, 1, tzinfo=timezone.utc)):
    return (base - timedelta(days=days_ago)).isoformat()


def corpus(tmp_path, pages=4, per_page=20, seed=0):
    """Pages whose views depend on subject: maps posts get ~e^1.2 times more views."""
    rng = np.random.default_rng(seed)
    con = store.connect(tmp_path / "c.sqlite3")
    for k in range(pages):
        store.upsert(con, "pages", dict(page_id=f"yt:@p{k}", platform="youtube", url="https://x", followers=10000,
                                        neighbour_weight=1.0 - .1 * k, origin="test", added_at=iso(0)), "page_id")
        for j in range(per_page):
            subject = ["maps", "flags", "history"][j % 3]
            views = int(np.exp(7 + 1.2 * (subject == "maps") + rng.normal(0, .4)))
            pid = f"yt:v{k}_{j}"
            store.upsert(con, "posts", dict(post_id=pid, page_id=f"yt:@p{k}", url="https://x", publishing_format="reel-short",
                                            published_at=iso(10 + j), observed_at=iso(0), views=views, likes=views // 20,
                                            comments=views // 200, duration_s=20, slide_count=1), "post_id")
            con.execute("INSERT INTO labels VALUES (?,?,?,?,?,?,?)", (pid, "codex-visual", "r1", json.dumps(
                {"subject": subject, "publishing_format": "reel-short", "spice": j % 4}), .9, "x", iso(0)))
    con.commit()
    return con


def test_taxonomy_checks_records():
    tx.check(TAXONOMY)
    good = {"post_id": "a", "labels": {"subject": "maps", "publishing_format": "reel-short", "spice": 2},
            "confidence": .8, "rationale": "map joke"}
    tx.validate_record(good, TAXONOMY)
    for change in ({"labels": {**good["labels"], "subject": "cats"}}, {"labels": {**good["labels"], "spice": 4}},
                   {"labels": {"subject": "maps"}}, {"confidence": 1.5}, {"rationale": " "}, {"post_id": ""}):
        with pytest.raises(ValueError):
            tx.validate_record({**good, **change}, TAXONOMY)
    with pytest.raises(ValueError):
        tx.check({"version": "x", "ordinal": {"a": {"min": 2, "max": 1}}})


def test_store_extra_schema_and_label_preference(tmp_path):
    con = store.connect(tmp_path / "d/x.sqlite3", "CREATE TABLE IF NOT EXISTS own_posts (id TEXT);")
    assert con.execute("SELECT count(*) FROM own_posts").fetchone()[0] == 0
    assert store.home(con) == (tmp_path / "d").resolve() or store.home(con) == tmp_path / "d"
    store.upsert(con, "pages", dict(page_id="p", platform="youtube", url="u", origin="t", added_at=iso(0)), "page_id")
    store.upsert(con, "posts", dict(post_id="a", page_id="p", url="u", publishing_format="reel-short", observed_at=iso(0)), "post_id")
    con.executemany("INSERT INTO labels VALUES (?,?,?,?,?,?,?)", [
        ("a", "manual", "m", json.dumps({"subject": "maps"}), 1, "x", iso(5)),
        ("a", "codex-visual", "r2", json.dumps({"subject": "flags"}), 1, "x", iso(0))])
    assert store.latest_labels(con)["a"]["subject"] == "maps"


def test_resonance_rules(tmp_path):
    con = corpus(tmp_path, pages=1, per_page=14)
    store.upsert(con, "posts", dict(post_id="young", page_id="yt:@p0", url="u", publishing_format="reel-short",
                                    published_at=iso(1), observed_at=iso(0), views=5), "post_id")
    store.upsert(con, "posts", dict(post_id="undated", page_id="yt:@p0", url="u", publishing_format="reel-short",
                                    observed_at=iso(0), views=5), "post_id")
    scores = resonance.compute_resonance(con)
    assert scores["young"]["reason"] == "younger than 2 days" and not scores["young"]["usable"]
    assert scores["undated"]["reason"] == "missing publication date"
    usable = [s for s in scores.values() if s["usable"]]
    assert len(usable) == 14 and all(-3 <= s["primary"] <= 3 for s in usable)
    assert all(s["approval"] is not None and s["conversation"] is not None for s in usable)
    assert resonance.primary_metric(dict(platform="instagram", publishing_format="image-single", views=None,
                                         likes=10, comments=2)) == (16, False)
    small = resonance.score_posts([dict(post_id=f"x{i}", page_id="p", platform="reddit", publishing_format="image-single",
                                        published_at=iso(9), observed_at=iso(0), score=10 * (i + 1), views=None,
                                        likes=None, comments=None, followers=None) for i in range(3)])
    assert all(s["reason"].startswith("pooled-only") for s in small.values())


def test_taste_fit_validation_posterior_and_profiles(tmp_path):
    con = corpus(tmp_path)
    fitted = taste.fit(con, TAXONOMY, extra_metadata=lambda f: {"own_snapshot": {"n": 0}})
    coef = dict(zip(fitted.feature_names, fitted.beta_global))
    assert coef["subject=maps"] > coef["subject=flags"] + .2
    assert fitted.validation["beats_baseline"] and fitted.validation["pages"] == 4
    saved = json.loads((tmp_path / "fits" / f"{fitted.fit_id}.json").read_text())
    assert saved["own_snapshot"] == {"n": 0}
    loaded = taste.load_fit(con)
    assert np.allclose(loaded.beta_global, fitted.beta_global) and loaded.n == fitted.n
    weights = taste.page_weights(con)
    empty = taste.posterior(loaded, weights)
    assert empty["prior_weight"] == 1.0 and empty["n"] == 0
    X, _, _ = taste.build_design([dict(post_id=str(i), duration_s=20, slide_count=1) for i in range(30)],
                                 {str(i): {"subject": "flags", "publishing_format": "reel-short", "spice": 1}
                                  for i in range(30)}, TAXONOMY)
    updated = taste.posterior(loaded, weights, X, np.full(30, 2.5))
    flags = loaded.feature_names.index("subject=flags")
    assert updated["n"] == 30 and updated["prior_weight"] < 1
    assert updated["mean"][flags] > empty["mean"][flags]
    profile = taste.page_profile(loaded, "yt:@p0", con)
    assert profile["taste"][0]["coef"] >= profile["taste"][-1]["coef"] and not profile["pooled_only"]
    assert abs(sum(v for k, v in profile["supply"].items() if k.startswith("subject=")) - 1) < 1e-9
    assert taste.save_profile(profile, tmp_path / "profiles").name == "yt__p0.json"
    assert taste.validate(con, TAXONOMY)["n"] == 80
    with pytest.raises(ValueError):
        taste.fit(con, TAXONOMY, lam_global=-1)


def test_label_batches_and_ingest(tmp_path):
    con = corpus(tmp_path, pages=1, per_page=8)
    con.execute("DELETE FROM labels")
    for i, (pid,) in enumerate(con.execute("SELECT post_id FROM posts").fetchall()):
        path = tmp_path / ("sheet-01.jpg" if i == 0 else f"p{i}.jpg")
        Image.new("RGB", (900, 300), "black" if i == 0 else "red").save(path)
        con.execute("UPDATE posts SET preview=?, caption=? WHERE post_id=?", (str(path), "c" * 500, pid))
    con.execute("UPDATE posts SET preview=? WHERE post_id='yt:v0_7'", (str(tmp_path / "missing.jpg"),))
    result = labels.prepare_batches(con, tmp_path / "batches", batch=3)
    assert result["posts"] == 7 and result["batches"] == 3 and len(result["failures"]) == 1
    meta = json.loads((tmp_path / "batches/batch_001.json").read_text())
    assert [m["n"] for m in meta] == [1, 2, 3] and len(meta[0]["caption"]) == 300
    lines = [{"post_id": "yt:v0_0", "labels": {"subject": "maps", "publishing_format": "reel-short", "spice": 1},
              "confidence": .7, "rationale": "a map"},
             {"post_id": "nope", "labels": {"subject": "maps", "publishing_format": "reel-short", "spice": 1},
              "confidence": .7, "rationale": "a map"}]
    (tmp_path / "l.jsonl").write_text("\n".join(json.dumps(l) for l in lines) + "\nnot json\n")
    out = labels.ingest(con, tmp_path / "l.jsonl", TAXONOMY, run_id="r9")
    assert out["accepted"] == 1 and [r["line"] for r in out["rejected"]] == [2, 3]
    assert labels.prepare_batches(con, tmp_path / "batches", batch=6)["batches"] == 1
    assert not (tmp_path / "batches/batch_002.jpg").exists()


def test_collect_channels_with_fake_fetch(tmp_path):
    con = store.connect(tmp_path / "c.sqlite3")
    channels = collect.validate_channels([{"handle": "@maps", "url": "https://www.youtube.com/@maps", "niche": "maps",
                                           "neighbour_weight": .8, "why": "map jokes"}], ["maps"], min_weight=.6)
    with pytest.raises(ValueError):
        collect.validate_channels([{**channels[0], "neighbour_weight": .5}], ["maps"], min_weight=.6)
    stamp = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp())

    def fetch(args, timeout, deadline):
        if "--flat-playlist" in args:
            return [{"entries": [{"id": "a"}, {"id": "b"}]}], None
        return [{"id": "a", "title": "A", "description": "#maps #fun", "timestamp": stamp, "view_count": 900,
                 "like_count": 40, "comment_count": 3, "duration": 21, "channel_follower_count": 5000}], None

    result = collect.collect_channels(con, channels, per_channel=5, fetch=fetch, log=lambda *_: None)
    assert result["posts"] == 1 and result["failures"][0]["video_id"] == "b"
    post = dict(con.execute("SELECT * FROM posts").fetchone())
    assert post["post_id"] == "yt:a" and post["hashtag_count"] == 2 and post["followers_at_obs"] == 5000
    assert con.execute("SELECT followers FROM pages").fetchone()[0] == 5000
    report = collect.corpus_report(con)
    assert report["totals"]["posts"] == 1 and report["totals"]["with_metrics"] == 1


def test_fetch_media_records_paths(tmp_path):
    con = store.connect(tmp_path / "c.sqlite3")
    store.upsert(con, "pages", dict(page_id="yt:@m", platform="youtube", url="u", origin="t", added_at=iso(0)), "page_id")
    store.upsert(con, "posts", dict(post_id="yt:abc", page_id="yt:@m", url="https://www.youtube.com/shorts/abc",
                                    publishing_format="reel-short", published_at=iso(5), observed_at=iso(0)), "post_id")
    out = tmp_path / "media"

    def run(command, timeout, deadline):
        assert "--contact-sheet" in command and "--transcribe" not in command
        video = out / "clip [abc].mp4"
        video.write_bytes(b"v")
        frames = video.with_suffix(".frames")
        frames.mkdir()
        (frames / "sheet-01.jpg").write_bytes(b"j")
        return json.dumps({"url": "https://www.youtube.com/shorts/abc", "path": str(video)}), "", 0

    result = collect.fetch_media(con, ["yt:@m"], out, transcribe=False, run=run, log=lambda *_: None)
    assert result["succeeded"] == 1 and not result["failures"]
    row = con.execute("SELECT media, preview FROM posts").fetchone()
    assert json.loads(row[0])[0].endswith("clip [abc].mp4") and row[1].endswith("sheet-01.jpg")
    assert collect.fetch_media(con, ["yt:@m"], out, transcribe=False, run=run)["requested"] == 0


def test_discover_balances_queries():
    def search(args, timeout, deadline):
        if args[-1].startswith("ytsearch"):
            q = args[-1].split(":", 1)[1]
            return [{"entries": [{"title": f"{q} {i}", "channel_url": f"https://yt/{q}{i}"} for i in range(3)]}], None
        return [{"uploader_id": "@h", "entries": [{"id": "s1", "title": "short"}]}], None
    inventory = collect.discover_channels(["maps", "flags"], max_candidates=4, per_query=2, search=search,
                                          log=lambda *_: None)
    urls = {c["url"] for c in inventory["candidates"]}
    assert len(urls) == 4 and urls == {"https://yt/maps0", "https://yt/maps1", "https://yt/flags0", "https://yt/flags1"}
    assert inventory["editorial_review_required"]


def test_event_cues_and_sidecars(tmp_path):
    events = [{"t": .5, "kind": "tap"}, {"t": 1.5, "kind": "correct"}, {"t": 3, "kind": "reveal"}, {"t": 2, "kind": "scroll"}]
    cues = recording.event_cues(events, clip_in=1, clip_out=3, at=10, speed=2)
    assert cues == [{"at": 10.25, "sound": "correct", "kind": "correct", "source_t": 1.5}]
    assert [c["sound"] for c in recording.event_cues(events)] == ["tap", "correct", "reveal-whoosh"]
    asset = tmp_path / "rec.mp4"
    assert recording.load_events(asset) is None
    recording.events_path(asset).write_text(json.dumps({"events": [{"t": 2, "kind": "tap"}, {"t": 1, "kind": "tap"}]}))
    assert [e["t"] for e in recording.load_events(asset)] == [1, 2]
    recording.events_path(asset).write_text(json.dumps([{"t": -1, "kind": "tap"}, "x", {"t": 3, "kind": "wrong"}]))
    assert recording.load_events(asset) == [{"t": 3, "kind": "wrong"}]
    recording.events_path(asset).write_text(json.dumps({"other": 1}))
    with pytest.raises(ValueError):
        recording.load_events(asset)
    with pytest.raises(ValueError):
        recording.event_cues(events, speed=0)


def test_analyse_assets_with_fake_analysis(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    Image.new("RGB", (320, 640)).save(assets / "quiz.jpg")
    (assets / "quiz.events.json").write_text(json.dumps([{"t": .5, "kind": "tap"}]))
    (assets / "clip.mp4").write_bytes(b"x")
    (assets / "sources.json").write_text("{}")
    (assets / "notes.txt").write_text("x")
    calls = []

    def run(media, **kw):
        calls.append(kw)
        frames = kw["out_dir"] / "clip.frames"
        frames.mkdir(parents=True)
        (frames / "sheet-01.jpg").write_bytes(b"j")
        (frames / "frames.json").write_text(json.dumps({"frames": [{"t": 0}, {"t": 1.5}], "sheets": [{"path": "sheet-01.jpg"}]}))
        transcript = kw["out_dir"] / "clip.transcript.json"
        transcript.write_text(json.dumps({"words": [{"w": "Hi", "start": .1, "end": .3}]}))
        return {"frames": {"dir": str(frames)}, "transcript": {"path": str(transcript)}}

    facts = dict(duration=4, width=1080, height=1920, fps=30, has_audio=True)
    summary = recording.analyse_assets(assets, tmp_path / "analysis", relative_to=tmp_path, exclude={"notes.txt"}, scene=.3, transcribe=True,
                                       facts=facts, run=run)
    clip, quiz = summary["assets"]
    assert quiz["width"] == 320 and quiz["events"] == [{"t": .5, "kind": "tap"}] and quiz["transcript_words"] is None
    assert clip["scenes"] == [0, 1.5] and clip["contact_sheets"] == ["analysis/clip/clip.frames/sheet-01.jpg"]
    assert clip["transcript_words"] == [{"w": "Hi", "start": .1, "end": .3}]
    assert calls[0]["frame_options"] == {"sheet": True, "scene": .3} and calls[0]["transcribe_speech"]
    assert json.loads((tmp_path / "analysis/analysis.json").read_text()) == summary


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_analyse_real_video(tmp_path):
    video = tmp_path / "a" / "rec.mp4"
    video.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10", "-t", "3",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    entry = recording.analyse_asset(video, tmp_path / "out", transcribe=False)
    assert entry["kind"] == "video" and entry["width"] == 320 and abs(entry["duration"] - 3) < .2
    assert entry["fps"] == 10 and not entry["has_audio"] and entry["contact_sheets"] == ["rec.frames/sheet-01.jpg"]
