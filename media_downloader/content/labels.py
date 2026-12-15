"""Numbered visual review grids for a labeller (Codex or a person), and label ingest.

``prepare_batches`` writes ``batch_NNN.jpg`` (up to six numbered previews) with a
matching ``batch_NNN.json`` of post metadata. The labeller returns JSON lines of
``{post_id, labels, confidence, rationale}``, which ``ingest`` checks against the
project's taxonomy before storing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import taxonomy as tx
from .store import now

TILE, HEADER = 640, 60


def _thumb(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        thumb = ImageOps.exif_transpose(im).convert("RGB")
        # Partly filled contact sheets have large unused black regions; trim them
        # so the actual frames stay readable at tile size.
        if Path(path).name.startswith("sheet-"):
            bounds = ImageOps.grayscale(thumb).point(lambda p: 255 if p > 16 else 0).getbbox()
            if bounds:
                thumb = thumb.crop(bounds)
        thumb.thumbnail((TILE, TILE))
    return thumb


def prepare_batches(con, out_dir, *, batch=6, limit=None, labeller="codex-visual", caption_chars=300,
                    transcript_chars=400):
    """Grid every post with a preview that ``labeller`` has not labelled. Returns {posts, batches, out, failures}."""
    from PIL import Image, ImageDraw, ImageFont
    if not 1 <= batch <= 6:
        raise ValueError("batch must be 1..6")
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = con.execute("""SELECT p.* FROM posts p WHERE preview IS NOT NULL
        AND NOT EXISTS(SELECT 1 FROM labels l WHERE l.post_id=p.post_id AND l.labeller=?)
        ORDER BY p.page_id,p.published_at DESC,p.post_id""", (labeller,)).fetchall()
    font = ImageFont.load_default(size=44)
    pending, count, batches, failures = [], 0, 0, []

    def emit(items, number):
        columns = min(3, len(items))
        grid = Image.new("RGB", (TILE * columns, (TILE + HEADER) * math.ceil(len(items) / columns)), "#191919")
        draw = ImageDraw.Draw(grid)
        metadata = []
        for i, (r, thumb) in enumerate(items):
            x, y = (i % columns) * TILE, (i // columns) * (TILE + HEADER)
            grid.paste(thumb, (x + (TILE - thumb.width) // 2, y + HEADER + (TILE - thumb.height) // 2))
            draw.rectangle((x, y, x + TILE - 1, y + HEADER - 1), fill="white")
            draw.text((x + 14, y + 2), str(i + 1), font=font, fill="black")
            metadata.append(dict(n=i + 1, **{k: r[k] for k in ("post_id", "page_id", "publishing_format", "title",
                                                                 "duration_s", "slide_count")},
                                 caption=(r["caption"] or "")[:caption_chars],
                                 transcript=(r["transcript"] or "")[:transcript_chars]))
        grid.save(out / f"batch_{number:03d}.jpg", quality=90)
        (out / f"batch_{number:03d}.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

    for r in rows:
        if limit is not None and count >= limit:
            break
        try:
            thumb = _thumb(r["preview"])
        except (OSError, ValueError) as e:
            failures.append(dict(post_id=r["post_id"], error=str(e)))
            continue
        pending.append((r, thumb))
        count += 1
        if len(pending) == batch:
            batches += 1
            emit(pending, batches)
            pending = []
    if pending:
        batches += 1
        emit(pending, batches)
    # Remove stale outputs from an earlier, longer preparation in this directory.
    for path in out.glob("batch_*"):
        if path.suffix in (".jpg", ".json") and path.stem[6:].isdigit() and int(path.stem[6:]) > batches:
            path.unlink()
    return dict(posts=count, batches=batches, out=str(out), failures=failures)


def ingest(con, path, taxonomy, *, run_id, labeller="codex-visual"):
    """Store valid JSON-lines label records from ``path``. Returns {accepted, rejected: [{line, error}]}."""
    accepted, rejected = 0, []
    with Path(path).expanduser().open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                tx.validate_record(record, taxonomy)
                if not con.execute("SELECT 1 FROM posts WHERE post_id=?", (record["post_id"],)).fetchone():
                    raise ValueError("unknown post_id")
                con.execute("""INSERT INTO labels(post_id,labeller,run_id,labels,confidence,rationale,created_at)
                    VALUES (?,?,?,?,?,?,?) ON CONFLICT(post_id,labeller,run_id)
                    DO UPDATE SET labels=excluded.labels,confidence=excluded.confidence,
                    rationale=excluded.rationale,created_at=excluded.created_at""",
                            (record["post_id"], labeller, run_id, json.dumps(record["labels"]), record["confidence"],
                             record["rationale"], now()))
                accepted += 1
            except (ValueError, TypeError) as e:
                rejected.append(dict(line=number, error=str(e)))
    con.commit()
    return dict(accepted=accepted, rejected=rejected)
