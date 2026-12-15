"""Per-page, age-adjusted resonance.

For each post: primary metric (views for video, score for Reddit, likes + 3 x comments
for Instagram) per follower, log-transformed, de-trended against log age within each
platform, then robust-z scored within its page and sampling frame and clipped to
+/-3. Conversation (comments per primary) and approval (likes per view) are scored
the same way. Posts under ``min_age_days`` old are not usable.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

MIN_AGE_DAYS = 2
POOLED_BELOW = 12  # pages with fewer usable posts lean on the pooled model only
CLIP = 3.0


def parsedate(value):
    d = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d


def robust_z(values):
    """Median/MAD z-score. Callers clip to +/-3: viral outliers would otherwise dominate a ridge fit."""
    a = np.asarray(values, dtype=float)
    if not len(a):
        return a
    median = np.median(a)
    scale = 1.4826 * np.median(np.abs(a - median))
    return (a - median) / (scale if scale > 1e-12 else 1.0)


def primary_metric(post):
    """(primary metric or None, is_video) for a post row joined with its page's platform."""
    video = post["platform"] == "youtube" or post["publishing_format"] in ("reel-short", "long-video")
    if video and post["views"] is not None:
        return post["views"], video
    if post["platform"] == "reddit":
        return post["score"], video
    if post["platform"] == "instagram":
        if post["likes"] is None and post["comments"] is None:
            return None, video
        return (post["likes"] or 0) + 3 * (post["comments"] or 0), video
    return None, video


def score_posts(rows, *, min_age_days=MIN_AGE_DAYS):
    """Resonance for post dicts carrying the posts columns plus ``platform`` and page ``followers``.
    Returns post_id -> {primary, conversation, approval, usable, reason}."""
    out, usable = {}, []
    for raw in rows:
        p = dict(raw)
        result = dict(primary=None, conversation=None, approval=None, usable=False, reason="missing publication date")
        out[p["post_id"]] = result
        try:
            age = (parsedate(p["observed_at"]) - parsedate(p["published_at"])).total_seconds() / 86400
        except (ValueError, TypeError, AttributeError):
            continue
        if age < min_age_days:
            result["reason"] = f"younger than {min_age_days:g} days"
            continue
        primary, video = primary_metric(p)
        if primary is None:
            result["reason"] = "missing primary metric"
            continue
        followers = p["followers_at_obs"] if p.get("followers_at_obs") is not None else p.get("followers")
        rate = primary / max(followers, 1) if followers is not None else primary
        p.update(age=age, lograte=np.log(max(rate, 1e-12)), raw_primary=primary, video=video)
        usable.append(p)
    for platform in sorted({p["platform"] for p in usable}):
        group = [p for p in usable if p["platform"] == platform]
        ages = np.log([p["age"] for p in group])
        rates = np.array([p["lograte"] for p in group])
        slope = float(np.linalg.lstsq(np.column_stack([np.ones(len(group)), ages]), rates, rcond=None)[0][1]) \
            if np.ptp(ages) > 1e-12 else 0.0
        for p, logage in zip(group, ages):
            p["adjusted"] = p["lograte"] - slope * logage
    # Normalise within page AND sampling frame: e.g. Reddit top-month and new
    # listings have different selection biases and must not share a baseline.
    for frame in sorted({(p["page_id"], p.get("sampling_frame") or "") for p in usable}):
        group = [p for p in usable if (p["page_id"], p.get("sampling_frame") or "") == frame]
        for p, z in zip(group, robust_z([p["adjusted"] for p in group])):
            out[p["post_id"]].update(primary=float(np.clip(z, -CLIP, CLIP)), usable=True,
                                     reason=f"pooled-only: fewer than {POOLED_BELOW} usable posts"
                                     if len(group) < POOLED_BELOW else "")
        conversation = [p for p in group if p["comments"] is not None]
        for p, z in zip(conversation, robust_z([np.log(max(p["comments"] / max(p["raw_primary"], 1), 1e-12))
                                                for p in conversation])):
            out[p["post_id"]]["conversation"] = float(np.clip(z, -CLIP, CLIP))
        approval = [p for p in group if p["video"] and p["views"] is not None and p["likes"] is not None]
        for p, z in zip(approval, robust_z([np.log(max(p["likes"] / max(p["views"], 1), 1e-12)) for p in approval])):
            out[p["post_id"]]["approval"] = float(np.clip(z, -CLIP, CLIP))
    return out


def compute_resonance(con, **options):
    """Resonance for every post in a content store (see ``store``)."""
    rows = [dict(r) for r in con.execute("SELECT p.*, g.platform, g.followers FROM posts p JOIN pages g USING(page_id)")]
    return score_posts(rows, **options)
