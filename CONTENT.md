# Content analysis (`media_downloader.content`)

Reusable post and content analysis for projects that study what an audience
responds to, then make posts for it. Tobio (thoiban-world-memes) and Spanish
Forest both use it. Install with the `content` extra (numpy, Pillow):

```bash
uv sync --extra content
```

From a project that keeps its own Python environment, put this repository on
`sys.path` (or `pip install -e '.[content]'`); `media_downloader.content` needs
only numpy and Pillow, plus `requests` and ffmpeg for recording analysis. Commands
that download (yt-dlp, `media-download`) run through `uv run --project <this repo>`
when yt-dlp is not installed in the caller's environment.

## What lives here, and what stays in each project

| Here (generic) | In each project (policy) |
|---|---|
| SQLite corpus schema: pages, posts, labels, fits (`store`) | Where the database lives, extra tables (own posts, outcomes) |
| Taxonomy loading and label-record checks (`taxonomy`) | The taxonomy JSON and its values |
| YouTube discovery, metadata collection, review media (`collect`) | Search queries, the curated channel list, neighbour weights |
| Numbered review grids and label ingest (`labels`) | The labelling prompt and who labels |
| Age-adjusted per-page resonance (`resonance`) | Which metrics the project's own page reports |
| Hierarchical ridge taste model, validation, own-page posterior (`taste`) | Planner, schedule, exploration policy |
| Recording facts, contact sheets, transcript words, tap events to sound cues (`recording`) | The sound library, director and renderer |

## Pipeline

```python
from media_downloader.content import store, taxonomy, collect, labels, resonance, taste

con = store.connect("~/.local/share/myproject/taste.sqlite3")
tax = taxonomy.load("taxonomy.json")
channels = collect.load_channels("channels.json", tax["categorical"]["subject"]["values"], min_weight=.6)
collect.collect_channels(con, channels, per_channel=40)          # pages + posts with metrics
collect.fetch_media(con, ["yt:" + c["handle"] for c in channels], "media/youtube")  # video, contact sheet, transcript
labels.prepare_batches(con, "batches/")                          # batch_NNN.jpg + .json for the labeller
labels.ingest(con, "labels.jsonl", tax, run_id="2026-12-15")     # rejects anything off-taxonomy
scores = resonance.compute_resonance(con)                        # post_id -> primary/conversation/approval z
fit = taste.fit(con, tax)                                        # saved to <db dir>/fits/
own = taste.posterior(fit, taste.page_weights(con), X_own, y_own)  # project's own page, updated by its outcomes
```

### Corpus contract

`pages.neighbour_weight` (0 to 1) is how close a page's audience is to the
project's own; it weights that page's posts in the fit and its deviation in the
own-page prior. `posts.sampling_frame` separates listings with different
selection biases (for example Reddit top-month and new). `labels` may hold
several labellers; `store.latest_labels` prefers `manual`, then the newest run.

### Resonance

Primary metric per follower (views for video, score for Reddit, likes + 3 x
comments for Instagram), log, de-trended against log post age within each
platform, robust-z within page and sampling frame, clipped to +/-3. Posts under
two days old are excluded; pages with fewer than 12 usable posts are pooled only.

### Taste model

Global ridge plus per-page deviations shrunk toward it, weighted by neighbour
weight. Lambda and tau are picked by leave-one-page-out error. `fit.validation`
reports leave-one-page-out and a per-page 75/25 time split, each with Spearman
against a no-content baseline, and `beats_baseline`. `taste.summarise` turns a
mean and covariance into a ranked taste table, supply shares and gaps.

### Recordings

`recording.analyse_assets(assets_dir, out_dir)` writes `out_dir/<stem>/analysis.json`
and `out_dir/analysis.json`. A recording's taps go in a sidecar
`<stem>.events.json`: `[{"t": 1.2, "kind": "tap"}, ...]` (kinds `tap`,
`double-tap`, `correct`, `wrong`, `reveal` map to sounds by default).
`recording.event_cues(events, clip_in=, clip_out=, at=, speed=)` places them on
an edit timeline at `at + (t - clip_in) / speed`.
