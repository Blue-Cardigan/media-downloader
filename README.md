# media-downloader

A Python API and JSON CLI for reliable, parallel automation around [yt-dlp](https://github.com/yt-dlp/yt-dlp). Submit individual YouTube URLs and receive ordered results with verified file paths, media facts, hashes, and structured errors.

yt-dlp handles extraction, format selection, transfers, transport retries, and audio conversion. This package adds bounded parallel jobs, retry scheduling, operation deadlines, validated cache receipts, and publication after validation. It runs yt-dlp as a subprocess so the operation deadline can stop it.

Use yt-dlp directly when its CLI, download archive, and metadata output meet your needs. This wrapper is useful when another program needs several videos downloading at once and a consistent success/error result for every input. yt-dlp's `--concurrent-fragments` parallelizes fragments within one video; this package's `--workers` parallelizes independent video jobs.

## Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), ffmpeg, ffprobe, and a supported Deno or Node runtime on `PATH`. The `yt-dlp[default]` dependency includes the JavaScript solver package. Automatic runtime selection prefers Deno, then Node; `--js-runtime node` or `--js-runtime deno` selects one explicitly. See [yt-dlp's runtime requirements](https://github.com/yt-dlp/yt-dlp/wiki/EJS).

```sh
git clone https://github.com/Blue-Cardigan/media-downloader.git
cd media-downloader
uv sync --extra test
```

## Single URL

```sh
uv run media-download \
  'https://www.youtube.com/watch?v=VIDEO_ID_HERE' \
  --output-dir "$HOME/Downloads/media-downloads" --mode both --max-height 1080
```

```python
from media_downloader import download, DownloadError

result = download(
    "https://www.youtube.com/watch?v=VIDEO_ID_HERE",
    output_dir="./downloads",
    mode="both", max_height=1080, audio_format="m4a", timeout=1800,
)
print(result["files"])
```

Modes: `video`, `audio`, `both`. Audio formats: `m4a`, `mp3`. Supported resolution caps: 144, 240, 360, 480, 720, 1080, 1440, 2160, 4320. Results include absolute paths, duration, resolution, codecs, hashes and a diagnostic-log path. The CLI writes JSON to stdout and returns a nonzero exit code on failure. `DownloadError.to_dict()` provides the same error shape for Python callers.

The output directory contains `.media-downloader/` receipts, locks and diagnostic logs. Matching cached files are probed and hash-checked before reuse. Different settings for an existing video raise `output_conflict`; use another output directory or explicitly set `overwrite=True`. Media is staged privately and published only after requested files validate. Source metadata and meaningful upstream errors are retained in logs; credentials and signed remote URLs are redacted.

## Multiple URLs

Pass multiple URLs in the same command:

```sh
uv run media-download \
  'https://www.youtube.com/watch?v=VIDEO_ID_01' \
  'https://youtu.be/VIDEO_ID_02' \
  'https://youtu.be/VIDEO_ID_03' \
  --output-dir ./downloads --workers 3 --retries 2 --retry-delay 1
```

```python
from media_downloader import download_many

batch = download_many(
    ["https://youtu.be/VIDEO_ID_01", "https://youtu.be/VIDEO_ID_02"],
    output_dir="./downloads", workers=3, retries=2, retry_delay=1,
    mode="both", timeout=1800,
)
for item in batch["results"]:
    print(item["url"], item["status"], item["attempts"])
```

The default is three concurrent downloads; additional videos wait in a queue. Transient direct-backend job failures get up to two additional attempts, with delays of 1 then 2 seconds by default. Delays double up to 30 seconds, and waiting retries leave workers available for other videos. Set `retries=0` / `--retries 0` to disable these additional job attempts. Denied access, invalid inputs, output conflicts, and verification failures are not retried.

Within each job attempt, yt-dlp handles HTTP, fragment, file-access, and supported extractor retries. `transport_retries=2` / `--transport-retries 2` controls their native retry counts. Each retry category uses yt-dlp's exponential delay starting at 1 second and capped at 30 seconds. Setting both job retries and transport retries to zero disables configured retry loops. There is no additional custom extraction retry or automatic switch to a different protocol after access is refused.

`fragment_workers=1` / `--fragment-workers 1` sets yt-dlp's concurrent fragments per job. Increase it separately from `workers`; both settings contribute to network concurrency. The wrapper always passes `--abort-on-unavailable-fragments`, so a missing fragment fails the job rather than silently producing an incomplete video. Runtime and transfer settings do not invalidate a verified cache receipt, because they do not change the requested output format.

Results remain in input order, and failures do not stop other URLs. Duplicate URLs for the same video share one job, including alternate YouTube URL forms and with `overwrite=True`; each input still gets its own result. Each video's timeout starts when first dispatched and covers its attempts and retry waits; initial queue time is excluded. This queue is in memory for the current invocation; restart with the same URLs to reuse validated cached files.

Batch JSON contains `status` (`completed`, `partial`, or `error`), `total`, `succeeded`, `failed`, and `results`. Each result contains the original `url`, the number of `attempts`, and either the usual file facts or structured error fields. Invalid individual URLs have zero attempts; invalid shared options reject the entire call before downloads start. The CLI returns exit code 1 if any URL fails. A single CLI URL retains the original file-facts JSON shape while using the same retry scheduler. Python's `download(url, ...)` retains its existing single-operation behavior; use `download_many([url], ...)` for scheduler retries on one URL.

Hosted conversions are queued and parallelized, but failed jobs are never automatically resubmitted: the hosted creation endpoint can start a billed conversion even when its response is lost. Hosted use remains explicit.

## Transcription and frames

After a download, or on any local audio or video file, two optional analyses write their output beside the file:

```sh
# on downloaded files
uv run media-download 'https://youtu.be/VIDEO_ID' --output-dir ./downloads --transcribe --frames --contact-sheet
# on files you already have (any source)
uv run media-analyse clip.mp4 --transcribe --language en --frames --frame-scene 0.3 --contact-sheet
```

```python
from media_downloader import analyse, extract_frames, transcribe

words = transcribe("clip.mp4", language="en")["words"]            # [{"w", "start", "end"}], seconds
index = extract_frames("clip.mp4", "clip.frames", scene=0.3)      # {"frames": [{"t", "path"}], ...}
```

- **Transcription** sends 30-second, 16 kHz mono chunks to Cloudflare Workers AI Whisper
  (`@cf/openai/whisper-large-v3-turbo`), four at a time, and returns the text, segments and per-word timestamps on the
  file's own clock, in `<stem>.transcript.json`. It needs `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` (a token
  with Workers AI access), from the environment or `--env-file`. The token is never written to output or logs. Billing
  is per audio minute (about $0.0005/min). `--max-dollars` (default 1) refuses a file whose estimate is higher before
  anything is sent. 5xx and 429 responses are retried twice; refusals (401/403) are not. A word spoken across a
  30-second cut can be split or dropped.
- **Frames** come from one local ffmpeg pass with exact timestamps: every `--frame-every` seconds (default 1), at scene
  cuts above `--frame-scene` (the first frame is always kept), or at given times (Python `times=`). They are written to
  `<stem>.frames/` with an index, `frames.json`. `--contact-sheet` tiles them 6×2 into `sheet-NN.jpg`, which is handy
  for reading a whole video at a glance. Text in the frames is not read (no OCR).

Analysis failures are reported per file (`analysis_error`) and make the CLI exit 1, without affecting the download
results.

## Content analysis

`media_downloader.content` holds reusable post and content analysis (corpus store, taxonomy checks,
YouTube collection, labelling batches, age-adjusted resonance, a hierarchical taste model and screen-recording
analysis). See [CONTENT.md](CONTENT.md).

## Hosted API

```sh
export MEDIA_DOWNLOADER_API_KEY='your-account-key'
uv run media-download 'https://www.youtube.com/watch?v=VIDEO_ID_HERE' \
  --output-dir ./downloads --backend loader --mode audio --audio-format mp3
```

`MEDIA_DOWNLOADER_API_BASE` optionally selects an account hostname; its default is `https://p.savenow.to`. The package uses `/api/v2/download` and polls the supplied progress URL, then validates the downloaded media. It never copies the public website's shared key and never automatically falls back to a hosted account. Hosted transfers are capped at 10 GiB and require HTTPS with approved public destinations.

## Limits and checks

Each URL must identify an individual YouTube video. No playlist, browser-cookie or account-login workflow is implemented. The direct path prefers H.264 MP4 and AAC while enforcing the requested height cap. Some source videos lack a usable requested format; that remains an explicit failure. A single operation deadline bounds lock acquisition, subprocesses, polling and file verification. DNS resolution follows the operating system's resolver timeout.

Basic ffprobe checks always run, including with `--no-verify`. Default verification also scans all audio/video packets. This detects transport/container problems, not whether every decoded frame or the musical content is correct.

The package targets macOS/Linux (`fcntl` locks and atomic hard-link publication); Windows support is not implemented.

## Development

Tests use fake downloads and generated local media. The native integration tests run the real yt-dlp and FFmpeg pipeline against a loopback HTTP server; no YouTube connection or hosted account is required.

```sh
uv run --extra test pytest -q
uv build
```
