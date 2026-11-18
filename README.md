# media-downloader

A Python callable and JSON CLI for downloading YouTube video, audio, or both. Submit one URL or a batch, with bounded parallel downloads, queuing, and automatic retries. It defaults to local `yt-dlp`; hosted use is explicit.

## Setup

Requires Python 3.12+, Node, ffmpeg and ffprobe on `PATH`.

```sh
cd /Users/cardigan/Documents/Code/media-downloader
uv sync --extra test
```

## Call from another session

```sh
uv run --project /Users/cardigan/Documents/Code/media-downloader media-download \
  'https://www.youtube.com/watch?v=VIDEO_ID_HERE' \
  --output-dir "$HOME/Downloads/media-downloads" --mode both --max-height 1080
```

```python
from media_downloader import download, DownloadError

result = download(
    "https://www.youtube.com/watch?v=VIDEO_ID_HERE",
    output_dir="/Users/cardigan/Downloads/media-downloads",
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

The default is three concurrent downloads; additional videos wait in a queue. Transient direct-backend failures get up to two additional attempts, with delays of 1 then 2 seconds by default. Delays double up to 30 seconds, and waiting retries leave workers available for other videos. Set `retries=0` / `--retries 0` to disable these additional attempts. Permanent errors, such as denied access, invalid inputs, output conflicts, or verification failures, are not retried. Existing yt-dlp transport retries and its one extraction refresh remain in effect within an attempt.

Results remain in input order, and failures do not stop other URLs. Duplicate URLs for the same video share one job, including alternate YouTube URL forms and with `overwrite=True`; each input still gets its own result. Each video's timeout starts when first dispatched and covers its attempts and retry waits; initial queue time is excluded. This queue is in memory for the current invocation; restart with the same URLs to reuse validated cached files.

Batch JSON contains `status` (`completed`, `partial`, or `error`), `total`, `succeeded`, `failed`, and `results`. Each result contains the original `url`, the number of `attempts`, and either the usual file facts or structured error fields. Invalid individual URLs have zero attempts; invalid shared options reject the entire call before downloads start. The CLI returns exit code 1 if any URL fails. A single CLI URL retains the original file-facts JSON shape while using the same retry scheduler. Python's `download(url, ...)` retains its existing single-operation behavior; use `download_many([url], ...)` for scheduler retries on one URL.

Hosted conversions are queued and parallelized, but failed jobs are never automatically resubmitted: the hosted creation endpoint can start a billed conversion even when its response is lost. Hosted use remains explicit.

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

```sh
uv run --extra test pytest -q
```
