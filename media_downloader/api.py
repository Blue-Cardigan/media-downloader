"""Operational download API. Network and subprocess operations have one deadline."""
from __future__ import annotations

import contextlib
import datetime as dt
import email.utils
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

import requests

HEIGHTS = (144, 240, 360, 480, 720, 1080, 1440, 2160, 4320)
MAX_MEDIA_BYTES = 10 * 1024**3
MAX_JSON_BYTES = 1024 * 1024
ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


class DownloadError(Exception):
    def __init__(self, code, message, *, retryable=False, log_path=None):
        super().__init__(message)
        self.code, self.message = code, message
        self.retryable, self.log_path = retryable, log_path

    def to_dict(self):
        return {"status": "error", "code": self.code, "message": self.message,
                "retryable": self.retryable, "log_path": self.log_path}


def normalize_url(url):
    if not isinstance(url, str):
        raise DownloadError("invalid_argument", "url must be a YouTube URL string")
    try:
        parsed = urlsplit(url.strip())
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("https", "http") or parsed.username or parsed.password or parsed.port not in (None, 80, 443):
            raise ValueError()
        parts = parsed.path.strip("/").split("/")
        if host in ("youtu.be", "www.youtu.be") and len(parts) == 1:
            video_id = parts[0]
        elif host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
            if parsed.path.rstrip("/") == "/watch":
                ids = parse_qs(parsed.query).get("v", [])
                if len(ids) != 1:
                    raise ValueError()
                video_id = ids[0]
            elif len(parts) == 2 and parts[0] in ("shorts", "embed", "live"):
                video_id = parts[1]
            else:
                raise ValueError()
        else:
            raise ValueError()
        if not ID_RE.fullmatch(video_id):
            raise ValueError()
    except (ValueError, TypeError):
        raise DownloadError("invalid_argument", "Expected a single YouTube video URL with an 11-character ID") from None
    return "https://www.youtube.com/watch?v=" + video_id, video_id


def _safe_name(title, video_id):
    name = re.sub(r'[\x00-\x1f\x7f/\\:*?"<>|]', "_", str(title)).strip(" .") or "Video"
    name = name.encode("utf-8")[:150].decode("utf-8", errors="ignore").rstrip(" .") or "Video"
    return f"{name} [{video_id}]"


def _sha256(path, deadline):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            deadline.remaining()
            digest.update(block)
    return digest.hexdigest()


class _Deadline:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def remaining(self):
        result = self.end - time.monotonic()
        if result <= 0:
            raise DownloadError("timeout", "The download operation exceeded its timeout", retryable=True)
        return result

    def sleep(self, seconds):
        remaining = self.remaining()
        if seconds >= remaining:
            raise DownloadError("timeout", "The download operation exceeded its timeout", retryable=True)
        time.sleep(seconds)


class _Log:
    def __init__(self, path, secrets=()):
        self.path = str(path)
        self.secrets = tuple(secret for secret in secrets if secret)

    def write(self, message):
        # Preserve operational diagnostics, but never persist credentials or signed URLs.
        text = str(message)
        for secret in self.secrets:
            text = text.replace(secret, "[redacted]")
        text = re.sub(r"https?://[^\s\"'<>]+", "[remote-url]", text)
        with open(self.path, "a", encoding="utf-8") as output:
            output.write(text + "\n")


def _run(args, deadline, log):
    log.write("Running " + Path(args[0]).name + " " + " ".join(str(x) for x in args[1:]))
    deadline.remaining()
    try:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, start_new_session=True)
    except OSError as error:
        log.write(error)
        raise DownloadError("configuration_required", "A required media executable could not be started") from None
    try:
        stdout, stderr = process.communicate(timeout=deadline.remaining())
    except BaseException as error:
        # yt-dlp starts FFmpeg and JavaScript runtimes. A deadline must stop the
        # whole process group, including a child still holding our output pipes.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        log.write(stdout)
        log.write(stderr)
        if isinstance(error, subprocess.TimeoutExpired):
            raise DownloadError("timeout", "A media subprocess exceeded the operation timeout", retryable=True) from None
        raise
    log.write(stdout)
    log.write(stderr)
    return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)


def _process_failure(result):
    text = (result.stderr + "\n" + result.stdout).lower()
    if "429" in text or "too many requests" in text:
        return DownloadError("rate_limited", "The upstream service rate-limited this request", retryable=True)
    if any(value in text for value in ("403", "forbidden", "private video", "sign in", "not available in your country", "age-restricted")):
        return DownloadError("access_denied", "The upstream service refused this media request; see the diagnostic log")
    if "requested format is not available" in text:
        return DownloadError("format_unavailable", "The source does not offer the requested media format; see the diagnostic log")
    return DownloadError("download_failed", "The media download failed; see the diagnostic log", retryable=True)


def _probe(path, kind, height, deadline, log, verify):
    if not path.is_file() or path.stat().st_size == 0:
        raise DownloadError("verification_failed", "The downloaded media file is missing or empty")
    result = _run(["ffprobe", "-v", "error", "-show_entries",
                   "format=duration:stream=codec_type,codec_name,width,height:stream_disposition=attached_pic", "-of", "json", str(path)], deadline, log)
    try:
        data = json.loads(result.stdout)
        duration = float(data["format"]["duration"])
        streams = data["streams"]
        audio = next(stream for stream in streams if stream["codec_type"] == "audio")
        video = next((stream for stream in streams if stream["codec_type"] == "video"
                      and not stream.get("disposition", {}).get("attached_pic")), None)
        if result.returncode or not math.isfinite(duration) or duration <= 0:
            raise ValueError()
        if kind == "video" and (not video or not video.get("height") or video["height"] > height):
            raise ValueError()
        if kind == "audio" and video:
            raise ValueError()
    except (ValueError, KeyError, TypeError, StopIteration):
        raise DownloadError("verification_failed", "Downloaded content is not valid media with the requested streams or resolution") from None
    if verify:
        command = ["ffmpeg", "-v", "error", "-i", str(path)]
        if kind == "video":
            command += ["-map", "0:v:0", "-map", "0:a:0"]
        else:
            command += ["-map", "0:a:0"]
        command += ["-c", "copy", "-f", "null", "-"]
        scan = _run(command, deadline, log)
        if scan.returncode or scan.stderr.strip():
            raise DownloadError("verification_failed", "The complete media packet scan failed")
    return {"kind": kind, "path": str(path.resolve()), "bytes": path.stat().st_size,
            "duration_seconds": duration, "width": video.get("width") if video else None,
            "height": video.get("height") if video else None,
            "codec": video.get("codec_name") if video else audio.get("codec_name")}


def _audio(source, destination, audio_format, deadline, log):
    # Explicit hosted providers may return audio that needs normalization.
    probe = _run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                  "stream=codec_name", "-of", "json", str(source)], deadline, log)
    try:
        codec = json.loads(probe.stdout)["streams"][0]["codec_name"]
    except (ValueError, KeyError, IndexError):
        raise DownloadError("verification_failed", "The source has no readable audio stream") from None
    args = ["ffmpeg", "-v", "error", "-n", "-i", str(source), "-map", "0:a:0", "-vn"]
    if audio_format == "m4a":
        args += ["-c:a", "copy"] if codec == "aac" else ["-c:a", "aac", "-b:a", "192k"]
        args += ["-movflags", "+faststart"]
    else:
        args += ["-c:a", "copy"] if codec == "mp3" else ["-c:a", "libmp3lame", "-q:a", "2"]
    args += ["-map_metadata", "0", str(destination)]
    result = _run(args, deadline, log)
    if result.returncode:
        raise DownloadError("download_failed", "Audio extraction failed; see the diagnostic log")


def _direct(url, video_id, options, staging, deadline, log):
    height, mode = options["max_height"], options["mode"]
    video_format = (f"bestvideo[ext=mp4][vcodec^=avc1][height<={height}]+bestaudio[ext=m4a]/"
                    f"bestvideo[ext=mp4][height<={height}]+bestaudio[ext=m4a]/best[ext=mp4][height<={height}]")
    selection = "bestaudio[ext=m4a]" if mode == "audio" else video_format
    runtime = options.get("js_runtime", "auto")
    if runtime == "auto":
        runtime = "deno" if shutil.which("deno") else "node"
    attempts = str(options.get("transport_retries", 2))
    command = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-js-runtimes",
               "--js-runtimes", runtime,
               "--no-playlist", "--no-overwrites", "--no-progress", "--socket-timeout", "20",
               "--concurrent-fragments", str(options.get("fragment_workers", 1)),
               "--retries", attempts, "--fragment-retries", attempts,
               "--extractor-retries", attempts, "--file-access-retries", attempts,
               "--retry-sleep", "http:exp=1:30", "--retry-sleep", "fragment:exp=1:30",
               "--retry-sleep", "extractor:exp=1:30", "--retry-sleep", "file_access:exp=1:30",
               "--abort-on-unavailable-fragments", "-f", selection, "--merge-output-format", "mp4",
               "--embed-metadata", "--write-info-json", "-P", str(staging),
               "-o", video_id + ".%(ext)s"]
    if mode in ("audio", "both"):
        command += ["--extract-audio", "--audio-format", options["audio_format"], "--audio-quality", "0"]
        if mode == "both":
            command.append("--keep-video")
    command.append(url)
    result = _run(command, deadline, log)
    if result.returncode:
        raise _process_failure(result)
    try:
        metadata = json.loads((staging / (video_id + ".info.json")).read_text())
        title = metadata["title"]
    except (OSError, ValueError, KeyError):
        raise DownloadError("download_failed", "The downloader did not produce its expected metadata") from None
    primary = staging / (video_id + ("." + options["audio_format"] if mode == "audio" else ".mp4"))
    if not primary.exists():
        raise DownloadError("download_failed", "The downloader did not produce its expected media file")
    return title, primary


def _allowed_remote(url, api_host):
    try:
        if not isinstance(url, str):
            raise ValueError()
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
            raise ValueError()
        if not (host == api_host or host.endswith(".savenow.to") or host.endswith(".lbserver.xyz")):
            raise ValueError()
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        if not addresses or any(not ipaddress.ip_address(address[4][0]).is_global for address in addresses):
            raise ValueError()
    except (ValueError, OSError):
        raise DownloadError("access_denied", "The hosted service returned an unapproved or non-public destination") from None
    return url


def _http_get(session, url, params, deadline, log, api_host, *, json_response):
    current = url
    for _ in range(5):
        _allowed_remote(current, api_host)
        try:
            response = session.get(current, params=params, timeout=min(30, deadline.remaining()),
                                   allow_redirects=False, stream=True)
        except requests.Timeout:
            raise DownloadError("timeout", "The hosted service request timed out", retryable=True) from None
        except requests.RequestException as error:
            log.write(error)
            raise DownloadError("download_failed", "The hosted service could not be reached", retryable=True) from None
        log.write(f"Hosted HTTP status {response.status_code}")
        if response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise DownloadError("download_failed", "Hosted service returned a redirect without a destination")
            current = urljoin(current, location)
            params = None  # Never forward the API-key query to another destination.
            continue
        if response.status_code == 429:
            response.close()
            raise DownloadError("rate_limited", "The hosted service rate-limited this request", retryable=True)
        if response.status_code in (401, 403):
            response.close()
            raise DownloadError("access_denied", "The hosted service refused this request")
        if not 200 <= response.status_code < 300:
            status = response.status_code
            response.close()
            raise DownloadError("download_failed", f"The hosted service returned HTTP {status}", retryable=status >= 500)
        if json_response:
            try:
                body = bytearray()
                for chunk in response.iter_content(65536):
                    deadline.remaining()
                    body.extend(chunk)
                    if len(body) > MAX_JSON_BYTES:
                        raise DownloadError("download_failed", "Hosted service returned an oversized API response")
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError()
                return data, response.headers
            except (ValueError, requests.RequestException) as error:
                log.write(error)
                raise DownloadError("download_failed", "Hosted service returned an invalid API response") from None
            finally:
                response.close()
        return response
    raise DownloadError("download_failed", "The hosted service returned too many redirects")


def _retry_after(headers):
    value = headers.get("Retry-After", "")
    try:
        return max(2.0, float(value))
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
            return max(2.0, (when - dt.datetime.now(dt.timezone.utc)).total_seconds())
        except (ValueError, TypeError):
            return 2.0


def _provider_title(data, fallback):
    info = data.get("info")
    title = data.get("title")
    if not isinstance(title, str) or not title.strip():
        title = info.get("title") if isinstance(info, dict) else None
    return title if isinstance(title, str) and title.strip() else fallback


def _loader(url, video_id, options, staging, deadline, log, api_key, api_base):
    parsed = urlsplit(api_base)
    api_host = (parsed.hostname or "").lower().rstrip(".")
    _allowed_remote(api_base, api_host)
    base = api_base.rstrip("/")
    output_format = options["audio_format"] if options["mode"] == "audio" else str(options["max_height"])
    with requests.Session() as session:
        session.headers.update({"Accept": "application/json", "User-Agent": "media-downloader/0.1"})
        data, headers = _http_get(session, base + "/api/v2/download",
                                  {"url": url, "format": output_format, "apikey": api_key,
                                   "allow_extended_duration": "0"},
                                  deadline, log, api_host, json_response=True)
        title = _provider_title(data, video_id)
        progress_url = data.get("progress_url")
        if not progress_url and data.get("id"):
            progress_url = base + "/api/progress?id=" + str(data["id"])
        while True:
            try:
                progress = float(data.get("progress", 0))
                if not math.isfinite(progress) or progress < 0:
                    raise ValueError()
            except (TypeError, ValueError):
                raise DownloadError("download_failed", "Hosted service returned invalid progress") from None
            success = data.get("success") is True or data.get("success") == 1
            download_url = data.get("download_url")
            if progress >= 1000:
                if not success or not download_url:
                    log.write("Hosted conversion failed: " + str(data.get("message") or data.get("text") or "unknown error"))
                    raise DownloadError("download_failed", "The hosted conversion failed; see the diagnostic log")
                break
            if not progress_url:
                log.write(data.get("message") or data.get("text") or "No progress endpoint")
                raise DownloadError("download_failed", "The hosted service did not start a usable conversion")
            deadline.sleep(_retry_after(headers))
            data, headers = _http_get(session, progress_url, None, deadline, log, api_host, json_response=True)
            title = _provider_title(data, title)
        response = _http_get(session, download_url, None, deadline, log, api_host, json_response=False)
        destination = staging / (video_id + ("." + options["audio_format"] if options["mode"] == "audio" else ".mp4"))
        partial = destination.with_suffix(destination.suffix + ".part")
        try:
            mime = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
            if mime not in ("application/octet-stream", "application/mp4") and not mime.startswith(("audio/", "video/")):
                raise DownloadError("verification_failed", "Hosted service returned a non-media content type")
            length = response.headers.get("Content-Length")
            try:
                declared_size = int(length) if length else None
            except ValueError:
                raise DownloadError("verification_failed", "Hosted service returned an invalid content length") from None
            if declared_size is not None and (declared_size < 0 or declared_size > MAX_MEDIA_BYTES):
                raise DownloadError("download_failed", "Hosted media exceeds the 10 GiB size limit")
            total = 0
            with partial.open("xb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    deadline.remaining()
                    total += len(chunk)
                    if total > MAX_MEDIA_BYTES:
                        raise DownloadError("download_failed", "Hosted media exceeds the 10 GiB size limit")
                    output.write(chunk)
            if declared_size is not None and total != declared_size:
                raise DownloadError("verification_failed", "Hosted media was truncated during transfer")
            partial.rename(destination)
        except requests.RequestException as error:
            log.write(error)
            raise DownloadError("download_failed", "The hosted media transfer failed", retryable=True) from None
        finally:
            response.close()
    return title, destination


@contextlib.contextmanager
def _lock(path, deadline):
    with path.open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                deadline.sleep(min(.1, deadline.remaining() / 2))
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _validate_options(mode, max_height, audio_format, backend, timeout, overwrite, verify):
    if mode not in ("video", "audio", "both") or backend not in ("direct", "loader") or audio_format not in ("m4a", "mp3"):
        raise DownloadError("invalid_argument", "Unsupported mode, backend or audio_format")
    if isinstance(max_height, bool) or not isinstance(max_height, int) or max_height not in HEIGHTS:
        raise DownloadError("invalid_argument", "max_height must be a supported resolution: " + ", ".join(map(str, HEIGHTS)))
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise DownloadError("invalid_argument", "timeout must be a finite positive number of seconds")
    if not isinstance(overwrite, bool) or not isinstance(verify, bool):
        raise DownloadError("invalid_argument", "overwrite and verify must be booleans")


def _validate_transport(fragment_workers, transport_retries, js_runtime):
    for name, value, minimum in (("fragment_workers", fragment_workers, 1),
                                 ("transport_retries", transport_retries, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise DownloadError("invalid_argument", f"{name} must be an integer >= {minimum}")
    if js_runtime not in ("auto", "deno", "node"):
        raise DownloadError("invalid_argument", "js_runtime must be auto, deno, or node")


def download(url, *, output_dir=None, mode="both", max_height=1080, audio_format="m4a",
             backend="direct", timeout=1800, overwrite=False, verify=True,
             fragment_workers=1, transport_retries=2, js_runtime="auto"):
    """Download one video. Returns file facts; raises DownloadError on any failure.

    Default backend is local yt-dlp. Hosted requests require an explicit API key
    and backend='loader'; no automatic hosted fallback occurs.
    """
    canonical, video_id = normalize_url(url)
    _validate_options(mode, max_height, audio_format, backend, timeout, overwrite, verify)
    _validate_transport(fragment_workers, transport_retries, js_runtime)
    try:
        output = Path(output_dir if output_dir is not None else Path.home() / "Downloads/media-downloads").expanduser().resolve()
    except (TypeError, ValueError, OSError):
        raise DownloadError("invalid_argument", "output_dir must be a valid filesystem path") from None
    api_key = os.environ.get("MEDIA_DOWNLOADER_API_KEY", "")
    api_base = os.environ.get("MEDIA_DOWNLOADER_API_BASE", "https://p.savenow.to")
    if backend == "loader" and not api_key:
        raise DownloadError("configuration_required", "Set MEDIA_DOWNLOADER_API_KEY to an account API key for the hosted backend")
    if backend == "loader":
        try:
            parsed_base = urlsplit(api_base)
            if (parsed_base.scheme != "https" or not parsed_base.hostname or parsed_base.username
                    or parsed_base.password or parsed_base.port not in (None, 443)
                    or parsed_base.path not in ("", "/") or parsed_base.query or parsed_base.fragment):
                raise ValueError()
        except ValueError:
            raise DownloadError("configuration_required", "MEDIA_DOWNLOADER_API_BASE must be an HTTPS account hostname") from None
    required = ("ffmpeg", "ffprobe")
    if backend == "direct":
        runtime = js_runtime if js_runtime != "auto" else ("deno" if shutil.which("deno") else "node")
        required += (runtime,)
    missing = [executable for executable in required if not shutil.which(executable)]
    if missing:
        raise DownloadError("configuration_required", "Missing executable(s): " + ", ".join(missing))
    deadline = _Deadline(timeout)
    options = {"mode": mode, "max_height": max_height, "audio_format": audio_format, "backend": backend}
    if backend == "loader":
        # Different configured providers are distinct cache sources; never store a key.
        options["api_base"] = api_base
    metadata_dir = output / ".media-downloader"
    try:
        metadata_dir.mkdir(parents=True, exist_ok=True)
        log = _Log(metadata_dir / f"{video_id}-{uuid.uuid4().hex[:12]}.log", (api_key,))
        receipt_path = metadata_dir / f"{video_id}.json"
        with _lock(metadata_dir / f"{video_id}.lock", deadline):
            if receipt_path.exists() and not overwrite:
                try:
                    receipt = json.loads(receipt_path.read_text())
                except (OSError, ValueError):
                    raise DownloadError("output_conflict", "An existing download receipt is unreadable; use overwrite=True to replace it") from None
                if not isinstance(receipt, dict) or not isinstance(receipt.get("result"), dict):
                    raise DownloadError("verification_failed", "An existing download receipt has an invalid structure")
                if receipt.get("options") != options:
                    raise DownloadError("output_conflict", "This video already has different download options; choose another directory or overwrite=True")
                files = []
                stored_files = receipt["result"].get("files")
                if not isinstance(stored_files, list):
                    raise DownloadError("verification_failed", "An existing download receipt has no media file list")
                for record in stored_files:
                    if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
                            or record.get("kind") not in ("video", "audio")
                            or not isinstance(record.get("bytes"), int)
                            or not isinstance(record.get("sha256"), str)):
                        raise DownloadError("verification_failed", "An existing download receipt has an invalid media record")
                    path = Path(record["path"])
                    if path.parent.resolve() != output or path.is_symlink():
                        raise DownloadError("verification_failed", "The cached receipt contains an unsafe media path")
                    facts = _probe(path, record["kind"], max_height, deadline, log, verify)
                    if record["kind"] == "audio" and facts["codec"] != ("aac" if audio_format == "m4a" else "mp3"):
                        raise DownloadError("verification_failed", "Cached audio does not match the requested audio format")
                    if facts["bytes"] != record["bytes"] or _sha256(path, deadline) != record.get("sha256"):
                        raise DownloadError("verification_failed", "The cached media changed since validation")
                    facts["sha256"] = record["sha256"]
                    files.append(facts)
                expected_kinds = {"video", "audio"} if mode == "both" else {mode}
                if {file["kind"] for file in files} != expected_kinds:
                    raise DownloadError("verification_failed", "The cached receipt lacks a requested media file")
                result = dict(receipt["result"], status="cached", files=files, log_path=log.path)
                return result
            with tempfile.TemporaryDirectory(prefix=video_id + "-", dir=metadata_dir) as directory:
                staging = Path(directory)
                if backend == "direct":
                    transport = dict(options, fragment_workers=fragment_workers,
                                     transport_retries=transport_retries, js_runtime=runtime)
                    title, primary = _direct(canonical, video_id, transport, staging, deadline, log)
                else:
                    title, primary = _loader(canonical, video_id, options, staging, deadline, log, api_key, api_base)
                prepared = []
                if mode in ("video", "both"):
                    prepared.append(("video", primary))
                if mode in ("both", "audio"):
                    if backend == "direct":
                        audio_path = staging / (video_id + "." + audio_format)
                    else:
                        audio_path = staging / (video_id + ".extracted." + audio_format)
                        _audio(primary, audio_path, audio_format, deadline, log)
                    prepared.append(("audio", audio_path))
                files = []
                destinations = []
                for kind, path in prepared:
                    facts = _probe(path, kind, max_height, deadline, log, verify)
                    if kind == "audio" and facts["codec"] != ("aac" if audio_format == "m4a" else "mp3"):
                        raise DownloadError("verification_failed", "Downloaded audio does not match the requested audio format")
                    extension = "mp4" if kind == "video" else audio_format
                    destination = output / (_safe_name(title, video_id) + "." + extension)
                    if destination.exists() and not overwrite:
                        raise DownloadError("output_conflict", "A target media file already exists without a matching receipt")
                    if destination.is_symlink():
                        raise DownloadError("output_conflict", "A target media path is a symbolic link")
                    facts.update(path=str(destination), sha256=_sha256(path, deadline))
                    files.append(facts)
                    destinations.append((path, destination))
                # No file is published until every requested file has passed validation.
                for path, destination in destinations:
                    if overwrite:
                        os.replace(path, destination)
                    else:
                        os.link(path, destination)  # Atomic no-clobber publication on the same filesystem.
                result = {"status": "completed", "source_url": canonical, "id": video_id,
                          "title": str(title), "backend": backend, "files": files,
                          "warnings": [], "log_path": log.path}
                receipt = {"options": options, "result": result}
                temporary_receipt = metadata_dir / (video_id + "." + uuid.uuid4().hex + ".json.tmp")
                temporary_receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False))
                os.replace(temporary_receipt, receipt_path)
                return result
    except DownloadError as error:
        if "log" in locals():
            error.log_path = log.path
            log.write(f"Failure [{error.code}]: {error.message}")
        raise
    except OSError as error:
        if "log" in locals():
            log.write(error)
        raise DownloadError("filesystem_error", "The media output could not be read or written",
                            log_path=log.path if "log" in locals() else None) from None
