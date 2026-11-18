import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import requests

from media_downloader import DownloadError, download, download_many, normalize_url
from media_downloader import api
from media_downloader.__main__ import main

ID = "BaW_jenozKc"
URL = "https://www.youtube.com/watch?v=" + ID


@pytest.mark.parametrize("url", ["https://youtu.be/" + ID, URL + "&list=abc",
                                  "https://m.youtube.com/shorts/" + ID,
                                  "https://www.youtube.com/embed/" + ID,
                                  "https://youtube.com/live/" + ID])
def test_url_normalization(url):
    assert normalize_url(url) == (URL, ID)


@pytest.mark.parametrize("url", ["https://youtube.com.evil.invalid/watch?v=" + ID,
                                  "https://user:password@youtube.com/watch?v=" + ID,
                                  "https://youtu.be/short", "https://youtube.com/playlist?list=abc",
                                  "file:///etc/passwd", "https://youtube.com:22/watch?v=" + ID,
                                  URL + "&v=another_id1", None])
def test_invalid_urls_have_no_filesystem_side_effect(url, tmp_path):
    output = tmp_path / "not-created"
    with pytest.raises(DownloadError, match="YouTube") as error:
        download(url, output_dir=output)
    assert error.value.code == "invalid_argument"
    assert not output.exists()


@pytest.mark.parametrize("options", [{"timeout": float("inf")}, {"timeout": -1},
                                      {"max_height": True}, {"max_height": 1000},
                                      {"mode": "all"}, {"audio_format": "exe"},
                                      {"backend": "unknown"}, {"overwrite": "yes"}])
def test_invalid_options_precede_side_effects(options, tmp_path):
    output = tmp_path / "not-created"
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=output, **options)
    assert error.value.code == "invalid_argument"
    assert not output.exists()


def test_missing_account_key_never_calls_network(monkeypatch, tmp_path):
    monkeypatch.delenv("MEDIA_DOWNLOADER_API_KEY", raising=False)
    monkeypatch.setattr(requests, "Session", lambda: pytest.fail("Unexpected network setup"))
    output = tmp_path / "not-created"
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=output, backend="loader")
    assert error.value.code == "configuration_required"
    assert not output.exists()


@pytest.mark.parametrize("base", ["http://host.example", "https://[invalid", "https://secret@host.example", "https://host.example/?apikey=secret"])
def test_invalid_api_base_is_structured_before_side_effects(base, monkeypatch, tmp_path):
    monkeypatch.setenv("MEDIA_DOWNLOADER_API_KEY", "test-key")
    monkeypatch.setenv("MEDIA_DOWNLOADER_API_BASE", base)
    output = tmp_path / "not-created"
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=output, backend="loader")
    assert error.value.code == "configuration_required"
    assert not output.exists()


@pytest.fixture(scope="session")
def media(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe required for media fixtures")
    directory = tmp_path_factory.mktemp("fixtures")
    video = directory / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:size=160x90:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-t", "1.2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)], check=True)
    audio = directory / "source.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0", "-c:a", "copy", str(audio)], check=True)
    return {"video": video, "audio": audio, "directory": directory}


@pytest.fixture
def fake_direct(monkeypatch, media):
    calls = []
    def fetch(url, video_id, options, staging, deadline, log):
        calls.append((url, options))
        source = media["audio"] if options["mode"] == "audio" else media["video"]
        destination = staging / (video_id + (".m4a" if options["mode"] == "audio" else ".mp4"))
        shutil.copyfile(source, destination)
        if options["mode"] == "both":
            shutil.copyfile(media["audio"], staging / (video_id + ".m4a"))
        return 'A / title; $(touch SHOULD_NOT_EXIST)', destination
    monkeypatch.setattr(api, "_direct", fetch)
    return calls


def test_both_files_cache_and_options_are_verified(tmp_path, fake_direct):
    output = tmp_path / "path with spaces"
    result = download(URL, output_dir=output, mode="both", max_height=144)
    assert result["status"] == "completed"
    assert {row["kind"] for row in result["files"]} == {"audio", "video"}
    assert all(Path(row["path"]).is_file() for row in result["files"])
    assert all(Path(row["path"]).parent == output for row in result["files"])
    assert len(fake_direct) == 1
    cached = download(URL, output_dir=output, mode="both", max_height=144)
    assert cached["status"] == "cached" and len(fake_direct) == 1
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=output, mode="both", max_height=720)
    assert error.value.code == "output_conflict" and len(fake_direct) == 1
    Path(result["files"][0]["path"]).write_text("changed bytes")
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=output, mode="both", max_height=144)
    assert error.value.code == "verification_failed"


def test_batch_publishes_separate_files_and_reuses_cache(tmp_path, fake_direct):
    urls = [URL, "https://youtu.be/12345678901"]
    result = download_many(urls, output_dir=tmp_path, workers=2, max_height=144)
    assert result["succeeded"] == 2
    files = [file for item in result["results"] for file in item["files"]]
    assert len({file["path"] for file in files}) == 4
    assert all(Path(file["path"]).is_file() for file in files)
    assert len(fake_direct) == 2
    cached = download_many(urls, output_dir=tmp_path, workers=2, max_height=144)
    assert all(item["status"] == "cached" for item in cached["results"])
    assert len(fake_direct) == 2


def test_existing_target_never_overwritten(tmp_path, fake_direct):
    target = tmp_path / (api._safe_name('A / title; $(touch SHOULD_NOT_EXIST)', ID) + ".mp4")
    target.write_text("prior file")
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=tmp_path, mode="video", max_height=144)
    assert error.value.code == "output_conflict"
    assert target.read_text() == "prior file"


@pytest.mark.parametrize("receipt", [[], {"options": {}, "result": []},
                                      {"options": {"mode": "both", "max_height": 1080, "audio_format": "m4a", "backend": "direct"}, "result": {"files": [{}]}}])
def test_corrupt_receipt_is_structured(tmp_path, receipt):
    meta = tmp_path / ".media-downloader"
    meta.mkdir()
    (meta / (ID + ".json")).write_text(json.dumps(receipt))
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=tmp_path)
    assert error.value.code == "verification_failed"


def test_non_media_is_not_published(monkeypatch, tmp_path):
    def fetch(url, video_id, options, staging, deadline, log):
        path = staging / "page.mp4"
        path.write_text("<html>This is a verification page</html>")
        return "No media", path
    monkeypatch.setattr(api, "_direct", fetch)
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=tmp_path, mode="video")
    assert error.value.code == "verification_failed"
    assert not list(tmp_path.glob("*.mp4"))


def test_subprocess_has_total_deadline_and_structured_timeout(tmp_path):
    log = api._Log(tmp_path / "run.log")
    with pytest.raises(DownloadError) as error:
        api._run([sys.executable, "-c", "import time; time.sleep(1)"], api._Deadline(.05), log)
    assert error.value.code == "timeout"


def test_direct_argument_vector_and_strict_height_cap(monkeypatch, tmp_path):
    calls = []
    def run(args, deadline, log):
        calls.append(args)
        (tmp_path / (ID + ".info.json")).write_text(json.dumps({"title": "Test"}))
        (tmp_path / (ID + ".mp4")).write_bytes(b"test")
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(api, "_run", run)
    api._direct(URL, ID, {"mode": "video", "max_height": 720}, tmp_path, api._Deadline(1), api._Log(tmp_path / "run.log"))
    command = calls[0]
    assert command[:3] == [sys.executable, "-m", "yt_dlp"]
    assert "--ignore-config" in command and command[-1] == URL
    selector = command[command.index("-f") + 1]
    assert all("[height<=720]" in branch for branch in selector.split("/"))


def test_audio_with_cover_art_is_audio(media, tmp_path):
    path = tmp_path / "cover.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(media["video"]), "-map", "0:a:0", "-map", "0:v:0",
                    "-c:a", "libmp3lame", "-c:v", "mjpeg", "-frames:v", "1", "-disposition:v:0", "attached_pic", str(path)], check=True)
    facts = api._probe(path, "audio", 1080, api._Deadline(10), api._Log(tmp_path / "probe.log"), True)
    assert facts["codec"] == "mp3" and facts["height"] is None


def test_hosted_wrong_audio_codec_is_converted(monkeypatch, media, tmp_path):
    monkeypatch.setenv("MEDIA_DOWNLOADER_API_KEY", "test-key")
    source = media["directory"] / "wrong.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(media["audio"]), "-c:a", "libmp3lame", str(source)], check=True)
    def fetch(url, video_id, options, staging, deadline, log, key, base):
        path = staging / "claimed.m4a"
        shutil.copyfile(source, path)
        return "Wrong extension", path
    monkeypatch.setattr(api, "_loader", fetch)
    result = download(URL, output_dir=tmp_path, mode="audio", backend="loader", audio_format="m4a")
    assert result["files"][0]["codec"] == "aac"


def test_hosted_terminal_failure_is_not_polled_forever(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(api, "_allowed_remote", lambda url, host: url)
    def get(*args, **kwargs):
        calls.append(args)
        return {"success": False, "progress": 1000, "text": "Conversion failed"}, {}
    monkeypatch.setattr(api, "_http_get", get)
    with pytest.raises(DownloadError) as error:
        api._loader(URL, ID, {"mode": "audio", "audio_format": "mp3"}, tmp_path,
                    api._Deadline(1), api._Log(tmp_path / "loader.log"), "test-key", "https://p.savenow.to")
    assert error.value.code == "download_failed" and len(calls) == 1
    assert calls[0][2]["allow_extended_duration"] == "0"


def test_hosted_pending_success_false_continues(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_allowed_remote", lambda url, host: url)
    monkeypatch.setattr(api._Deadline, "sleep", lambda self, value: None)
    states = iter([({"success": True, "id": "job", "progress_url": "https://p.savenow.to/api/progress?id=job"}, {}),
                   ({"success": False, "progress": 500}, {}),
                   ({"success": False, "progress": 1000, "text": "Failed"}, {})])
    calls = []
    def get(*args, **kwargs):
        calls.append(args)
        return next(states)
    monkeypatch.setattr(api, "_http_get", get)
    with pytest.raises(DownloadError) as error:
        api._loader(URL, ID, {"mode": "audio", "audio_format": "mp3"}, tmp_path,
                    api._Deadline(1), api._Log(tmp_path / "loader.log"), "test-key", "https://p.savenow.to")
    assert error.value.code == "download_failed" and len(calls) == 3


def test_hosted_creation_timeout_is_not_retried(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_allowed_remote", lambda url, host: url)
    calls = []
    class Session:
        def __init__(self):
            self.headers = {}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get(self, *args, **kwargs):
            calls.append((args, kwargs))
            raise requests.Timeout("uncertain outcome")
    monkeypatch.setattr(requests, "Session", Session)
    with pytest.raises(DownloadError) as error:
        api._loader(URL, ID, {"mode": "audio", "audio_format": "mp3"}, tmp_path,
                    api._Deadline(1), api._Log(tmp_path / "loader.log"), "test-key", "https://p.savenow.to")
    assert error.value.code == "timeout" and len(calls) == 1


@pytest.mark.parametrize("progress", ["NaN", "Infinity", -1])
def test_hosted_invalid_progress_is_a_structured_failure(monkeypatch, tmp_path, progress):
    monkeypatch.setattr(api, "_allowed_remote", lambda url, host: url)
    monkeypatch.setattr(api, "_http_get", lambda *args, **kwargs: (
        {"success": True, "id": "job", "progress": progress}, {}))
    with pytest.raises(DownloadError) as error:
        api._loader(URL, ID, {"mode": "audio", "audio_format": "mp3"}, tmp_path,
                    api._Deadline(1), api._Log(tmp_path / "loader.log"), "test-key", "https://p.savenow.to")
    assert error.value.code == "download_failed"


def test_hosted_null_optional_metadata_does_not_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_allowed_remote", lambda url, host: url)
    monkeypatch.setattr(api, "_http_get", lambda *args, **kwargs: (
        {"success": False, "progress": 1000, "info": None, "text": "Unavailable"}, {}))
    with pytest.raises(DownloadError) as error:
        api._loader(URL, ID, {"mode": "audio", "audio_format": "mp3"}, tmp_path,
                    api._Deadline(1), api._Log(tmp_path / "loader.log"), "test-key", "https://p.savenow.to")
    assert error.value.code == "download_failed"


@pytest.mark.parametrize("url", ["http://p.savenow.to/file", "https://p.savenow.to.evil.invalid/file",
                                  "https://user:secret@p.savenow.to/file", "https://127.0.0.1/file",
                                  "https://localhost/file", "https://p.savenow.to:123/file"])
def test_hosted_untrusted_destination_rejected(url):
    with pytest.raises(DownloadError) as error:
        api._allowed_remote(url, "p.savenow.to")
    assert error.value.code == "access_denied"


def test_hosted_private_dns_rejected(monkeypatch):
    monkeypatch.setattr(api.socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", ("127.0.0.1", 443))])
    with pytest.raises(DownloadError):
        api._allowed_remote("https://p.savenow.to/file", "p.savenow.to")


def test_log_redacts_secrets_and_signed_urls(tmp_path):
    path = tmp_path / "log.txt"
    log = api._Log(path, ("my-secret-key",))
    log.write("Service error my-secret-key: https://cdn.savenow.to/token?signature=abc")
    text = path.read_text()
    assert "my-secret-key" not in text and "signature=abc" not in text
    assert "Service error" in text


def test_cli_invalid_argument_is_json(capsys):
    with pytest.raises(SystemExit) as error:
        main([URL, "--mode", "unknown"])
    assert error.value.code == 2
    result = json.loads(capsys.readouterr().out)
    assert result["code"] == "invalid_argument"


def test_cli_success_json_and_space_path(monkeypatch, capsys):
    received = []
    def fake(url, **options):
        received.append((url, options))
        return {"status": "completed", "files": []}
    monkeypatch.setattr("media_downloader.batch.download", fake)
    assert main(["--output-dir", "/tmp/space path", URL, "--mode", "audio"]) == 0
    assert received[0][1]["output_dir"] == "/tmp/space path"
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
