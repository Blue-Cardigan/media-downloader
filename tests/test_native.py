"""Native yt-dlp transport and postprocessing, without external network calls."""
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import pytest

from media_downloader import DownloadError, download, download_many
from media_downloader import api, batch
from media_downloader.__main__ import main


ID = "BaW_jenozKc"
URL = "https://www.youtube.com/watch?v=" + ID
OTHER_URL = "https://www.youtube.com/watch?v=" + "1" * 11


def transport_options(mode="video", audio_format="m4a"):
    return dict(mode=mode, max_height=720, audio_format=audio_format,
                fragment_workers=4, transport_retries=5, js_runtime="node")


@pytest.mark.parametrize("mode,audio_format", [
    ("video", "m4a"), ("audio", "m4a"), ("audio", "mp3"),
    ("both", "m4a"), ("both", "mp3"),
])
def test_native_arguments_and_expected_output(monkeypatch, tmp_path, mode, audio_format):
    commands = []

    def run(command, deadline, log):
        commands.append(command)
        (tmp_path / (ID + ".info.json")).write_text(json.dumps({"title": "Fixture"}))
        extension = audio_format if mode == "audio" else "mp4"
        (tmp_path / (ID + "." + extension)).write_bytes(b"fixture")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(api, "_run", run)
    title, primary = api._direct(URL, ID, transport_options(mode, audio_format), tmp_path,
                                 api._Deadline(30), api._Log(tmp_path / "native.log"))
    assert len(commands) == 1
    command = commands[0]
    assert command[-1] == URL
    assert command[command.index("--concurrent-fragments") + 1] == "4"
    for option in ("--retries", "--fragment-retries", "--extractor-retries", "--file-access-retries"):
        assert command[command.index(option) + 1] == "5"
    sleeps = [command[index + 1] for index, argument in enumerate(command) if argument == "--retry-sleep"]
    assert set(sleeps) == {kind + ":exp=1:30" for kind in ("http", "fragment", "extractor", "file_access")}
    assert "--abort-on-unavailable-fragments" in command
    assert command[command.index("--js-runtimes") + 1] == "node"
    assert "--no-js-runtimes" in command
    assert title == "Fixture"
    assert primary == tmp_path / (ID + ("." + audio_format if mode == "audio" else ".mp4"))
    if mode == "video":
        assert "--extract-audio" not in command
        assert "--keep-video" not in command
    else:
        assert "--extract-audio" in command
        assert command[command.index("--audio-format") + 1] == audio_format
        assert ("--keep-video" in command) == (mode == "both")


@pytest.mark.parametrize("message", ["HTTP Error 403", "timed out", "HTTP Error 503"])
def test_native_failure_does_not_launch_manual_fallback(monkeypatch, tmp_path, message):
    commands = []

    def run(command, deadline, log):
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 1, "", message)

    monkeypatch.setattr(api, "_run", run)
    with pytest.raises(DownloadError):
        api._direct(URL, ID, transport_options(), tmp_path,
                    api._Deadline(0.1), api._Log(tmp_path / "failure.log"))
    assert len(commands) == 1
    assert "protocol^=m3u8" not in commands[0][commands[0].index("-f") + 1]


@pytest.mark.parametrize("options", [
    {"fragment_workers": 0}, {"fragment_workers": -1},
    {"fragment_workers": True}, {"fragment_workers": 1.5},
    {"transport_retries": -1}, {"transport_retries": True},
    {"transport_retries": 1.5}, {"js_runtime": "bun"}, {"js_runtime": None},
])
@pytest.mark.parametrize("use_batch", [False, True])
def test_invalid_transport_controls_precede_side_effects(tmp_path, options, use_batch):
    output = tmp_path / "not-created"
    call = download_many if use_batch else download
    argument = [URL] if use_batch else URL
    with pytest.raises(DownloadError) as error:
        call(argument, output_dir=output, **options)
    assert error.value.code == "invalid_argument"
    assert not output.exists()


@pytest.mark.parametrize("available, requested, expected", [
    ({"deno", "node"}, "auto", "deno"),
    ({"node"}, "auto", "node"),
    ({"deno", "node"}, "node", "node"),
    ({"deno", "node"}, "deno", "deno"),
])
def test_runtime_selection_respects_availability_and_explicit_choice(
        monkeypatch, tmp_path, available, requested, expected):
    commands = []
    monkeypatch.setattr(api.shutil, "which", lambda name: "/bin/" + name
                        if name in available | {"ffmpeg", "ffprobe"} else None)

    def run(command, deadline, log):
        commands.append(command)
        return subprocess.CompletedProcess(command, 1, "", "Private video")

    monkeypatch.setattr(api, "_run", run)
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=tmp_path / "output", js_runtime=requested)
    assert error.value.code == "access_denied"
    assert commands[0][commands[0].index("--js-runtimes") + 1] == expected


@pytest.mark.parametrize("available, requested", [
    (set(), "auto"), ({"node"}, "deno"), ({"deno"}, "node"),
])
def test_missing_runtime_is_reported_before_filesystem_work(monkeypatch, tmp_path, available, requested):
    monkeypatch.setattr(api.shutil, "which", lambda name: "/bin/" + name
                        if name in available | {"ffmpeg", "ffprobe"} else None)
    output = tmp_path / "not-created"
    with pytest.raises(DownloadError) as error:
        download(URL, output_dir=output, js_runtime=requested)
    assert error.value.code == "configuration_required"
    assert not output.exists()


def test_batch_forwards_native_controls(monkeypatch):
    calls = []

    def fetch(url, **options):
        calls.append(options)
        return {"status": "completed", "files": []}

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many([URL, OTHER_URL], fragment_workers=3, transport_retries=0,
                           js_runtime="deno")
    assert result["succeeded"] == 2
    assert all(options["fragment_workers"] == 3 and options["transport_retries"] == 0
               and options["js_runtime"] == "deno" for options in calls)


def test_cli_forwards_native_controls(monkeypatch, capsys):
    calls = []

    def fetch(urls, **options):
        calls.append(options)
        return {"status": "completed", "total": 2, "succeeded": 2, "failed": 0,
                "results": []}

    monkeypatch.setattr("media_downloader.__main__.download_many", fetch)
    assert main([URL, OTHER_URL, "--fragment-workers", "3", "--transport-retries", "0",
                 "--js-runtime", "deno"]) == 0
    assert calls[0]["fragment_workers"] == 3
    assert calls[0]["transport_retries"] == 0
    assert calls[0]["js_runtime"] == "deno"
    assert json.loads(capsys.readouterr().out)["succeeded"] == 2


@pytest.fixture(scope="module")
def native_source(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Native integration requires ffmpeg and ffprobe")
    if not shutil.which("deno") and not shutil.which("node"):
        pytest.skip("Native integration requires a supported JavaScript runtime")
    directory = tmp_path_factory.mktemp("native-source")
    video = directory / "fixture.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:size=160x90:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=44100", "-t", "0.4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)],
                   check=True)
    audio = directory / "fixture.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-c:a", "copy", str(audio)],
                   check=True)

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root = "http://127.0.0.1:" + str(server.server_port)
    info = directory / "fixture.info.json"
    info.write_text(json.dumps({
        "id": ID, "title": "Native fixture", "extractor": "generic", "extractor_key": "Generic",
        "webpage_url": URL, "duration": 0.4,
        "formats": [
            {"url": root + "/fixture.m4a", "format_id": "audio", "ext": "m4a", "protocol": "http",
             "vcodec": "none", "acodec": "mp4a.40.2", "abr": 128},
            {"url": root + "/fixture.mp4", "format_id": "video", "ext": "mp4", "protocol": "http",
             "width": 160, "height": 90, "vcodec": "avc1", "acodec": "mp4a.40.2", "tbr": 256},
        ],
    }))
    try:
        yield info
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.parametrize("mode,audio_format", [
    ("audio", "m4a"), ("audio", "mp3"), ("both", "m4a"), ("both", "mp3"),
])
def test_real_native_postprocessing_and_transport_independent_cache(
        monkeypatch, tmp_path, native_source, mode, audio_format):
    original_run = api._run
    commands = []

    def run(command, deadline, log):
        if "yt_dlp" in command:
            commands.append(list(command))
            # Keep the real transfer and postprocessors; bypass only YouTube extraction.
            command = command[:-1] + ["--load-info-json", str(native_source)]
        return original_run(command, deadline, log)

    monkeypatch.setattr(api, "_run", run)
    monkeypatch.setattr(api, "_audio", lambda *args, **kwargs:
                        pytest.fail("Direct downloads must use native yt-dlp postprocessing"))
    result = download(URL, output_dir=tmp_path, mode=mode, audio_format=audio_format,
                      fragment_workers=2, transport_retries=0, max_height=144, timeout=30)
    assert result["status"] == "completed"
    assert len(commands) == 1
    kinds = {item["kind"] for item in result["files"]}
    assert kinds == ({"audio", "video"} if mode == "both" else {"audio"})
    audio = next(item for item in result["files"] if item["kind"] == "audio")
    assert audio["codec"] == ("aac" if audio_format == "m4a" else "mp3")
    assert Path(audio["path"]).suffix == "." + audio_format
    assert all(Path(item["path"]).is_file() and item["sha256"] for item in result["files"])

    cached = download(URL, output_dir=tmp_path, mode=mode, audio_format=audio_format,
                      fragment_workers=4, transport_retries=5, max_height=144, timeout=30)
    assert cached["status"] == "cached"
    assert len(commands) == 1
    receipt = json.loads((tmp_path / ".media-downloader" / (ID + ".json")).read_text())
    assert not {"fragment_workers", "transport_retries", "js_runtime"} & receipt["options"].keys()


def test_subprocess_timeout_kills_spawned_children(tmp_path):
    ready = tmp_path / "child-ready"
    completed = tmp_path / "child-completed"
    child_code = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); "
        "time.sleep(1.25); pathlib.Path(sys.argv[2]).write_text('completed')"
    )
    parent_code = (
        "import subprocess, sys; "
        "subprocess.run([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3]], check=True)"
    )
    try:
        with pytest.raises(DownloadError) as error:
            api._run([sys.executable, "-c", parent_code, child_code, str(ready), str(completed)],
                     api._Deadline(0.75), api._Log(tmp_path / "process-tree.log"))
        assert error.value.code == "timeout"
        assert ready.exists(), "Child did not start before the operation deadline"
        # A surviving child would write this after its parent had timed out.
        time.sleep(1.35)
        assert not completed.exists(), "Timed-out download left its child process running"
    finally:
        # Keep the regression test bounded even if process-tree cleanup breaks.
        if ready.exists():
            try:
                os.kill(int(ready.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
