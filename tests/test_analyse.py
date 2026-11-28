"""Analysis: frames from generated local media and transcription against a fake Workers AI session (no network)."""
import json
import subprocess

import pytest

from media_downloader import DownloadError, extract_frames, transcribe
from media_downloader.__main__ import analyse_main
import media_downloader.analysis as A


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """5 s of video: 2.5 s red then 2.5 s blue (one scene cut), plus a tone."""
    path = tmp_path_factory.mktemp("media") / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=red:s=320x240:d=2.5:r=25",
                    "-f", "lavfi", "-i", "color=blue:s=320x240:d=2.5:r=25",
                    "-f", "lavfi", "-i", "sine=f=440:d=5",
                    "-filter_complex", "[0][1]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def test_frames_every(clip, tmp_path):
    index = extract_frames(clip, tmp_path / "f", every=1.0, sheet=True, sheet_columns=3, sheet_rows=1)
    assert [f["t"] for f in index["frames"]] == pytest.approx([0, 1, 2, 3, 4], abs=.05)
    assert all((tmp_path / "f" / f["path"]).is_file() for f in index["frames"])
    assert len(index["sheets"]) == 2
    assert json.loads((tmp_path / "f" / "frames.json").read_text())["frames"] == index["frames"]


def test_frames_scene_and_times(clip, tmp_path):
    scene = extract_frames(clip, tmp_path / "s", scene=.3)
    assert [f["t"] for f in scene["frames"]] == pytest.approx([0, 2.5], abs=.05)
    times = extract_frames(clip, tmp_path / "t", times=[3.2, .5])
    assert [f["t"] for f in times["frames"]] == [.5, 3.2]
    with pytest.raises(DownloadError):
        extract_frames(clip, tmp_path / "x", every=1, scene=.3)


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload
        self.ok = status < 400

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, fail_first=0, status=200):
        self.calls, self.fail_first, self.status = [], fail_first, status

    def post(self, url, data, timeout, headers):
        self.calls.append((url, json.loads(data), headers))
        if len(self.calls) <= self.fail_first:
            return FakeResponse(503, {})
        if self.status != 200:
            return FakeResponse(self.status, {"success": False, "errors": [{"message": "Authentication error"}]})
        return FakeResponse(200, {"success": True, "result": {
            "text": "hello there", "transcription_info": {"language": "en"},
            "segments": [{"start": .1, "end": .9, "text": " hello there",
                          "words": [{"word": " hello", "start": .1, "end": .4}, {"word": " there", "start": .5, "end": .9}]}]}})


def test_transcribe_offsets_chunks(clip, monkeypatch):
    session = FakeSession(fail_first=1)
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    out = transcribe(clip, account_id="acct", api_token="tok", chunk_seconds=2, workers=1, session=session)
    assert out["chunks"] == 3 and len(session.calls) == 4  # one 503 retried
    assert session.calls[0][0].endswith("/accounts/acct/ai/run/@cf/openai/whisper-large-v3-turbo")
    assert session.calls[0][2]["Authorization"] == "Bearer tok" and "tok" not in json.dumps(out)
    assert [w["start"] for w in out["words"]] == [.1, .5, 2.1, 2.5, 4.1, 4.5]
    assert out["language"] == "en" and out["segments"][1]["start"] == 2.1
    assert out["cost_usd_estimate"] == pytest.approx(5 / 60 * A.DOLLARS_PER_MINUTE, rel=.02)


def test_transcribe_refusals(clip, monkeypatch, tmp_path):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    with pytest.raises(DownloadError) as e:
        transcribe(clip, session=FakeSession())
    assert e.value.code == "missing_credentials"
    env = tmp_path / ".env"
    env.write_text("export CLOUDFLARE_ACCOUNT_ID=a\nCLOUDFLARE_API_TOKEN='t'\n")
    with pytest.raises(DownloadError) as e:
        transcribe(clip, env_file=env, max_dollars=1e-6, session=FakeSession())
    assert e.value.code == "budget_exceeded"
    with pytest.raises(DownloadError) as e:
        transcribe(clip, env_file=env, session=FakeSession(status=401))
    assert e.value.code == "access_denied"


def test_analyse_cli(clip, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.setattr(A.requests, "Session", lambda: FakeSession())
    code = analyse_main([str(clip), "--transcribe", "--frames", "--frame-every", "2", "--analysis-dir", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["status"] == "ok"
    r = out["results"][0]
    assert r["frames"]["count"] == 3 and r["transcript"]["words"] == 2  # one 30 s chunk
    assert json.loads((tmp_path / "clip.transcript.json").read_text())["text"].startswith("hello there")


def test_drop_repeats():
    segs = [{"start": 82.8, "end": 89.4, "text": "The conversation"}, {"start": 89.4, "end": 90.0, "text": "the conversation"},
            {"start": 90.0, "end": 92.7, "text": "of the convolution."}]
    words = [{"w": "The", "start": 82.8, "end": 83}, {"w": "The", "start": 89.5, "end": 89.6},
             {"w": "of", "start": 90.0, "end": 90.2}]
    w, s = A._drop_repeats(words, segs)
    assert [x["start"] for x in s] == [82.8, 90.0] and [x["start"] for x in w] == [82.8, 90.0]
