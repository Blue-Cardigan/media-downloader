"""Batch scheduling tests use fake downloads; no network access is required."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from media_downloader import DownloadError, download_many
from media_downloader import batch
from media_downloader.__main__ import main


URLS = ["https://www.youtube.com/watch?v=" + str(number) * 11 for number in range(1, 5)]


def completed(url):
    return {"status": "completed", "source_url": url, "files": []}


def test_bounded_parallel_downloads_preserve_input_order(monkeypatch):
    lock = threading.Lock()
    release = threading.Event()
    first_pair_started = threading.Event()
    active = peak = 0
    started = []

    def fetch(url, **options):
        nonlocal active, peak
        with lock:
            started.append(url)
            active += 1
            peak = max(peak, active)
            if active == 2:
                first_pair_started.set()
        assert release.wait(3), "Test did not release the active downloads"
        with lock:
            active -= 1
        return completed(url)

    monkeypatch.setattr(batch, "download", fetch)
    with ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(download_many, URLS, workers=2)
        try:
            assert first_pair_started.wait(3), "Two downloads never ran concurrently"
            with lock:
                assert len(started) == 2, "Queued URLs started before a worker became free"
        finally:
            release.set()
        result = future.result(timeout=3)
    assert peak == 2
    assert result["status"] == "completed"
    assert (result["total"], result["succeeded"], result["failed"]) == (4, 4, 0)
    assert [item["url"] for item in result["results"]] == URLS
    assert [item["source_url"] for item in result["results"]] == URLS
    assert all(item["attempts"] == 1 for item in result["results"])


def test_results_stay_ordered_when_later_input_finishes_first(monkeypatch):
    later_finished = threading.Event()

    def fetch(url, **options):
        if url == URLS[0]:
            assert later_finished.wait(3)
        else:
            later_finished.set()
        return completed(url)

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many(URLS[:2], workers=2)
    assert [item["source_url"] for item in result["results"]] == URLS[:2]


def test_invalid_url_and_permanent_failure_do_not_stop_other_jobs(monkeypatch):
    calls = []

    def fetch(url, **options):
        calls.append(url)
        if url == URLS[0]:
            raise DownloadError("access_denied", "Private video", log_path="private.log")
        return completed(url)

    monkeypatch.setattr(batch, "download", fetch)
    inputs = [URLS[0], "file:///etc/passwd", URLS[1]]
    result = download_many(inputs, workers=1, retries=5, retry_delay=0)
    assert result["status"] == "partial"
    assert (result["succeeded"], result["failed"]) == (1, 2)
    assert calls == URLS[:2]
    assert [item["attempts"] for item in result["results"]] == [1, 0, 1]
    assert result["results"][0]["code"] == "access_denied"
    assert result["results"][0]["log_path"] == "private.log"
    assert result["results"][1]["code"] == "invalid_argument"
    assert [item["url"] for item in result["results"]] == inputs


def test_transient_failure_retries_then_succeeds(monkeypatch):
    calls = []

    def fetch(url, **options):
        calls.append(options["timeout"])
        if len(calls) < 3:
            raise DownloadError("rate_limited", "Try again", retryable=True)
        return completed(url)

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many([URLS[0]], retries=2, retry_delay=0, timeout=60)
    assert result["status"] == "completed"
    assert result["results"][0]["attempts"] == 3
    assert len(calls) == 3
    assert 0 < calls[2] <= calls[1] <= calls[0] <= 60


@pytest.mark.parametrize("retries", [0, 2])
def test_retry_exhaustion_reports_last_error_and_attempt_count(monkeypatch, retries):
    calls = []

    def fetch(url, **options):
        calls.append(url)
        raise DownloadError("download_failed", "Still unavailable", retryable=True,
                            log_path=f"attempt-{len(calls)}.log")

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many([URLS[0]], retries=retries, retry_delay=0)
    assert result["status"] == "error"
    assert (result["succeeded"], result["failed"]) == (0, 1)
    assert len(calls) == retries + 1
    item = result["results"][0]
    assert item["attempts"] == retries + 1
    assert item["code"] == "download_failed"
    assert item["log_path"] == f"attempt-{retries + 1}.log"


def test_waiting_retry_releases_worker_for_next_queued_url(monkeypatch):
    calls = []

    def fetch(url, **options):
        calls.append(url)
        if calls == [URLS[0]]:
            raise DownloadError("rate_limited", "Slow down", retryable=True)
        return completed(url)

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many(URLS[:2], workers=1, retries=1, retry_delay=0.03)
    assert calls == [URLS[0], URLS[1], URLS[0]]
    assert result["status"] == "completed"
    assert [item["attempts"] for item in result["results"]] == [2, 1]


def test_duplicate_aliases_share_one_download_even_when_overwriting(monkeypatch):
    calls = []
    alias = "https://youtu.be/" + "1" * 11

    def fetch(url, **options):
        calls.append((url, options))
        return completed(url)

    monkeypatch.setattr(batch, "download", fetch)
    inputs = [alias, URLS[1], URLS[0], alias]
    result = download_many(inputs, overwrite=True)
    assert len(calls) == 2
    assert {call[0] for call in calls} == set(URLS[:2])
    assert all(call[1]["overwrite"] for call in calls)
    assert result["succeeded"] == 4
    assert [item["url"] for item in result["results"]] == inputs
    assert [item["source_url"] for item in result["results"]] == [URLS[0], URLS[1], URLS[0], URLS[0]]


def test_duplicates_share_final_retry_outcome(monkeypatch):
    calls = []

    def fetch(url, **options):
        calls.append(url)
        if len(calls) == 1:
            raise DownloadError("download_failed", "Temporary outage", retryable=True)
        return completed(url)

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many([URLS[0], URLS[0]], retries=1, retry_delay=0)
    assert len(calls) == 2
    assert result["succeeded"] == 2
    assert [item["attempts"] for item in result["results"]] == [2, 2]


def test_hosted_creation_is_not_resubmitted_after_uncertain_failure(monkeypatch):
    calls = []

    def fetch(url, **options):
        calls.append(url)
        raise DownloadError("timeout", "Creation outcome unknown", retryable=True)

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many([URLS[0]], backend="loader", retries=3, retry_delay=0)
    assert calls == [URLS[0]]
    assert result["results"][0]["attempts"] == 1
    assert result["results"][0]["code"] == "timeout"


def test_timeout_budget_spans_attempts(monkeypatch):
    calls = []

    def fetch(url, **options):
        calls.append(options["timeout"])
        time.sleep(0.03)
        raise DownloadError("download_failed", "Temporary outage", retryable=True)

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many([URLS[0]], timeout=0.01, retries=3, retry_delay=0)
    assert len(calls) == 1
    assert result["results"][0]["attempts"] == 1
    assert result["results"][0]["code"] == "timeout"


def test_retry_wait_cannot_extend_deadline(monkeypatch):
    calls = []

    def fetch(url, **options):
        calls.append(url)
        raise DownloadError("rate_limited", "Slow down", retryable=True)

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many([URLS[0]], timeout=0.01, retries=3, retry_delay=1)
    assert calls == [URLS[0]]
    assert result["results"][0]["attempts"] == 1
    assert result["results"][0]["code"] == "timeout"


def test_initial_queue_wait_does_not_consume_video_timeout(monkeypatch):
    from types import SimpleNamespace

    clock = [100.0]
    budgets = []
    monkeypatch.setattr(batch, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def fetch(url, **options):
        budgets.append(options["timeout"])
        clock[0] += 5
        return completed(url)

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many(URLS, workers=1, timeout=10)
    assert result["succeeded"] == 4
    assert budgets == [10, 10, 10, 10]


def test_cli_accepts_options_between_urls(monkeypatch, capsys):
    monkeypatch.setattr(batch, "download", lambda url, **options: completed(url))
    assert main([URLS[0], "--mode", "audio", URLS[1], "--workers", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [item["url"] for item in result["results"]] == URLS[:2]


@pytest.mark.parametrize("options", [
    {"workers": 0}, {"workers": -1}, {"workers": 1.5}, {"workers": True},
    {"retries": -1}, {"retries": 1.5}, {"retries": True},
    {"retry_delay": -1}, {"retry_delay": float("inf")},
    {"retry_delay": float("nan")}, {"retry_delay": True},
    {"timeout": 0}, {"timeout": float("inf")}, {"mode": "all"},
    {"max_height": 1000}, {"audio_format": "exe"}, {"backend": "unknown"},
    {"overwrite": "yes"}, {"verify": "yes"},
])
def test_invalid_shared_options_precede_any_download(monkeypatch, tmp_path, options):
    monkeypatch.setattr(batch, "download", lambda *args, **kwargs: pytest.fail("Unexpected download"))
    output = tmp_path / "not-created"
    with pytest.raises(DownloadError) as error:
        download_many(URLS[:2], output_dir=output, **options)
    assert error.value.code == "invalid_argument"
    assert not output.exists()


@pytest.mark.parametrize("urls", [[], (), URLS[0], None, 7])
def test_invalid_batch_input_is_structured(monkeypatch, urls):
    monkeypatch.setattr(batch, "download", lambda *args, **kwargs: pytest.fail("Unexpected download"))
    with pytest.raises(DownloadError) as error:
        download_many(urls)
    assert error.value.code == "invalid_argument"


def test_generator_input_is_supported_and_options_are_forwarded(monkeypatch, tmp_path):
    calls = []

    def fetch(url, **options):
        calls.append((url, options))
        return dict(completed(url), status="cached")

    monkeypatch.setattr(batch, "download", fetch)
    result = download_many((url for url in URLS[:2]), workers=1, retries=0,
                           output_dir=tmp_path, mode="audio", max_height=720,
                           audio_format="mp3", verify=False)
    assert result["status"] == "completed"
    assert result["succeeded"] == 2
    assert all(item["status"] == "cached" for item in result["results"])
    assert all(options["output_dir"] == tmp_path and options["mode"] == "audio"
               and options["max_height"] == 720 and options["audio_format"] == "mp3"
               and options["verify"] is False for _, options in calls)


@pytest.mark.parametrize("failed, expected_exit", [(0, 0), (1, 1)])
def test_cli_multiple_urls_forwards_queue_options_and_reports_exit(monkeypatch, capsys,
                                                                  failed, expected_exit):
    calls = []
    summary = {"status": "partial" if failed else "completed", "total": 2,
               "succeeded": 2 - failed, "failed": failed, "results": []}

    def fetch(urls, **options):
        calls.append((urls, options))
        return summary

    monkeypatch.setattr("media_downloader.__main__.download_many", fetch)
    code = main([*URLS[:2], "--workers", "2", "--retries", "4",
                 "--retry-delay", "0.5", "--mode", "audio"])
    assert code == expected_exit
    assert calls[0][0] == URLS[:2]
    assert calls[0][1]["workers"] == 2
    assert calls[0][1]["retries"] == 4
    assert calls[0][1]["retry_delay"] == 0.5
    assert calls[0][1]["mode"] == "audio"
    assert json.loads(capsys.readouterr().out) == summary


def test_cli_invalid_worker_count_returns_json_without_downloading(monkeypatch, capsys):
    monkeypatch.setattr(batch, "download", lambda *args, **kwargs: pytest.fail("Unexpected download"))
    assert main([*URLS[:2], "--workers", "0"]) == 1
    assert json.loads(capsys.readouterr().out)["code"] == "invalid_argument"
