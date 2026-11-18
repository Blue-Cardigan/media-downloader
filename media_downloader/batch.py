"""Bounded batch downloads with a queue and delayed, non-blocking retries."""
from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import heapq
import math
import time

from .api import DownloadError, _validate_options, _validate_transport, download, normalize_url


def download_many(urls, *, workers=3, retries=2, retry_delay=1.0,
                  output_dir=None, mode="both", max_height=1080, audio_format="m4a",
                  backend="direct", timeout=1800, overwrite=False, verify=True,
                  fragment_workers=1, transport_retries=2, js_runtime="auto"):
    """Download an iterable of URLs, returning one outcome per input in order.

    Only ``workers`` jobs are submitted at once. Transient direct failures are
    requeued with exponential backoff (capped at 30 seconds), leaving workers
    available for other URLs. ``timeout`` covers each video's attempts and retry
    waits, starting at its first dispatch rather than while initially queued.
    Hosted jobs are never resubmitted because conversion creation is not
    idempotent. Duplicate video URLs share a job, including with overwrite=True.
    """
    for name, value, minimum in (("workers", workers, 1), ("retries", retries, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise DownloadError("invalid_argument", f"{name} must be an integer >= {minimum}")
    if (isinstance(retry_delay, bool) or not isinstance(retry_delay, (int, float))
            or not math.isfinite(retry_delay) or retry_delay < 0):
        raise DownloadError("invalid_argument", "retry_delay must be a finite nonnegative number of seconds")
    _validate_options(mode, max_height, audio_format, backend, timeout, overwrite, verify)
    _validate_transport(fragment_workers, transport_retries, js_runtime)
    if isinstance(urls, (str, bytes)):
        raise DownloadError("invalid_argument", "urls must be a nonempty iterable of YouTube URLs")
    try:
        inputs = list(urls)
    except TypeError:
        raise DownloadError("invalid_argument", "urls must be a nonempty iterable of YouTube URLs") from None
    if not inputs:
        raise DownloadError("invalid_argument", "urls must contain at least one YouTube URL")

    results = [None] * len(inputs)
    jobs = {}
    for index, url in enumerate(inputs):
        try:
            canonical, _ = normalize_url(url)
        except DownloadError as error:
            results[index] = {"url": url, "attempts": 0, **error.to_dict()}
            continue
        if canonical in jobs:
            jobs[canonical]["indexes"].append(index)
        else:
            jobs[canonical] = {"url": canonical, "indexes": [index], "attempts": 0,
                               "end": None}

    def finish(job, outcome):
        for index in job["indexes"]:
            results[index] = {**outcome, "url": inputs[index], "attempts": job["attempts"]}

    def expired(job):
        error = DownloadError("timeout", "The download operation exceeded its timeout", retryable=True,
                              log_path=job.get("log_path"))
        finish(job, error.to_dict())

    options = dict(output_dir=output_dir, mode=mode, max_height=max_height,
                   audio_format=audio_format, backend=backend, overwrite=overwrite, verify=verify,
                   fragment_workers=fragment_workers, transport_retries=transport_retries,
                   js_runtime=js_runtime)
    ready = deque(jobs.values())
    delayed = []
    running = {}
    sequence = 0
    # No worker threads or filesystem work start for an entirely invalid batch.
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as executor:
        while ready or delayed or running:
            now = time.monotonic()
            while delayed and delayed[0][0] <= now:
                _, _, job = heapq.heappop(delayed)
                ready.append(job)
            while ready and len(running) < workers:
                job = ready.popleft()
                now = time.monotonic()
                if job["end"] is None:
                    job["end"] = now + timeout
                remaining = job["end"] - now
                if remaining <= 0:
                    expired(job)
                    continue
                job["attempts"] += 1
                future = executor.submit(download, job["url"], timeout=remaining, **options)
                running[future] = job
            wait_seconds = max(0, delayed[0][0] - time.monotonic()) if delayed else None
            if not running:
                if wait_seconds is not None:
                    time.sleep(wait_seconds)
                continue
            # When all slots are busy, wait for a completion rather than spin on
            # a retry whose due time has arrived but cannot yet run.
            done, _ = wait(running, timeout=wait_seconds if len(running) < workers else None,
                           return_when=FIRST_COMPLETED)
            for future in done:
                job = running.pop(future)
                try:
                    finish(job, future.result())
                except DownloadError as error:
                    if backend != "direct" or not error.retryable or job["attempts"] > retries:
                        finish(job, error.to_dict())
                        continue
                    job["log_path"] = error.log_path
                    delay = min(30.0, retry_delay)
                    # Iterative saturation avoids overflowing with very large
                    # retry counts while keeping zero-delay retries cheap.
                    if delay:
                        for _ in range(job["attempts"] - 1):
                            delay = min(30.0, delay * 2)
                            if delay == 30.0:
                                break
                    now = time.monotonic()
                    if now + delay >= job["end"]:
                        expired(job)
                        continue
                    sequence += 1
                    heapq.heappush(delayed, (now + delay, sequence, job))

    succeeded = sum(result["status"] != "error" for result in results)
    failed = len(results) - succeeded
    return {"status": "completed" if not failed else ("partial" if succeeded else "error"),
            "total": len(results), "succeeded": succeeded, "failed": failed, "results": results}
