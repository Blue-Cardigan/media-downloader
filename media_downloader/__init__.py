"""Download YouTube media through a Python callable or JSON CLI.

Names are imported on first use, so ``media_downloader.content`` can be used from
an environment without the download dependencies.
"""
from importlib import import_module

_NAMES = {"DownloadError": "api", "download": "api", "normalize_url": "api", "download_many": "batch",
          "analyse": "analysis", "extract_frames": "analysis", "transcribe": "analysis"}

__all__ = list(_NAMES)


def __getattr__(name):
    if name in _NAMES:
        value = getattr(import_module(f".{_NAMES[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
