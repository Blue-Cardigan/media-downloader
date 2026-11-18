"""Download YouTube media through a Python callable or JSON CLI."""
from .api import DownloadError, download, normalize_url
from .batch import download_many

__all__ = ["DownloadError", "download", "download_many", "normalize_url"]
