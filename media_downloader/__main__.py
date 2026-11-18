"""JSON command-line entry point."""
import argparse
import json
import sys

from . import DownloadError, download_many


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(json.dumps(DownloadError("invalid_argument", message).to_dict()))
        raise SystemExit(2)


def main(argv=None):
    parser = _Parser(description="Download YouTube URLs with parallel queuing and return JSON file facts")
    parser.add_argument("urls", nargs="+")
    parser.add_argument("--workers", type=int, default=3, help="Maximum concurrent batch downloads (default: 3)")
    parser.add_argument("--retries", type=int, default=2, help="Additional attempts per transient direct failure (default: 2)")
    parser.add_argument("--retry-delay", type=float, default=1.0, help="Initial retry delay in seconds; doubles up to 30 (default: 1)")
    parser.add_argument("--fragment-workers", type=int, default=1,
                        help="Concurrent fragments per yt-dlp job (default: 1)")
    parser.add_argument("--transport-retries", type=int, default=2,
                        help="Native yt-dlp retry count per transport/extractor failure (default: 2)")
    parser.add_argument("--js-runtime", choices=("auto", "deno", "node"), default="auto",
                        help="YouTube JavaScript runtime; auto prefers Deno, then Node")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--mode", choices=("video", "audio", "both"), default="both")
    parser.add_argument("--max-height", type=int, default=1080)
    parser.add_argument("--audio-format", choices=("m4a", "mp3"), default="m4a")
    parser.add_argument("--backend", choices=("direct", "loader"), default="direct")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-verify", action="store_true", help="Skip full packet scan; basic media probing still runs")
    args = parser.parse_intermixed_args(argv)
    try:
        options = dict(output_dir=args.output_dir, mode=args.mode, max_height=args.max_height,
                       audio_format=args.audio_format, backend=args.backend, timeout=args.timeout,
                       overwrite=args.overwrite, verify=not args.no_verify,
                       fragment_workers=args.fragment_workers, transport_retries=args.transport_retries,
                       js_runtime=args.js_runtime)
        result = download_many(args.urls, workers=args.workers, retries=args.retries,
                               retry_delay=args.retry_delay, **options)
        if len(args.urls) == 1:
            # Preserve the original single-URL JSON shape, now with batch retries.
            result = {key: value for key, value in result["results"][0].items()
                      if key not in ("url", "attempts")}
    except DownloadError as error:
        print(json.dumps(error.to_dict(), ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result["status"] in ("error", "partial") else 0


if __name__ == "__main__":
    sys.exit(main())
