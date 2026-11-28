"""JSON command-line entry point."""
import argparse
import json
import sys

from . import DownloadError, download_many
from .analysis import analyse as run_analysis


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
    _analysis_arguments(parser)
    args = parser.parse_intermixed_args(argv)
    try:
        options = dict(output_dir=args.output_dir, mode=args.mode, max_height=args.max_height,
                       audio_format=args.audio_format, backend=args.backend, timeout=args.timeout,
                       overwrite=args.overwrite, verify=not args.no_verify,
                       fragment_workers=args.fragment_workers, transport_retries=args.transport_retries,
                       js_runtime=args.js_runtime)
        result = download_many(args.urls, workers=args.workers, retries=args.retries,
                               retry_delay=args.retry_delay, **options)
        if args.transcribe or args.frames:
            for item in result["results"]:
                if item.get("status") == "error" or not item.get("files"):
                    continue
                kinds = {f["kind"]: f["path"] for f in item["files"]}
                try:
                    if args.frames and "video" in kinds:
                        item.setdefault("analysis", {}).update(_analyse(kinds["video"], args, transcribe=False))
                    if args.transcribe:
                        source = kinds.get("audio") or kinds.get("video")
                        item.setdefault("analysis", {}).update(_analyse(source, args, frames=False))
                except DownloadError as error:
                    item["analysis_error"] = error.to_dict()
        if len(args.urls) == 1:
            # Preserve the original single-URL JSON shape, now with batch retries.
            result = {key: value for key, value in result["results"][0].items()
                      if key not in ("url", "attempts")}
    except DownloadError as error:
        print(json.dumps(error.to_dict(), ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    failed = result.get("analysis_error") or any(r.get("analysis_error") for r in result.get("results", []))
    return 1 if result["status"] in ("error", "partial") or failed else 0


def _analysis_arguments(parser):
    group = parser.add_argument_group("analysis (after download, or on local files with media-analyse)")
    group.add_argument("--transcribe", action="store_true",
                       help="Transcribe speech with Cloudflare Workers AI Whisper (needs CLOUDFLARE_ACCOUNT_ID and "
                            "CLOUDFLARE_API_TOKEN; billed per audio minute)")
    group.add_argument("--language", default=None, help="Speech language code, e.g. en (default: detect)")
    group.add_argument("--env-file", default=None, help="dotenv file to read Cloudflare credentials from")
    group.add_argument("--max-dollars", type=float, default=1.0, help="Refuse a file whose estimate exceeds this")
    group.add_argument("--frames", action="store_true", help="Extract video frames with timestamps")
    group.add_argument("--frame-every", type=float, default=None, help="Seconds between frames (default: 1)")
    group.add_argument("--frame-scene", type=float, default=None, help="Frames at scene cuts above this score, e.g. 0.3")
    group.add_argument("--frame-max-side", type=int, default=1080)
    group.add_argument("--contact-sheet", action="store_true", help="Also tile frames into contact sheets")


def _analyse(path, args, *, transcribe=None, frames=None):
    return run_analysis(
        path, transcribe_speech=args.transcribe if transcribe is None else transcribe,
        frames=args.frames if frames is None else frames,
        out_dir=getattr(args, "analysis_dir", None),
        frame_options=dict(every=args.frame_every, scene=args.frame_scene, max_side=args.frame_max_side,
                           sheet=args.contact_sheet),
        transcribe_options=dict(language=args.language, env_file=args.env_file, max_dollars=args.max_dollars))


def analyse_main(argv=None):
    parser = _Parser(description="Transcribe speech and extract frames from local media files; prints JSON")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--analysis-dir", default=None, help="Write outputs here instead of beside each file")
    _analysis_arguments(parser)
    args = parser.parse_intermixed_args(argv)
    if not (args.transcribe or args.frames):
        parser.error("choose --transcribe, --frames or both")
    results, failed = [], False
    for path in args.files:
        try:
            results.append({"file": path, "status": "ok", **_analyse(path, args)})
        except DownloadError as error:
            failed = True
            results.append({"file": path, **error.to_dict()})
    print(json.dumps({"status": "error" if failed else "ok", "results": results}, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
