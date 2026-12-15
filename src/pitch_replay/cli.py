"""Command-line entry point for the viewer half of pitch-replay."""

import argparse
import json
from pathlib import Path
import re
import sys

from kloppy.exceptions import KloppyError

from .export import render_video
from .importers import import_open_data
from .renderer import RenderOptions
from .stats import summary
from .synthetic import synthetic_clip
from .tracking import load_clip, save_clip
from .viewer import run_viewer


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _size(value):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", value):
        raise ValueError("size must be WIDTHxHEIGHT with positive even dimensions")
    width, height = map(int, value.split("x"))
    if width % 2 or height % 2:
        raise ValueError("size must have even dimensions")
    return width, height


def _parser():
    parser = _Parser(prog="pitch-replay", description="Replay football tracking data")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="download open data, or use the offline demo")
    demo.add_argument("--offline", action="store_true")
    demo.add_argument("--no-view", action="store_true")
    demo.add_argument("-o", type=Path, default=Path("build/demo"))
    importer = sub.add_parser("import", help="import open tracking data")
    importer.add_argument("provider", choices=("metrica", "skillcorner"))
    importer.add_argument("--match-id", required=True)
    importer.add_argument("--start", type=float, default=0.0)
    importer.add_argument("--end", type=float, default=60.0)
    importer.add_argument("-o", type=Path, required=True)
    smart = sub.add_parser(
        "smart-export", help="video that follows and zooms on the play, with the pitch view beside it"
    )
    smart.add_argument("folder", type=Path, help="an extracted folder")
    smart.add_argument("-o", type=Path, required=True)
    smart.add_argument("--video", type=Path, help="original match video (default: the one it was extracted from)")
    review = sub.add_parser(
        "review", help="validate who is who in our team, on this computer, while watching the match"
    )
    review.add_argument("folder", type=Path, help="an extracted folder")
    review.add_argument("--video", type=Path, help="original match video (default: the one it was extracted from)")
    review.add_argument("--team", default="home")
    review.add_argument("--port", type=int, default=8765)
    review.add_argument("--rebuild", action="store_true", help="recompute the review data")
    review.add_argument("--no-browser", action="store_true")
    for command in ("view", "stats", "render", "audit"):
        p = sub.add_parser(command)
        p.add_argument("folder", type=Path)
        if command == "audit":
            p.add_argument("--json", type=Path, help="also write the full result as JSON")
        if command in ("view", "render"):
            p.add_argument("--control", action="store_true")
            p.add_argument("--lines", action="store_true")
            p.add_argument("--labels", choices=("id", "speed", "off"), default="id")
            p.add_argument(
                "--no-labels", dest="labels", action="store_const", const="off"
            )
        if command == "render":
            p.add_argument("-o", type=Path, required=True)
            p.add_argument("--size")
            p.add_argument("--side-by-side", action="store_true")
            p.add_argument("--video", type=Path)
            p.add_argument("--start", type=float, default=0.0)
            p.add_argument("--end", type=float)
            p.add_argument("--trails", action="store_true")
            p.add_argument("--shape", action="store_true")
            p.add_argument("--heatmap", choices=("home", "away"))
            p.add_argument("--no-hud", action="store_true")

    fixed = sub.add_parser(
        "calibrate-fixed", help="one-off calibration of a fixed (panoramic) camera"
    )
    fixed.add_argument("video", type=Path)
    fixed.add_argument("-o", type=Path, required=True)
    fixed.add_argument("--at", type=float, default=0.0, help="frame time in seconds")
    fixed.add_argument(
        "--pitch-length", type=float, help="metres; default 105, or the file's value"
    )
    fixed.add_argument(
        "--pitch-width", type=float, help="metres; default 68, or the file's value"
    )
    fixed.add_argument(
        "--estimate-size",
        action="store_true",
        help="rank likely pitch sizes for an existing calibration, then exit",
    )
    label = sub.add_parser("label-roles", help="click example kit colours per role")
    label.add_argument("video", type=Path)
    label.add_argument("-o", type=Path, required=True)
    label.add_argument("--at", type=float, default=0.0, help="frame time in seconds")
    for command in ("calibrate", "extract"):
        p = sub.add_parser(command)
        p.add_argument("video", type=Path)
        p.add_argument("-o", type=Path, required=True)
        p.add_argument("--start", type=float, default=0.0)
        p.add_argument("--end", type=float)
        if command == "calibrate":
            p.add_argument("--every", type=float, default=4.0)
        else:
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--calibration", type=Path)
            group.add_argument("--pitch-weights", type=Path)
            group.add_argument("--fixed-camera", type=Path)
            p.add_argument("--roles", type=Path, help="kit colours from label-roles")
            p.add_argument(
                "--tile-size",
                type=int,
                default=0,
                help="detect on overlapping tiles of this many pixels (0: whole frame)",
            )
            p.add_argument(
                "--detector", choices=["rfdetr", "ultralytics"], default="rfdetr"
            )
            p.add_argument("--detector-weights", type=Path)
            p.add_argument("--model-size", default="nano")
            p.add_argument("--resolution", type=int, default=768)
            p.add_argument(
                "--device", choices=["auto", "mps", "cuda", "cpu"], default="auto"
            )
            p.add_argument("--no-cache", action="store_true")
            p.add_argument("--home-attacks", choices=["left", "right"])
    return parser


def _smart_export_command(args):
    import shutil
    import subprocess
    import tempfile
    from .smartcam import write_smart_video

    folder = args.folder
    meta = json.loads((folder / "match.json").read_text())
    video = args.video or (Path(meta["source_video"]) if meta.get("source_video") else None)
    if video is None or not Path(video).exists():
        raise SystemExit("No trobo el vídeo original: passa'l amb --video")
    with tempfile.TemporaryDirectory(dir=args.o.parent if str(args.o.parent) else ".") as tmp:
        cam, pitch = Path(tmp) / "cam.mp4", Path(tmp) / "pitch.mp4"
        print("Càmera virtual…")
        write_smart_video(folder, Path(video), cam)
        print("Camp…")
        clip = load_clip(folder)
        render_video(clip, pitch, RenderOptions(width=1280, height=720, shape=True), 0.0, None)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(cam), "-i", str(pitch),
             "-filter_complex", "[0:v][1:v]hstack=inputs=2:shortest=1", "-c:v", "libx264",
             "-crf", "22", "-preset", "medium", "-pix_fmt", "yuv420p", str(args.o)],
            check=True,
        )
    print(f"Fet: {args.o}")


def _review_command(args):
    from .review.build import build_review
    from .review.server import serve

    folder = args.folder
    meta = json.loads((folder / "match.json").read_text())
    video = args.video or (Path(meta["source_video"]) if meta.get("source_video") else None)
    if video is None or not Path(video).exists():
        raise SystemExit("No trobo el vídeo original: passa'l amb --video")
    start_s = float(meta.get("video_start_s") or 0.0)
    data_path = folder / "review" / "data.json"
    stale = not data_path.exists() or data_path.stat().st_mtime < (folder / "frames.parquet").stat().st_mtime
    if args.rebuild or stale:
        print("Preparant la revisió…")
        data = build_review(folder, Path(video), start_s, args.team)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        data_path.write_text(json.dumps(data), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    serve(
        data_path, Path(video), folder / "review" / "answers.json", args.port, not args.no_browser,
        frames_path=folder / "frames.parquet",
    )


def _extract_command(args):
    if not args.video.is_file():
        raise ValueError(f"Unreadable video: {args.video}")
    from .extract import require_extract

    require_extract()
    from .extract.video import VideoReader

    # Read the video first so an invalid source has one clear diagnostic.
    if args.command == "label-roles":
        from .extract.label_roles_ui import run_label_roles

        with VideoReader(args.video) as reader:
            run_label_roles(reader, args.o, args.at)
        return
    if args.command == "calibrate-fixed":
        from .extract.calibrate_fixed_ui import run_calibrate_fixed

        with VideoReader(args.video) as reader:
            if args.estimate_size:
                from .extract.calibrate_fixed_ui import median_background
                from .extract.fixed_camera import (
                    estimate_pitch_size,
                    load_fixed_calibration,
                )

                ranked = estimate_pitch_size(
                    load_fixed_calibration(args.o), median_background(reader)
                )
                for error, length, width in ranked[:5]:
                    print(f"{length:g} x {width:g} m: landmark error {error:.2f} m")
                return
            run_calibrate_fixed(
                reader, args.o, args.pitch_length, args.pitch_width, args.at
            )
        return
    with VideoReader(args.video, args.start, args.end) as reader:
        if args.command == "calibrate":
            from .extract.calibrate_ui import _run_calibrate

            _run_calibrate(reader, args.o, args.every)
            return
    fps = reader.info.fps
    from .extract.calibration import load_calibration, KeyframeFlowMapper
    from .extract.auto_pitch import KeypointModelMapper
    from .extract.detect import RFDetrDetector, UltralyticsDetector
    from .extract.pipeline import run_extract, ExtractConfig

    fixed_model = None
    if args.fixed_camera:
        from .extract.fixed_camera import (
            FixedCameraMapper,
            fit_fixed_camera,
            load_fixed_calibration,
        )

        fixed_model = fit_fixed_camera(load_fixed_calibration(args.fixed_camera))
        mapper = FixedCameraMapper(fixed_model)
    elif args.calibration:
        mapper = KeyframeFlowMapper(load_calibration(args.calibration))
    else:
        mapper = KeypointModelMapper(args.pitch_weights, args.device)
    if isinstance(mapper, KeyframeFlowMapper) and not __import__("math").isclose(
        mapper.calibration.fps, fps, rel_tol=0.001
    ):
        raise ValueError(
            f"calibration fps {mapper.calibration.fps:g} does not match video fps {fps:g}"
        )
    if args.detector == "ultralytics":
        if args.detector_weights is None:
            raise ValueError("--detector-weights required for ultralytics")
        detector = UltralyticsDetector(args.detector_weights, args.device)
    else:
        detector = RFDetrDetector(
            args.model_size, args.resolution, args.device, weights=args.detector_weights
        )
    if args.tile_size:
        from .extract.detect import TiledDetector

        detector = TiledDetector(detector, tile=args.tile_size)
    cfg = ExtractConfig(
        args.start,
        args.end,
        args.device,
        detector,
        mapper,
        home_attacks=args.home_attacks,
        fixed_camera=fixed_model,
    )
    if args.roles:
        from .extract.role_examples import load_role_examples

        cfg.role_examples = load_role_examples(args.roles)

    def progress(stage, i, n):
        print(f"{stage}: {i}/{n}", flush=True)

    if args.no_cache:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="pitch-replay-") as temp:
            cfg.cache_dir = Path(temp)
            run_extract(args.video, args.o, cfg, progress)
    else:
        run_extract(args.video, args.o, cfg, progress)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command == "demo":
            if args.offline:
                clip = synthetic_clip()
            else:
                try:
                    clip = import_open_data("metrica", 1, end_s=10.0)
                except Exception as exc:
                    print(
                        f"Open data unavailable ({' '.join(str(exc).split())}); using synthetic demo",
                        file=sys.stderr,
                    )
                    clip = synthetic_clip()
            save_clip(clip, args.o)
            if not args.no_view:
                run_viewer(clip)
        elif args.command == "import":
            save_clip(
                import_open_data(args.provider, args.match_id, args.start, args.end),
                args.o,
            )
        elif args.command in ("calibrate", "extract", "calibrate-fixed", "label-roles"):
            _extract_command(args)
        elif args.command == "review":
            _review_command(args)
        elif args.command == "smart-export":
            _smart_export_command(args)
        else:
            dimensions = (
                _size(args.size or ("3840x1080" if args.side_by_side else "1920x1080"))
                if args.command == "render"
                else None
            )
            clip = load_clip(args.folder)
            if args.command == "view":
                run_viewer(
                    clip,
                    RenderOptions(
                        control=args.control, lines=args.lines, labels=args.labels
                    ),
                )
            elif args.command == "audit":
                from .audit import audit, format_report

                result = audit(clip)
                if args.json:
                    args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
                sys.stdout.reconfigure(encoding="utf-8")
                print(format_report(result))
            elif args.command == "stats":
                result = summary(clip)
                print(json.dumps(result, indent=2, allow_nan=False))
                source = result["attack_directions"]["source"]
                print(
                    "Attack directions: "
                    + (
                        "metadata"
                        if source == "metadata"
                        else "inferred"
                        if source
                        else "unknown"
                    ),
                    file=sys.stderr,
                )
            else:
                opts = RenderOptions(
                    width=dimensions[0],
                    height=dimensions[1],
                    trails=args.trails,
                    shape=args.shape,
                    heatmap=args.heatmap,
                    hud=not args.no_hud,
                    labels=args.labels,
                    control=args.control,
                    lines=args.lines,
                )
                render_video(
                    clip,
                    args.o,
                    opts,
                    args.start,
                    args.end,
                    side_by_side=args.side_by_side,
                    video=args.video,
                )
        return 0
    except (ValueError, OSError, RuntimeError, KloppyError) as exc:
        print(f"pitch-replay: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    sys.exit(main())
