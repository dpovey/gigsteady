"""gigsteady: stabilise live-concert footage. Frame numbers are source frames counted from 0; --out is exclusive."""
import argparse
import importlib
import subprocess
import sys
from pathlib import Path

from . import __version__

# group -> command -> (module with main(argv), one line of help). These parse their own arguments.
GROUPS = {
    "check": ("what a finished job left", {
        "shake": ("eval.residual", "each output's shake against its source, measured from the picture"),
        "gyro": ("eval.gyro_cross", "background shake against the camera's recorded motion (Sony gyro)"),
    }),
    "resolve": ("EXPERIMENTAL: shot lists from a DaVinci Resolve timeline, and checks on overlays placed back on it", {
        "shots": ("shotlist", "a shot list from a cut list and an FCPXML export"),
        "cover": ("eval.cover", "how much tighter each cut will be than the editor framed it"),
        "handles": ("eval.handles", "after the cut changes: which outputs still cover it"),
        "boundaries": ("eval.boundaries", "zoom jumps at the edges of overlays in a render"),
        "overlays": ("eval.overlays", "black edges on overlays, and their grade in a render"),
    }),
    "dev": ("EXPERIMENTAL: tools for tuning gigsteady", {
        "shake": ("eval.shake", "measure how much each shot shakes, against an editor's stabilise / leave calls"),
        "review": ("review", "a blinded review page: original against stabilised, or two versions"),
        "gyro-truth": ("eval.gyro_truth", "compare the path planners against gyro truth"),
    }),
}
MOVED = {"shots": "resolve shots", "review": "dev review", "eval gyro-cross": "check gyro",
         "eval shake --job": "check shake", "eval shake": "dev shake", "eval gyro-truth": "dev gyro-truth",
         "eval cover": "resolve cover", "eval handles": "resolve handles", "eval boundaries": "resolve boundaries",
         "eval overlays": "resolve overlays"}


def add_shot_options(p: argparse.ArgumentParser) -> None:
    from .pipeline import Options
    d = Options()
    p.add_argument("--mode", choices=["auto", "lock", "track"], default=d.mode,
                   help="lock: hold a fixed camera still; track: smooth a moving one; auto picks (default)")
    p.add_argument("--handles", type=int, default=d.handles, help="extra frames each side (default %(default)s)")
    p.add_argument("--crop-budget", type=float, default=d.crop_budget,
                   help="track mode: the most it may zoom in (default %(default)s; 0 = no limit, and --smoother gauss)")
    p.add_argument("--smoother", choices=["l1", "gauss"], default=d.smoother)
    p.add_argument("--track-region", choices=["whole", "edges"], default=d.track_region,
                   help="track mode: follow the whole frame, or only its edges (holds a close-up on the background, "
                        "the performer moving as shot)")
    p.add_argument("--zoom", type=float, help="force the output zoom")
    p.add_argument("--fuse", type=int, help="de-blur radius in frames (default 4 in lock mode, 0 = off in track mode)")
    p.add_argument("--fuse-denoise", type=float, default=d.fuse_denoise, help="0 = de-blur only, up to 1 = also denoise")
    p.add_argument("--fuse-contrast", type=float, default=d.fuse_contrast,
                   help="how much a pixel may change before de-blur leaves it alone, against local contrast "
                        "(default %(default)s; lower is safer in haze, 0 = off)")
    p.add_argument("--no-gyro", action="store_true", help="ignore recorded gyro")
    p.add_argument("--gyro-cal", help="a gyro calibration file from an earlier batch (<job>/gyro_cal/*.json)")
    p.add_argument("--cpu", action="store_true", help="don't use the GPU")
    p.add_argument("--min-free-gb", type=float, default=d.min_free_gb,
                   help="refuse to leave the output's disk with less than this (default %(default)s)")


def options(a):
    from .pipeline import Options
    return Options(mode=a.mode, handles=a.handles, crop_budget=a.crop_budget, smoother=a.smoother,
                   track_region=a.track_region, zoom=a.zoom, fuse=a.fuse, fuse_denoise=a.fuse_denoise,
                   fuse_contrast=a.fuse_contrast, gyro="off" if a.no_gyro else "auto", gyro_cal=a.gyro_cal,
                   gpu=not a.cpu, min_free_gb=a.min_free_gb)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gigsteady", description=__doc__)
    ap.add_argument("--version", action="version", version=f"gigsteady {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    p = sub.add_parser("probe", help="what gigsteady sees in a clip")
    p.add_argument("clip")
    p = sub.add_parser("stabilise", aliases=["stabilize"], help="stabilise one shot to ProRes 422 HQ")
    p.add_argument("clip")
    p.add_argument("--in", dest="in_frame", type=int, default=0, help="first frame (default: the clip's first)")
    p.add_argument("--out", dest="out_frame", type=int, help="exclusive (default: the clip's end)")
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--no-render", action="store_true", help="analyse only: write the report and path CSV")
    add_shot_options(p)
    p = sub.add_parser("batch", help="stabilise many shots, several at a time; resumes where it stopped")
    p.add_argument("shots", type=Path, help='shots.json: [{"name", "src", "in", "out"}]')
    p.add_argument("job", type=Path, help="job directory to write")
    p.add_argument("--jobs", type=int, default=2, help="shots at once, about 6 GB of memory each at 4K (default 2)")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--gyro-cal-from", type=Path, help="reuse the gyro calibrations of an earlier job of the same show")
    add_shot_options(p)
    for name, (about, commands) in GROUPS.items():
        lines = "\n".join(f"  {c:<12} {h}" for c, (_, h) in commands.items())
        g = sub.add_parser(name, help=about, description=f"{about}\n\n{lines}\n\nEach has its own --help.",
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        g.add_argument("what", choices=list(commands), metavar="COMMAND")
    return ap


def _clip(path: str):
    from .probe import probe
    try:
        return probe(path)
    except ValueError as e:         # no video in it
        raise SystemExit(str(e)) from None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for old in (" ".join(argv[:n]) for n in (3, 2, 1)):
        if old in MOVED:
            print(f"`gigsteady {old}` is now `gigsteady {MOVED[old]}`", file=sys.stderr)
            return 2
    try:
        if len(argv) > 1 and argv[0] in GROUPS and argv[1] in GROUPS[argv[0]][1]:
            module = GROUPS[argv[0]][1][argv[1]][0]
            return importlib.import_module(f".{module}", __package__).main(argv[2:])
        a = parser().parse_args(argv)
        if a.cmd == "probe":
            print(_clip(a.clip).describe())
        elif a.cmd in ("stabilise", "stabilize"):
            from .pipeline import stabilise
            clip = _clip(a.clip)
            out = a.out_frame if a.out_frame is not None else clip.frames
            if out is None:
                raise SystemExit(f"{a.clip} doesn't say how long it is: give --out")
            stabilise(a.clip, a.in_frame, out, a.output, options(a), render_video=not a.no_render)
        elif a.cmd == "batch":
            from .batch import run_batch
            rows = run_batch(a.shots, a.job, options(a), a.jobs, not a.no_render, a.gyro_cal_from)
            return 0 if all(not r["status"].startswith("failed") for r in rows) else 1
    except FileNotFoundError as e:
        if e.filename in ("ffmpeg", "ffprobe"):
            raise SystemExit("gigsteady needs ffmpeg and ffprobe on the PATH: brew install ffmpeg") from None
        raise SystemExit(f"{e.filename}: no such file" if e.filename else str(e)) from None
    except (IsADirectoryError, NotADirectoryError, FileExistsError, PermissionError) as e:
        raise SystemExit(f"{e.filename}: {e.strerror}" if e.filename else str(e)) from None
    except subprocess.CalledProcessError as e:
        if e.cmd and Path(str(e.cmd[0])).name in ("ffmpeg", "ffprobe"):
            raise SystemExit(f"{Path(e.cmd[0]).name} couldn't read {e.cmd[-1] if e.cmd[0] == 'ffprobe' else 'a source file'}"
                             + (f": {e.stderr.strip()}" if isinstance(e.stderr, str) and e.stderr.strip() else "")) from None
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
