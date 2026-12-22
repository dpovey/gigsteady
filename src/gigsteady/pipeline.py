"""One shot end to end: decode, choose the mode, analyse, render, write the sidecar report.

Auto mode: lock when the shot registers to a fixed reference (>= 80% of frames, median correlation >= 0.5) and the
lock correction stays within 40 px at 4K (scaled with width); a bigger correction means a deliberate pan or tilt
that locking would fight. Otherwise track mode.

Output is written to `<out>.partial.mov` and renamed when complete, with `<out>.json` beside it (report and a hash
of the parameters); a batch resume trusts an output only when both are there and the hash matches.
"""
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import __version__, io
from .lock import analyse_lock
from .probe import probe
from .progress import Progress
from .track import analyse_track
from .warp import needed_zoom, output_matrices, warp_cpu

MOVED_PX_4K = 40.0
PRORES_HQ_GB_PER_MIN_4K = 5.5   # 4K25 422 HQ is ~730 Mb/s: per 1,500 frames


@dataclass
class Options:
    mode: str = "auto"            # auto | lock | track
    handles: int = 25
    crop_budget: float = 1.10     # track mode (0 = no limit)
    smoother: str = "l1"          # l1 | gauss
    track_region: str = "whole"   # whole | edges: what track mode matches on (track.analyse_track)
    zoom: float | None = None     # force the output zoom
    fuse: int | None = None       # None = auto (4 in lock mode, off in track), 0 = off
    fuse_sharp: float = 8.0
    fuse_denoise: float = 0.0
    fuse_tau: float = 0.06
    fuse_min_gain: float = 0.05
    fuse_contrast: float = 0.4   # moving gate vs local contrast (0 = off): stops haze ghosts, docs/troubleshooting.md
    gyro: str = "auto"            # auto | off
    gyro_cal: str | None = None   # job gyro calibration (gyro/calib.py); batch sets <job>/gyro_cal/<stem>_<hash>.json
    gpu: bool = True
    encoder: str = "prores_videotoolbox"
    min_free_gb: float = 25.0     # refuse a write that would leave the output's disk with less

    def key(self) -> str:
        """Resume key: the options plus the code version (an output from older code is never "done"). The gyro
        calibration counts by its content, not its path, so the same job reached by another path still resumes."""
        d = asdict(self)
        del d["min_free_gb"]     # says where a render may go, not what it is
        if d["gyro_cal"] and Path(d["gyro_cal"]).exists():
            d["gyro_cal"] = hashlib.sha1(Path(d["gyro_cal"]).read_bytes()).hexdigest()
        return hashlib.sha1(json.dumps({**d, "version": __version__}, sort_keys=True).encode()).hexdigest()[:12]


def check_disk(out: Path, n_frames: int, clip, min_free_gb: float) -> None:
    """Refuse a write that would leave the disk it goes to with less than min_free_gb."""
    est = n_frames / (25 * 60) * PRORES_HQ_GB_PER_MIN_4K * (clip.width * clip.height) / (3840 * 2160)  # per frame
    free = shutil.disk_usage(out.parent).free / 1e9
    if free - est < min_free_gb:
        raise SystemExit(f"{out.name} needs about {est:.1f} GB and {out.parent} has {free:.0f} GB free, which would leave "
                         f"less than {min_free_gb:g} GB. Write to another disk, or lower --min-free-gb.")


def check_memory(n_frames: int, clip, jobs: int = 1) -> None:
    """Refuse a range whose analysis frames, held together, would take over half the Mac's memory, shared between the
    shots running at once."""
    w, h = io.analysis_size(clip)
    need, have = n_frames * w * h / 1e9, os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    if need > have / 2 / jobs:
        fewer = f" for {jobs} shots at a time" if jobs > 1 else ""
        raise SystemExit(f"{n_frames} frames at once need about {need:.0f} GB of memory and this Mac has {have:.0f}{fewer}. "
                         f"Stabilise it in parts{', or lower --jobs' if jobs > 1 else ' with --in and --out'}.")


def analyse(src: str, start: int, n: int, opt: Options) -> dict:
    """Mode choice and correction path. Returns a dict with p (n,4), mode, and report fields."""
    clip = probe(src)
    g = io.decode_gray(src, start, n)
    fuse_steps = None
    if opt.mode != "lock" and opt.gyro != "off" and clip.has_rtmd:
        from .gyro import calib
        from .gyro.fuse import gyro_fuser  # step 6
        cal = calib.load(opt.gyro_cal, src)
        fuse_steps = lambda: gyro_fuser(src, start, n, clip.fps, cal=cal,  # noqa: E731 (track mode only)
                                        px_4k=3840 / g.shape[2])
    a = analyse_gray(g, clip.width, clip.height, opt, fuse_steps)
    if a["mode"] == "track" and clip.has_rtmd and opt.gyro != "off":
        a["report"].update(held_blur(src, start, n, clip.fps, a, 3840 / g.shape[2]))
    return a


def analyse_gray(g: np.ndarray, width: int, height: int, opt: Options, fuse_steps=None) -> dict:
    """analyse() on frames already decoded to analysis-size luma (n, h, w) uint8, for a full frame of width x height.
    fuse_steps: None, or a callable giving the gyro steps."""
    k = width / g.shape[2]
    scale = width / 3840
    rep: dict = {}
    picture = None
    mode = opt.mode
    if mode != "track":
        r = analyse_lock(g)
        moved = max(np.ptp(r.p[:, 0]), np.ptp(r.p[:, 1])) * k > MOVED_PX_4K * scale
        rep.update(lock_matched=round(float(r.good.mean()), 3), lock_median_corr=round(float(np.median(r.corr)), 3),
                   lock_range_px=round(float(max(np.ptp(r.p[:, 0]), np.ptp(r.p[:, 1])) * k), 1),
                   lighting_states=np.bincount(r.states).tolist())
        if mode == "auto" and (r.good.mean() < 0.8 or np.median(r.corr) < 0.5 or moved):
            rep["lock_rejected"] = "moved" if moved else "registration"
            mode = "track"
        else:
            mode = "lock"
            p, good, corr = r.p, r.good, r.corr
    if mode == "track":
        t = analyse_track(g, k, width, height, budget=opt.crop_budget, smoother=opt.smoother, region=opt.track_region,
                          fuse_steps=fuse_steps() if fuse_steps else None)
        p, good, corr = t.p, t.good, t.corr
        rep.update(t.report)
        if opt.track_region != "whole":
            rep["track_region"] = opt.track_region
        picture = t.picture
    rep.update(mode=mode, matched=round(float(good.mean()), 3), median_corr=round(float(np.median(corr)), 3))
    return {"p": p, "good": good, "corr": corr, "k": k, "mode": mode, "report": rep, "picture": picture}


BLUR_PX_4K = 8.0   # smear (4K px) that reads as soft at full screen


def held_blur(src: str, start: int, n: int, fps, a: dict, px_4k: float) -> dict:
    """Blur without motion: frames whose picture content is smeared by at least BLUR_PX_4K during the exposure
    (exposure fraction x its source step) but moves less than half that in the output. Reported, not corrected:
    it is the "ghosting" of a held close-up (docs/troubleshooting.md). Uses the rtmd exposure time."""
    from .gyro import cache
    from .track import camera_path
    sp = a.get("picture")
    try:
        fr = cache.load(src, start / float(fps) * 1000, (start + n) / float(fps) * 1000)["frames"]
        exp = float(np.nanmedian(fr[:, 1])) * float(fps) / 1000
    except (OSError, ValueError, subprocess.CalledProcessError):
        return {}
    if sp is None or not np.isfinite(exp):
        return {}
    pic = camera_path(sp)[:, :2]
    src_step = np.hypot(*np.diff(pic, axis=0).T) * px_4k
    out_step = np.hypot(*np.diff(pic + a["p"][:, :2], axis=0).T) * px_4k
    blur = exp * src_step
    held = (blur >= BLUR_PX_4K) & (out_step < 0.5 * blur)
    return {"exposure_frac": round(exp, 3), "held_blur_steps": held.astype(int).tolist()}


def make_fuser(mode: str, opt: Options):
    radius = opt.fuse if opt.fuse is not None else (4 if mode == "lock" else 0)
    if not radius:
        return None
    args = (radius, opt.fuse_sharp, opt.fuse_denoise, opt.fuse_tau, opt.fuse_min_gain, opt.fuse_contrast)
    if opt.gpu:
        from .gpu import FuserGPU
        return FuserGPU(*args)
    from .fuse_cpu import Fuser
    return Fuser(*args)


def render(src: str, start: int, n: int, A: np.ndarray, out: Path, fuser=None, gpu: bool = False,
           encoder: str = "prores_videotoolbox") -> None:
    clip = probe(src)
    w = io.ProResWriter(str(out), clip.width, clip.height, clip.fps, io.output_timecode(clip, start), encoder=encoder)
    radius = fuser.radius if fuser else 0
    if gpu:
        from . import gpu as G
    frames, say = io.read_rgb48(src, start, n), Progress("rendering", n)
    try:
        for j in range(n + radius):
            if j < n:
                f = next(frames)
                wf = G.warp_full(G.upload(f), A[j]) if gpu else warp_cpu(f, A[j])
                if fuser:
                    fuser.add(j, wf)
                else:
                    w.write(G.download(wf) if gpu else wf)
            t = j - radius
            if fuser and t >= 0:
                o = fuser.output(t)
                w.write(G.download(o) if gpu else o)
                fuser.drop_before(t - radius + 1)
            say.update(min(j + 1, n))
    except BaseException:
        frames.close()
        try:
            w.close()
        except Exception:  # keep the original error, not the encoder's complaint about a short stream
            pass
        raise
    frames.close()
    w.close()
    say.done()
    if w.count != n:
        raise RuntimeError(f"wrote {w.count} frames, expected {n}")


def stabilise(src: str, in_frame: int, out_frame: int, out: Path, opt: Options | None = None,
              log=print, render_video: bool = True, jobs: int = 1) -> dict:
    """Stabilise source frames [in_frame, out_frame) plus handles (clamped at the file's ends) into `out`.
    jobs: how many of these run at once, for the memory check."""
    t0, opt = time.time(), opt or Options()
    if out_frame <= in_frame:
        raise SystemExit(f"--out {out_frame} must be after --in {in_frame} (it is exclusive)")
    clip = probe(src)
    if clip.varies:
        raise SystemExit(f"{src} has a variable frame rate. Make a copy at a constant one first: "
                         f"ffmpeg -i {Path(src).name} -vf fps={clip.fps} -c:v prores_ks -profile:v 3 constant.mov")
    if clip.frames and in_frame >= clip.frames:
        raise SystemExit(f"--in {in_frame} is past the end of {src} ({clip.frames} frames)")
    total = clip.frames or out_frame + opt.handles
    start = max(0, in_frame - opt.handles)
    end = min(total, out_frame + opt.handles)
    n = end - start
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() != ".mov":
        raise SystemExit(f"-o {out.name}: the output is ProRes, so name it .mov")
    partial = out.with_name(out.stem + ".partial" + out.suffix)
    if any(f.exists() and f.samefile(src) for f in (out, partial)):
        raise SystemExit(f"-o {out} would overwrite the source: write somewhere else")
    check_memory(n, clip, jobs)
    if render_video:
        check_disk(out, n, clip, opt.min_free_gb)
    say = Progress("analysing", n)
    a = analyse(src, start, n, opt)
    say.done()
    held = a["report"].pop("held_blur_steps", None)
    if held is not None:  # count over [in, out) only: the handles aren't seen
        a_, b_ = in_frame - start, out_frame - start
        a["report"]["held_blur_frames"] = int(sum(held[max(a_ - 1, 0):b_ - 1]))
    zoom = opt.zoom or needed_zoom(a["p"], a["k"], clip.width, clip.height)
    A = output_matrices(a["p"], a["k"], zoom, clip.width, clip.height)
    t1 = time.time()
    use_gpu = opt.gpu and _gpu_ok()
    fuser = None
    if render_video:
        fuser = make_fuser(a["mode"], replace(opt, gpu=use_gpu))
        render(src, start, n, A, partial, fuser, use_gpu, opt.encoder)
        os.replace(partial, out)
    rep = {"src": src, "in": in_frame, "out": out_frame, "start": start, "end": end,
           "handle_in": in_frame - start, "handle_out": end - out_frame, "frames": n,
           "fps": f"{clip.fps.numerator}/{clip.fps.denominator}", "zoom": zoom, **a["report"],
           "fusion": getattr(fuser, "stats", None), "gpu": use_gpu,
           "analysis_s": round(t1 - t0, 1), "render_s": round(time.time() - t1, 1),
           "options": asdict(opt), "options_key": opt.key(), "version": __version__,
           "output": str(out) if render_video else None}
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    path_csv(out.with_suffix(".csv"), a, start, 3840 / clip.width)
    log(f"{out.name}: {a['mode']} zoom {zoom} matched {rep['matched']:.0%} "
        f"fusion {rep['fusion']} in {rep['analysis_s'] + rep['render_s']:.0f}s")
    return rep


def path_csv(path: Path, a: dict, start: int, to_4k: float) -> None:
    k = a["k"] * to_4k
    with path.open("w") as fh:
        fh.write("frame,dx_4k,dy_4k,rot_deg,scale,ecc_corr,matched\n")
        for i, (q, gd, c) in enumerate(zip(a["p"], a["good"], a["corr"])):
            fh.write(f"{start + i},{q[0] * k:.2f},{q[1] * k:.2f},{np.degrees(q[2]):.4f},{q[3]:.5f},{c:.4f},{int(gd)}\n")


def _gpu_ok() -> bool:
    try:
        import torch
        return torch.backends.mps.is_available()
    except ImportError:
        return False
