"""Many shots, N at a time, each in its own process.

shots.json: [{"name", "src", "in", "out"}] (source frames, out exclusive), or the prototype's
[{"name", "src", "start", "n"}] (start, start+n; handles default to 0 for those, as the prototype had none).

Job directory: <job>/outputs/<name>.mov (+ .json report, .csv path), <job>/logs/<name>.log, <job>/results.csv.
Resume: a shot is skipped when its report exists with the same options key (and its .mov, when rendering);
anything else is redone, and stale .partial files are removed first. The last line printed is
"GIGSTEADY BATCH DONE ok=.. failed=.. skipped=.. in ..s".
Gyro calibration (gyro/calib.py): unless the gyro is off, lock mode is forced or a calibration is given, a first
pass measures each shot's picture steps and gyro fit (cached in <job>/gyro_fits/), pools the well-tracked shots per
camera file, and writes one <job>/gyro_cal/<file stem>_<hash>.json per camera file (named by its content). Each
shot runs with its own file's calibration, so a changed calibration re-runs only that camera file's shots.
gyro_cal_from: an earlier job of the same song (a re-render of a few shots): each camera file with a calibration in
<that job>/gyro_cal/ uses it, copied into this job, so one or two shots aren't calibrated on their own; the others
are calibrated here.
Memory: each job peaks at ~3 GB RSS plus 1-2 GB GPU memory at 4K (SD_unstab_308139: 3.0 GB).
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .pipeline import Options

FIELDS = ["name", "status", "mode", "zoom", "matched", "lighting_states", "smoother", "sigma", "gyro", "gyro_cal",
          "disagree_p95_4k", "held_blur_frames", "fused",
          "frames", "src", "in", "out", "handle_in", "handle_out", "seconds", "output", "error"]


def load_shots(path: Path) -> list[dict]:
    shots = json.loads(Path(path).read_text())
    out = []
    for s in shots:
        if "in" in s:
            out.append({"name": s["name"], "src": s["src"], "in": int(s["in"]), "out": int(s["out"]),
                        "handles": s.get("handles")})
        else:
            out.append({"name": s["name"], "src": s["src"], "in": int(s["start"]), "out": int(s["start"]) + int(s["n"]),
                        "handles": s.get("handles", 0)})
    return out


def with_source_rows(shots: list[dict], shots_file: Path) -> list[dict]:
    """The job's shots.json: each shot beside everything else its row said (zoom, record range, item, parts), which
    manifest.py and eval shake --job read."""
    return [{**row, **s} for row, s in zip(json.loads(Path(shots_file).read_text()), shots)]


def calibrate_job(shots: list[dict], job: Path, opt: Options, jobs: int = 3) -> dict[str, str]:
    """{source file: its gyro calibration file} for the camera files that have one."""
    from . import __version__, io
    from .gyro import calib
    from .probe import probe
    from .track import picture_steps
    d = job / "gyro_fits"
    d.mkdir(parents=True, exist_ok=True)

    def fit(s: dict) -> tuple[str, str, dict] | None:
        try:
            return _fit(s)
        except (OSError, subprocess.CalledProcessError, ValueError) as e:  # unreadable shot: its own run reports it
            print(f"gyro calibration: {s['name']} skipped ({type(e).__name__}: {str(e)[:120]})", flush=True)
            return None

    def _fit(s: dict) -> tuple[str, str, dict] | None:
        clip = probe(s["src"])
        if not clip.has_rtmd:
            return None
        handles = opt.handles if s["handles"] is None else s["handles"]
        start = max(0, s["in"] - handles)
        end = min(clip.frames or s["out"] + handles, s["out"] + handles)
        key = {"src": s["src"], "start": start, "end": end, "version": __version__}
        f = d / f"{s['name']}.json"
        if f.exists():
            cached = json.loads(f.read_text())
            if cached.get("key") == key and not _focal_now(cached["fit"], s["src"], start, end - start, clip.fps):
                return s["src"], s["name"], cached["fit"]
        g = io.decode_gray(s["src"], start, end - start)
        sp, good, corr = picture_steps(g)
        del g
        try:
            r = calib.shot_fit(s["src"], start, end - start, clip.fps, sp, good, corr)
        except OSError as e:  # no gyro for this range: cached as r2 0, so a resume doesn't decode it again
            r = {"r2": 0.0, "error": str(e)[:200]}
        f.write_text(json.dumps({"key": key, "fit": r}))
        return s["src"], s["name"], r

    by_src: dict[str, dict] = {}
    with ThreadPoolExecutor(jobs) as pool:
        for res in pool.map(fit, shots):
            if res:
                by_src.setdefault(res[0], {})[res[1]] = res[2]
    rtmd_srcs = {s["src"] for s in shots if _has_rtmd(s["src"])}
    for src in sorted(rtmd_srcs - set(by_src)):
        print(f"WARNING gyro calibration: every shot of {Path(src).name} was skipped; its close-ups run without one",
              flush=True)
    out = {src: calib.pool(fits) for src, fits in by_src.items()}
    for src, cal in out.items():
        lack = [k for k in cal["shots"] if not by_src[src][k].get("focal")] if cal and not cal["f_ref"] else []
        if lack and len(lack) < len(cal["shots"]):
            print(f"WARNING gyro calibration {Path(src).name}: no focal length for {lack}, so it isn't scaled to any "
                  "shot's", flush=True)
    for src, fits in by_src.items():
        print(f"gyro calibration {Path(src).name}: " + (f"from {out[src]['shots']} r2 {out[src]['r2']}" if out[src] else
              "none (no shot with own R2 >= %.1f)" % calib.MIN_R2) + " | own r2 " +
              " ".join(f"{k}={v.get('r2', 0):.2f}" for k, v in sorted(fits.items())), flush=True)
    paths = {}
    for src, cal in out.items():
        if not cal:
            continue
        text = json.dumps({src: cal}, indent=1, sort_keys=True)
        (job / "gyro_cal").mkdir(exist_ok=True)
        path = job / "gyro_cal" / f"{Path(src).stem}_{hashlib.sha1(text.encode()).hexdigest()[:8]}.json"
        path.write_text(text)
        paths[src] = str(path)
    return paths


def _focal_now(fit: dict, src: str, start: int, n: int, fps) -> bool:
    """A cached fit made without the focal length (gs-gyro not rebuilt then) that can have it now: fit it again."""
    from .gyro.fuse import focal_mm
    return "A" in fit and not fit.get("focal") and focal_mm(src, start, n, fps) is not None


def _focal_came(rep: dict) -> bool:
    """A shot run on an unscaled calibration for want of its focal length, which can be read now: run it again."""
    from fractions import Fraction
    from .gyro.fuse import focal_mm
    return (rep.get("focal_ratio") == "unknown"
            and focal_mm(rep["src"], rep["start"], rep["frames"], Fraction(rep["fps"])) is not None)


def _has_rtmd(src: str) -> bool:
    from .probe import probe
    try:
        return probe(src).has_rtmd
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False


def job_cals(job: Path) -> dict[str, str]:
    """{source file: calibration file} from an earlier job's gyro_cal/ (one file per camera file, {src: cal}); keys
    are resolved paths. A job resumed with more shots leaves an older calibration beside the newer: the one its output
    reports name is taken, and when they don't settle it, that is an error."""
    used = {Path((json.loads(r.read_text()).get("options") or {}).get("gyro_cal") or "").name
            for r in (Path(job) / "outputs").glob("*.json")} - {""}
    files = sorted((Path(job) / "gyro_cal").glob("*.json"))
    if not files:
        raise SystemExit(f"{job}: no gyro_cal/*.json to reuse")
    found: dict[str, list[Path]] = {}
    for f in files:
        for src, cal in json.loads(f.read_text()).items():
            if cal:
                found.setdefault(os.path.realpath(src), []).append(f)
    out = {}
    for src, fs in found.items():
        fs = [f for f in fs if f.name in used] or fs
        if len(fs) > 1:
            raise SystemExit(f"{job}/gyro_cal: {Path(src).name} has two calibrations ({', '.join(f.name for f in fs)}); "
                             "pass the one to use with --gyro-cal")
        out[src] = str(fs[0])
    return out


def run_batch(shots_file: Path, job: Path, opt: Options, jobs: int = 3, render: bool = True,
              gyro_cal_from: Path | None = None) -> list[dict]:
    from .cli import option_args
    shots = load_shots(shots_file)
    if gyro_cal_from and (opt.gyro_cal or opt.gyro == "off" or opt.mode == "lock"):
        raise SystemExit("--gyro-cal-from has no effect with --gyro-cal, --no-gyro or --mode lock")
    reuse = job_cals(gyro_cal_from) if gyro_cal_from else {}      # refusals come before anything is written
    (job / "outputs").mkdir(parents=True, exist_ok=True)
    (job / "logs").mkdir(parents=True, exist_ok=True)
    sj = job / "shots.json"           # a resume with more or changed shots updates their rows and keeps the others
    rows = {s["name"]: s for s in json.loads(sj.read_text())} if sj.exists() else {}
    for s in with_source_rows(shots, shots_file):
        rows[s["name"]] = {**rows.get(s["name"], {}), **s}
    sj.write_text(json.dumps(list(rows.values()), indent=1))
    cals: dict[str, str] = {}
    if opt.gyro != "off" and opt.mode != "lock" and not opt.gyro_cal:
        cals = {s["src"]: reuse[os.path.realpath(s["src"])] for s in shots if os.path.realpath(s["src"]) in reuse}
        for src, f in sorted(cals.items()):
            kept = job / "gyro_cal" / Path(f).name      # copied, so this job can be the source for the next one
            kept.parent.mkdir(exist_ok=True)
            if not kept.exists():
                shutil.copyfile(f, kept)
            cals[src] = str(kept)
            print(f"gyro calibration {Path(src).name}: reused {f}", flush=True)
        rest = [s for s in shots if s["src"] not in cals]
        if rest:
            cals.update(calibrate_job(rest, job, opt, jobs))

    def run(s: dict) -> dict:
        out = job / "outputs" / f"{s['name']}.mov"
        rep_path = out.with_suffix(".json")
        handles = opt.handles if s["handles"] is None else s["handles"]
        so = Options(**{**opt.__dict__, "gyro_cal": opt.gyro_cal or cals.get(s["src"])})
        clean = option_args(so)
        key = Options(**{**so.__dict__, "handles": handles}).key()
        row = {"name": s["name"], "src": s["src"], "in": s["in"], "out": s["out"]}
        if rep_path.exists() and (out.exists() or not render):
            rep = json.loads(rep_path.read_text())
            same_shot = (rep.get("src"), rep.get("in"), rep.get("out")) == (s["src"], s["in"], s["out"])
            if same_shot and rep.get("options_key") == key and (rep.get("output") is not None) == render \
                    and not _focal_came(rep):
                return {**row, **summary(rep), "status": "skipped"}
        for stale in (out.with_name(out.stem + ".partial.mov"), out if render else None, rep_path):
            if stale and stale.exists():
                stale.unlink()
        t0 = time.time()
        cmd = [sys.executable, "-m", "gigsteady.cli", "stabilise", s["src"], "--in", str(s["in"]), "--out",
               str(s["out"]), "-o", str(out), "--handles", str(handles), *clean, *([] if render else ["--no-render"])]
        with (job / "logs" / f"{s['name']}.log").open("w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0 and rep_path.exists():
            return {**row, **summary(json.loads(rep_path.read_text())), "status": "ok",
                    "seconds": round(time.time() - t0, 1)}
        tail = (job / "logs" / f"{s['name']}.log").read_text().strip().splitlines()[-1:] or [""]
        return {**row, "status": f"failed rc={rc}", "error": tail[0][:200], "seconds": round(time.time() - t0, 1)}

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(jobs) as pool:
        futs = [pool.submit(run, s) for s in shots]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            print(f"[{i}/{len(shots)}] {r['name']}: {r['status']} {r.get('mode', '')} zoom={r.get('zoom', '')} "
                  f"fused={r.get('fused', '')} {r.get('seconds', '')}s (elapsed {time.time() - t0:.0f}s)", flush=True)
    order = {s["name"]: i for i, s in enumerate(shots)}
    rows.sort(key=lambda r: order[r["name"]])
    with (job / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    c = lambda p: sum(r["status"].startswith(p) for r in rows)  # noqa: E731
    print(f"GIGSTEADY BATCH DONE ok={c('ok')} failed={c('failed')} skipped={c('skipped')} in {time.time() - t0:.0f}s",
          flush=True)
    return rows


def summary(rep: dict) -> dict:
    fu = rep.get("fusion") or {}
    return {"mode": rep.get("mode"), "zoom": rep.get("zoom"), "matched": rep.get("matched"),
            "lighting_states": rep.get("lighting_states"), "smoother": rep.get("smoother"), "sigma": rep.get("sigma"),
            "gyro": rep.get("gyro"), "gyro_cal": rep.get("gyro_cal"), "disagree_p95_4k": rep.get("disagree_p95_4k"),
            "held_blur_frames": rep.get("held_blur_frames"), "fused": fu.get("fused"), "frames": rep.get("frames"),
            "handle_in": rep.get("handle_in"), "handle_out": rep.get("handle_out"), "output": rep.get("output"),
            "seconds": round(rep.get("analysis_s", 0) + rep.get("render_s", 0), 1)}
