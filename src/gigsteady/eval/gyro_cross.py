"""QC before placing: background shake left in a job's outputs, against the camera's true motion from the gyro.

The truth is gyro + IBIS through a calibration pooled over the job's well-tracked shots of the same camera file
(gyro/calib.py), so a close-up whose picture tracking followed a performer is still measured against the camera.
Per shot, over the placed frames [in, out) of the job's analysis (outputs/<name>.json and .csv; render not needed):

  bg_shake_source   true camera path minus its sigma-3 smoothing, RMS, 4K px (what the viewer saw as shot)
  bg_shake_output   the same for true path + the job's correction (what the background does in the output)
  held_shake_*      picture path (+ correction) the same way: what the picture-tracked content does
  bg_step_*         RMS second difference of the background path, 4K px: the frame-to-frame jolt
  disagree_p95      picture step minus true camera step, 95th percentile, 4K px (high: a performer was tracked);
                    over all steps, so higher than the fuser's figure, which uses matched steps only
  held_blur_frac    share of frames smeared by >= 8 px during the exposure but moving under half that in the
                    output ("blur without motion", read as ghosting)
  cross_r2          how well the true path explains the picture (low in close-ups; information only)

A shot fails when the background shakes more than as shot (bg_shake_output > bg_shake_source + 0.5, checked when
bg_shake_source >= 3, the stabilise line), or held_blur_frac > 0.10. Disagreement alone doesn't fail: a fused or
gyro-only path can follow the camera well while the picture follows a performer.
Found on When You Were Young (2026-12-06, docs/KNOWN-ISSUES.md): v0.1.3 shipped A_rec107240 at 10.2 -> 16.6 px.

The truth is the batch's calibration for the camera file (<job>/gyro_cal/) when there is one, else pooled over
the shots checked. held_blur_src_frames are source frame numbers.

usage: gigsteady eval gyro-cross <job> [--out <dir>] [--only NAME ...]
       writes <dir>/gyro_cross.csv (default <job>/report); exit 1 when a shot fails, 2 when nothing was checked.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from .. import io
from ..gyro import cache, calib
from ..gyro.fuse import window
from ..probe import probe
from ..track import picture_steps
from .steady import smooth_rms

BLUR_PX, BLUR_FRAC, WORSE_PX, MIN_SHAKE = 8.0, 0.10, 0.5, 3.0


def shot_data(job: Path, s: dict) -> dict | None:
    rep_path = job / "outputs" / f"{s['name']}.json"
    if not rep_path.exists():
        return None
    rep = json.loads(rep_path.read_text())
    clip = probe(rep["src"])
    if not clip.has_rtmd or rep.get("mode") != "track":
        return None
    start, n = rep["start"], rep["frames"]
    g = io.decode_gray(rep["src"], start, n)
    px = 3840 / g.shape[2]
    sp, good, corr = picture_steps(g)
    del g
    fr = cache.load(rep["src"], start / float(clip.fps) * 1000, (start + n) / float(clip.fps) * 1000)["frames"]
    # the path CSV's "_4k" columns are in source px (analysis px x width/960); bring them to 4K px like the paths
    p = np.array([[float(r["dx_4k"]), float(r["dy_4k"])] for r in csv.DictReader(rep_path.with_suffix(".csv").open())])
    p *= 3840 / clip.width
    return {"name": s["name"], "rep": rep, "fps": clip.fps, "sp": sp, "good": good, "corr": corr, "px": px, "p": p,
            "fit": calib.shot_fit(rep["src"], start, n, clip.fps, sp, good, corr),
            "exp": float(np.nanmedian(fr[:, 1])) * float(clip.fps) / 1000 if len(fr) else float("nan")}


def check(d: dict, cal: "calib.Cal") -> dict:
    rep, px = d["rep"], d["px"]
    t, gy, dI, frame_t = window(rep["src"], rep["start"], rep["frames"], d["fps"])
    Y, ok = d["sp"][1:, :3], np.where(d["good"], d["corr"], 0.0)[1:] >= 0.6
    _, G, r2 = calib.fixed_offset(t, gy, frame_t, dI, cal.M, Y, ok, centre=cal.offset,
                                    s=calib.focal_ratio(rep["src"], rep["start"], rep["frames"], d["fps"], cal.f_ref))
    true = np.vstack([[0, 0], np.cumsum(G[:, :2], 0)]) * px
    pic = np.vstack([[0, 0], np.cumsum(Y[:, :2], 0)]) * px
    a, b = rep["handle_in"], rep["handle_in"] + rep["out"] - rep["in"]
    sl, st = slice(a, b), slice(max(a - 1, 0), b - 1)
    err = np.hypot(*(np.diff(pic, axis=0) - np.diff(true, axis=0))[st].T)
    blur = d["exp"] * np.hypot(*np.diff(pic, axis=0)[st].T)
    held = (blur >= BLUR_PX) & (np.hypot(*np.diff(pic + d["p"], axis=0)[st].T) < 0.5 * blur)
    row = {"name": d["name"], "gyro": rep.get("gyro"), "own_r2": round(d["fit"].get("r2", 0.0), 3),
           "cross_r2": round(float(r2), 3), "bg_shake_source": round(smooth_rms(true[sl]), 2),
           "bg_shake_output": round(smooth_rms((true + d["p"])[sl]), 2),
           "held_shake_source": round(smooth_rms(pic[sl]), 2),
           "held_shake_output": round(smooth_rms((pic + d["p"])[sl]), 2),
           "bg_step_source": round(float(np.sqrt((np.diff(true[sl], 2, axis=0) ** 2).sum(1).mean())), 2),
           "bg_step_output": round(float(np.sqrt((np.diff((true + d["p"])[sl], 2, axis=0) ** 2).sum(1).mean())), 2),
           "disagree_p95": round(float(np.percentile(err, 95)), 1),
           "held_blur_frac": round(float(held.mean()), 3) if np.isfinite(d["exp"]) else None,
           "held_blur_src_frames": " ".join(str(rep["start"] + int(i) + max(a - 1, 0) + 1) for i in np.flatnonzero(held))}
    fails = []
    if row["bg_shake_source"] >= MIN_SHAKE and row["bg_shake_output"] > row["bg_shake_source"] + WORSE_PX:
        fails.append("background shakes more than as shot")
    if row["held_blur_frac"] is not None and row["held_blur_frac"] > BLUR_FRAC:
        fails.append("held blur")
    row["verdict"] = "FAIL: " + "; ".join(fails) if fails else "pass"
    return row


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="gigsteady eval gyro-cross")
    ap.add_argument("job", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--only", nargs="+")
    a = ap.parse_args(argv)
    shots = [s for s in json.loads((a.job / "shots.json").read_text()) if not a.only or s["name"] in a.only]
    data = []
    for s in shots:
        try:
            d = shot_data(a.job, s)
        except (OSError, subprocess.CalledProcessError, ValueError) as e:  # report the shot, check the rest
            print(f"{s['name']}: not checked ({type(e).__name__}: {str(e)[:120]})")
            continue
        if d:
            data.append(d)
    by_src: dict[str, list[dict]] = {}
    for d in data:
        by_src.setdefault(d["rep"]["src"], []).append(d)
    rows = []
    for src, ds in by_src.items():
        # the calibration the shots were analysed with (their reports), else the newest batch file for this
        # camera file, else pooled over the shots checked here
        used = {d["rep"].get("options", {}).get("gyro_cal") for d in ds} - {None}
        files = sorted((a.job / "gyro_cal").glob(f"{Path(src).stem}_*.json"), key=lambda f: f.stat().st_mtime,
                       reverse=True) if (a.job / "gyro_cal").exists() else []
        cal, label = None, None
        for f in ([Path(u) for u in sorted(used)] if len(used) == 1 else []) + files:
            try:
                cal = calib.load(f, src)
            except (OSError, ValueError) as e:
                print(f"{f.name}: unreadable ({e})")
                continue
            if cal is not None:
                label = f.name
                break
        if len(used) > 1:
            print(f"{Path(src).name}: shots were analysed with different calibrations {sorted(used)}")
        if cal is None:
            pooled = calib.pool({d["name"]: d["fit"] for d in ds})
            if pooled is None:
                print(f"{Path(src).name}: no shot calibrates the gyro (own R2 >= {calib.MIN_R2}); not checked")
                continue
            cal = calib.Cal(np.array(pooled["M"]), pooled["offset"], pooled["f_ref"])
            print(f"{Path(src).name}: truth pooled from {pooled['shots']}, r2 {pooled['r2']}")
        else:
            print(f"{Path(src).name}: truth from {label}")
        for d in ds:
            try:
                rows.append(check(d, cal))
            except (OSError, ValueError) as e:
                print(f"{d['name']}: not checked ({type(e).__name__}: {str(e)[:120]})")
                continue
            print(rows[-1], flush=True)
    if not rows:
        return 2
    out = a.out or a.job / "report"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "gyro_cross.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 1 if any(r["verdict"] != "pass" for r in rows) else 0
