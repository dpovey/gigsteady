"""Gyro calibration pooled over a job's shots of one camera file, so a close-up can be checked against the camera.

Per-shot calibration (fuse.calibrate) fits picture steps to gyro + IBIS. In a close-up the picture follows the
performer, not the camera, so the fit is poor (When You Were Young A_rec107240: R2 0.42) and the shot is left
with the picture alone, which pins the performer and moves the background (docs/KNOWN-ISSUES.md, 2026-12-06).
The mapping from gyro to image motion depends on the lens and body, not on the shot. Fitting it on the shots
that track well (own R2 >= MIN_R2) gives the camera's true motion for every shot from that file.

Batch flow: shot_fit() per shot (one picture-step pass), pool() per source file, written to
<job>/gyro_cal/<file stem>_<hash>.json; each shot's analysis then reads its file's M (load()).
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .fuse import calibrate, interval_angles, window

MIN_R2 = 0.8          # shots that calibrate a camera file
MIN_STEPS = 40        # confidently matched steps needed over all calibrating shots
OFFSET_SPAN = 0.006   # s: a shot using the job calibration searches only this far around its offset

# Assumes one focal length per camera file: a zoom lens moved between shots makes M wrong for the shots that
# didn't calibrate it (they go gyro-only at the wrong scale). The rtmd reader doesn't give the focal length yet, so
# this can't be checked; `gigsteady eval gyro-cross` would show it as background shake left in those shots.


class Cal(NamedTuple):
    M: np.ndarray        # (3 or 6, 3) gyro angles (+ IBIS change) -> image dx, dy, rot per step, analysis px
    offset: float        # s, the calibrating shots' median gyro/video offset


def design(t, g, frame_t, dI, off) -> np.ndarray:
    """(n-1, 3 or 6) gyro angles (+ IBIS change) per step at offset off; no constant column."""
    X = interval_angles(t, g, frame_t + off)
    return np.column_stack([X, *([dI] if dI is not None else [])])


def shot_fit(src: str, start: int, n: int, fps: Fraction, sp: np.ndarray, good: np.ndarray, corr: np.ndarray) -> dict:
    """The shot's own calibration and, at its best offset, its centred design rows and picture steps (ok steps only)."""
    t, g, dI, frame_t = window(src, start, n, fps)
    Y, ok = sp[1:, :3], np.where(good, corr, 0.0)[1:] >= 0.6
    if ok.sum() < 20 or len(t) < 100:
        return {"r2": 0.0, "steps": int(ok.sum())}
    r2, off, _ = calibrate(t, g, frame_t, dI, Y, ok)
    A = design(t, g, frame_t, dI, off)[ok]
    return {"r2": float(r2), "offset": float(off), "steps": int(ok.sum()), "ibis": dI is not None,
            "A": (A - A.mean(0)).tolist(), "Y": (Y[ok] - Y[ok].mean(0)).tolist()}


def pool(fits: dict[str, dict]) -> dict | None:
    """{shot name: shot_fit} for one source file -> {"M", "offset", "shots", "r2", ...} from the shots with
    R2 >= MIN_R2. When shots disagree on whether IBIS data was there, the larger group calibrates."""
    use = {k: f for k, f in fits.items() if f.get("r2", 0) >= MIN_R2 and "A" in f}
    if not use:
        return None
    groups = {flag: {k: f for k, f in use.items() if f["ibis"] == flag} for flag in {f["ibis"] for f in use.values()}}
    use = max(groups.values(), key=lambda g: sum(f["steps"] for f in g.values()))
    A = np.vstack([np.array(f["A"]) for f in use.values()])
    Y = np.vstack([np.array(f["Y"]) for f in use.values()])
    if len(A) < MIN_STEPS:
        return None
    M, *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = Y - A @ M
    r2 = 1 - (res ** 2).sum(0)[:2] / (Y ** 2).sum(0)[:2]
    return {"M": M.tolist(), "offset": float(np.median([f["offset"] for f in use.values()])), "shots": sorted(use),
            "r2": [round(float(v), 3) for v in r2], "steps": len(A), "ibis": next(iter(use.values()))["ibis"]}


def load(path: str | Path | None, src: str) -> Cal | None:
    """The pooled calibration for this source file, or None (no path, or none for this file; source paths compare
    resolved). A path given but missing is an error, so a mistyped --gyro-cal can't silently turn it off."""
    if not path:
        return None
    if not Path(path).exists():
        raise FileNotFoundError(f"gyro calibration {path} not found")
    want = os.path.realpath(src)
    for k, e in json.loads(Path(path).read_text()).items():
        if os.path.realpath(k) == want and e and e.get("M") is not None:
            return Cal(np.array(e["M"]), float(e.get("offset", 0.0)))
    return None


def fixed_offset(t, g, frame_t, dI, M: np.ndarray, Y: np.ndarray, ok: np.ndarray, centre: float | None = None):
    """Best offset for a fixed M: (offset, gyro image steps (n-1, 3) with the shot's bias, R2 of dx, dy).
    centre: search only centre +- OFFSET_SPAN (the job's offset), since the picture it is fitted on may be mostly
    performer; None searches +-80 ms."""
    best = None
    offs = (np.arange(-0.08, 0.0801, 0.002) if centre is None
            else centre + np.arange(-OFFSET_SPAN, OFFSET_SPAN + 1e-9, 0.002))
    for off in offs:
        G = design(t, g, frame_t, dI, off) @ M
        b = (Y[ok] - G[ok]).mean(0)
        e = Y[ok, :2] - G[ok, :2] - b[:2]
        v = Y[ok, :2] - Y[ok, :2].mean(0)
        r2 = 1 - (e ** 2).sum() / max((v ** 2).sum(), 1e-9)
        if best is None or r2 > best[2]:
            best = (off, G + b, r2)
    return best
