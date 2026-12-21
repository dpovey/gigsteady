"""Gyro calibration pooled over a job's shots of one camera file, so a close-up can be checked against the camera.

Per-shot calibration (fuse.calibrate) fits picture steps to gyro + IBIS. In a close-up the picture follows the
performer, not the camera, so the fit is poor (When You Were Young A_rec107240: R2 0.42) and the shot is left
with the picture alone, which pins the performer and moves the background (docs/KNOWN-ISSUES.md, 2026-12-06).
The mapping from gyro to image motion depends on the lens and body, not on the shot. Fitting it on the shots
that track well (own R2 >= MIN_R2) gives the camera's true motion for every shot from that file.

A zoom lens changes the mapping: turning the camera by an angle moves the image in proportion to the focal length.
The calibration is therefore made at one focal length (f_ref) and scaled per step to the shot's (predict()). Only
the pitch and yaw part of dx, dy scales. A roll turns the image by the same angle at any focal length, and an IBIS
shift moves it by the same distance. Files without a focal length, and calibrations from before 0.1.5, aren't scaled.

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

from .fuse import calibrate, focal_mm, interval_angles, window

MIN_R2 = 0.8          # shots that calibrate a camera file
MIN_STEPS = 40        # confidently matched steps needed over all calibrating shots
OFFSET_SPAN = 0.006   # s: a shot using the job calibration searches only this far around its offset


class Cal(NamedTuple):
    M: np.ndarray        # (3 or 6, 3) gyro angles (+ IBIS change) -> image dx, dy, rot per step, analysis px
    offset: float        # s, the calibrating shots' median gyro/video offset
    f_ref: float | None = None   # mm, the focal length M is for; None: not known, never scaled


def design(t, g, frame_t, dI, off) -> np.ndarray:
    """(n-1, 3 or 6) gyro angles (+ IBIS change) per step at offset off; no constant column."""
    X = interval_angles(t, g, frame_t + off)
    return np.column_stack([X, *([dI] if dI is not None else [])])


def step_focal(f: np.ndarray) -> np.ndarray:
    """Focal length per frame (n,) -> per step (n-1,), the mean of the step's two frames."""
    return (f[1:] + f[:-1]) / 2


def focal_ratio(src: str, start: int, n: int, fps: Fraction, f_ref: float | None) -> np.ndarray | None:
    """The shot's focal length over the calibration's, per step (n-1,); None when either isn't known."""
    f = focal_mm(src, start, n, fps) if f_ref else None
    return None if f is None else step_focal(f) / f_ref


def turn_axes(rot_coef: np.ndarray) -> list[int]:
    """The two gyro axes that aren't roll (pitch and yaw, in the sensor's order), from M's rot column: roll is the
    axis that turns the image."""
    roll = int(np.argmax(np.abs(rot_coef[:3])))
    return [i for i in range(3) if i != roll]


def predict(A: np.ndarray, M: np.ndarray, s: np.ndarray | None = None) -> np.ndarray:
    """Image steps (dx, dy, rot) from design rows, with M scaled to s = focal length / f_ref per step."""
    G = A @ M
    if s is not None:
        k = turn_axes(M[:, 2])
        G[:, :2] += (A[:, k] @ M[k, :2]) * (s - 1)[:, None]
    return G


def shot_fit(src: str, start: int, n: int, fps: Fraction, sp: np.ndarray, good: np.ndarray, corr: np.ndarray) -> dict:
    """The shot's own calibration and, at its best offset, its design rows, picture steps and focal length, for the ok
    steps only. The own fit takes the focal length as constant over the shot."""
    t, g, dI, frame_t = window(src, start, n, fps)
    Y, ok = sp[1:, :3], np.where(good, corr, 0.0)[1:] >= 0.6
    if ok.sum() < 20 or len(t) < 100:
        return {"r2": 0.0, "steps": int(ok.sum())}
    r2, off, _ = calibrate(t, g, frame_t, dI, Y, ok)
    A = design(t, g, frame_t, dI, off)[ok]
    f = focal_mm(src, start, n, fps)
    return {"r2": float(r2), "offset": float(off), "steps": int(ok.sum()), "ibis": dI is not None,
            "A": A.tolist(), "Y": Y[ok].tolist(), "focal": None if f is None else step_focal(f)[ok].tolist()}


def pool(fits: dict[str, dict]) -> dict | None:
    """{shot name: shot_fit} for one source file -> {"M", "offset", "shots", "r2", ...} from the shots with
    R2 >= MIN_R2. When shots disagree on whether IBIS data was there, the larger group calibrates. When every shot
    has its focal length, they are brought to their median one ("f_ref") before the fit."""
    use = {k: f for k, f in fits.items() if f.get("r2", 0) >= MIN_R2 and "A" in f}
    if not use:
        return None
    groups = {flag: {k: f for k, f in use.items() if f["ibis"] == flag} for flag in {f["ibis"] for f in use.values()}}
    use = max(groups.values(), key=lambda g: sum(f["steps"] for f in g.values()))
    centred = lambda rows: np.vstack([a - a.mean(0) for a in rows])  # noqa: E731 (each shot has its own bias)
    As = [np.array(f["A"]) for f in use.values()]
    A = centred(As)
    Y = centred([np.array(f["Y"]) for f in use.values()])
    if len(A) < MIN_STEPS:
        return None
    M, *_ = np.linalg.lstsq(A, Y, rcond=None)
    f_ref, focal = None, None
    if all(f.get("focal") for f in use.values()):
        focal = np.concatenate([f["focal"] for f in use.values()])
        f_ref = float(np.median(focal))
        k = turn_axes(M[:, 2])                  # rot doesn't depend on the focal length, so M's rot column stands
        for a, f in zip(As, use.values()):
            a[:, k] *= (np.array(f["focal"]) / f_ref)[:, None]
        A = centred(As)
        M[:, :2] = np.linalg.lstsq(A, Y[:, :2], rcond=None)[0]
    res = Y - A @ M
    r2 = 1 - (res ** 2).sum(0)[:2] / (Y ** 2).sum(0)[:2]
    return {"M": M.tolist(), "offset": float(np.median([f["offset"] for f in use.values()])), "shots": sorted(use),
            "r2": [round(float(v), 3) for v in r2], "steps": len(A), "ibis": next(iter(use.values()))["ibis"],
            "f_ref": f_ref, "focal_range": None if focal is None else [float(focal.min()), float(focal.max())]}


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
            return Cal(np.array(e["M"]), float(e.get("offset", 0.0)), e.get("f_ref"))
    return None


def fixed_offset(t, g, frame_t, dI, M: np.ndarray, Y: np.ndarray, ok: np.ndarray, centre: float | None = None,
                 s: np.ndarray | None = None):
    """Best offset for a fixed M: (offset, gyro image steps (n-1, 3) with the shot's bias, R2 of dx, dy).
    centre: search only centre +- OFFSET_SPAN (the job's offset), since the picture it is fitted on may be mostly
    performer; None searches +-80 ms. s: focal length ratio per step (focal_ratio)."""
    best = None
    offs = (np.arange(-0.08, 0.0801, 0.002) if centre is None
            else centre + np.arange(-OFFSET_SPAN, OFFSET_SPAN + 1e-9, 0.002))
    for off in offs:
        G = predict(design(t, g, frame_t, dI, off), M, s)
        b = (Y[ok] - G[ok]).mean(0)
        e = Y[ok, :2] - G[ok, :2] - b[:2]
        v = Y[ok, :2] - Y[ok, :2].mean(0)
        r2 = 1 - (e ** 2).sum() / max((v ** 2).sum(), 1e-9)
        if best is None or r2 > best[2]:
            best = (off, G + b, r2)
    return best
