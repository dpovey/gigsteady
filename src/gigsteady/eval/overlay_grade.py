"""The grade on placed overlays, checked on pixels: each graded overlay in a timeline render with the overlay track
on, against its stabilised output frame under the CDL, warped by the overlay's placed transform.

Until now overlay grades were checked by API read-back only (GetCDL after the placer set it). A read-back says what
the node holds, not what renders. The V1 verify (gigstills grade-cdl verify) can't see overlays: it runs with the
overlay track off, because the overlays aren't in its prediction.

Per overlay, a few record frames inside it (FRAMES, edges excluded). For each: the render's frame; the output frame
that sits there (place_start + record - record_start); the prediction = the CDL on that output frame (ASC CDL,
clamp then power then saturation on Rec.709 code values, as gigstills.cdl.apply and Resolve), then the placed
transform (zoom and rotation about the centre, pan right, tilt up; eval.overlays.placed); and the control = the same
without the CDL. Both are compared with the render at the render's size (capped at ANALYSIS), over the frame less a
BORDER margin, as mean absolute difference in 0-1:

Pixels whose output frame is clipped (any channel at CLIP or over) are left out, and so is every analysis pixel they
reach: the decoded frame stops at 1.0, while Resolve grades the real value above it, so a CDL that lowers the highlights
renders them brighter than predicted. Each row gives the share left out (clipped_share). An overlay with less than
MIN_KEEP of every sampled frame left is reported "not checked".

- vs_prediction over TOL fails (the render isn't the graded overlay: a wrong CDL, zoom, frame or source);
- when the CDL's own effect (prediction against control) is at least NOISE and the render is closer to the control
  than to the prediction, it fails as "CDL did not land" (CopyGrades dropping the CDL looks exactly like this);
- a CDL whose effect is under NOISE passes as "at noise": it matches, but can't be told from no CDL.

Only CDL-only grades are predicted: an overlay whose place record shows a LUT or more than one node is reported
"not checked". The CDL comes from the gigstills apply list (``--apply-list``: the row whose item contains the overlay), else from the
place state's read-back (``cdl``). An overlay with neither, or an identity CDL, is checked as ungraded (vs_ungraded
only). The render must be look off (the CDL prediction has no look) and start at record frame ``--record-in``.

usage: gigsteady eval overlays <job> --grade-render <render> --record-in N --state <place state> [--apply-list <list>]
                               [--only NAME ...] [--frames 3] [--out <dir>]
       writes overlay_grade.json (default <job>/report); exit 1 when an overlay fails, 2 when nothing was checked.
Check the weakest locks first, e.g. --only A_rec23875 A_rec24528 on Immigrant Song.
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from .overlays import grab, placed, probe

FRAMES = 3
TOL = 0.01                   # the V1 verify's tolerance (gigstills grade-cdl verify)
NOISE = 0.004                # a CDL effect under this can't be told from encoder noise in an H.264 render
BORDER = 0.03                # margin left out of the comparison (warp edges, scaler ringing)
ANALYSIS = (960, 540)
CLIP = 0.99                  # an output-frame channel at or over this is clipped (as gigstills grade-cdl verify)
MIN_KEEP = 0.05              # least share of a frame left to compare once the clipped pixels are out
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
IDENT_KEY = ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0,))


def cdl_numbers(c: dict) -> tuple:
    """(slope, offset, power, (saturation,)) from a SetCDL/GetCDL dict (strings or numbers)."""
    tri = lambda v: tuple(float(x) for x in str(v).split())
    return tri(c["Slope"]), tri(c["Offset"]), tri(c["Power"]), (float(c["Saturation"]),)


def is_identity(c: dict | None) -> bool:
    return c is None or all(abs(a - b) < 5e-4 for x, y in zip(cdl_numbers(c), IDENT_KEY) for a, b in zip(x, y))


def cdl_apply(rgb: np.ndarray, c: dict) -> np.ndarray:
    """ASC CDL on float RGB 0-1: clamp(in * slope + offset) ** power, then saturation about Rec.709 luma."""
    s, o, p, (sat,) = cdl_numbers(c)
    out = np.clip(rgb * np.float32(s) + np.float32(o), 0.0, 1.0) ** np.float32(p)
    if abs(sat - 1.0) > 1e-6:
        y = (out @ LUMA)[..., None]
        out = np.clip(y + (out - y) * np.float32(sat), 0.0, 1.0)
    return out.astype(np.float32)


def to_float(img16: np.ndarray) -> np.ndarray:
    return img16.astype(np.float32) / 65535


def shrink(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2
    return img if img.shape[1::-1] == tuple(size) else cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def inner(a: np.ndarray, border: float = BORDER) -> np.ndarray:
    h, w = a.shape[:2]
    y, x = int(h * border), int(w * border)
    return a[y:h - y, x:w - x]


def mad(a: np.ndarray, b: np.ndarray, keep: np.ndarray | None = None, border: float = BORDER) -> float:
    """Mean absolute difference inside the border, over the pixels in ``keep`` (HxW bool; None: all)."""
    d = np.abs(inner(a, border) - inner(b, border))
    return float((d if keep is None else d[inner(keep, border)]).mean())


def unclipped(src: np.ndarray, tr: dict, timeline: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Analysis pixels that no clipped pixel of the output frame reaches, placed and shrunk as the picture is."""
    clip = (src.max(axis=-1) >= CLIP).astype(np.float32)
    return shrink(placed(clip, tr, timeline), size) < 1e-3


def cdl_for(m: dict, apply_rows: list[dict] | None) -> tuple[dict | None, str]:
    """The overlay's CDL and where it came from: the apply-list row whose item contains the overlay's record start,
    else the place state's read-back."""
    if apply_rows is not None:
        for r in apply_rows:
            a = r.get("item_start", r.get("record_in"))
            b = r.get("item_end", r.get("record_out"))
            if a is not None and a <= m["record_start"] < b:
                return r.get("set_cdl"), f"apply list (cut {r.get('cut')})"
        return None, "apply list (no row: no CDL)"
    if m.get("cdl") is not None:
        return m["cdl"], "place state read-back"
    return None, "none"


def verdict(rows: list[dict], graded: bool, tol: float = TOL, noise: float = NOISE) -> tuple[str, bool]:
    vp = float(np.mean([r["vs_prediction"] for r in rows]))
    if not graded:
        return ("ok (ungraded)" if vp <= tol else "FAIL: differs from the ungraded overlay"), vp > tol
    vu = float(np.mean([r["vs_ungraded"] for r in rows]))
    eff = float(np.mean([r["cdl_effect"] for r in rows]))
    if vp > tol:
        return "FAIL: misses its prediction", True
    if eff >= noise and vu < vp:
        return "FAIL: CDL did not land (closer to the ungraded overlay)", True
    if eff < noise:
        return "at noise (matches, but the CDL can't be told from none)", False
    return "ok", False


def check(m: dict, render: str, record_in: int, cdl: dict | None, frames: int, timeline: tuple[int, int],
          rsize: tuple[int, int, Fraction]) -> dict:
    """One overlay: per sampled record frame the three differences, then the verdict."""
    ow, oh, ofps = probe(m["output"])
    rw, rh, rfps = rsize
    size = (min(rw, ANALYSIS[0]), min(rh, ANALYSIS[1]))
    s0, e0 = int(m["record_start"]), int(m["record_end"])
    if s0 < record_in:
        raise SystemExit(f"{m['name']}: starts at {s0}, before the render's record_in {record_in}")
    a, b = (s0 + 2, e0 - 2) if e0 - s0 > 4 else (s0, e0)      # edges left out, unless that leaves nothing
    recs = sorted(set(np.linspace(a, b - 1, frames).round().astype(int).tolist()))
    graded = not is_identity(cdl)
    tr = m.get("transform") or {}
    rows, skipped = [], []
    for r in recs:                    # one 4K output frame in memory at a time
        out_f = int(m["place_start"]) + (r - int(m["record_start"]))
        src = to_float(grab(m["output"], out_f, ow, oh, ofps))
        ctl = shrink(placed(src, tr, timeline), size)
        pred = shrink(placed(cdl_apply(src, cdl), tr, timeline), size) if graded else ctl
        keep = unclipped(src, tr, timeline, size)
        del src
        share = 1 - float(inner(keep).mean())
        if 1 - share < MIN_KEEP:
            skipped.append({"record": r, "output_frame": out_f, "clipped_share": round(share, 4)})
            continue
        ren = shrink(to_float(grab(render, r - record_in, rw, rh, rfps)), size)
        rows.append({"record": r, "output_frame": out_f, "vs_prediction": round(mad(ren, pred, keep), 4),
                     "vs_ungraded": round(mad(ren, ctl, keep), 4), "cdl_effect": round(mad(pred, ctl, keep), 4),
                     "clipped_share": round(share, 4)})
    if not rows:
        return {"name": m["name"], "record_start": m["record_start"], "record_end": m["record_end"], "graded": graded,
                "cdl": cdl, "frames": [], "skipped_frames": skipped, "fail": False,
                "verdict": "not checked: clipped highlights fill every sampled frame"}
    v, fail = verdict(rows, graded)
    return {"name": m["name"], "record_start": m["record_start"], "record_end": m["record_end"], "graded": graded,
            "cdl": cdl, "frames": rows, "skipped_frames": skipped, "verdict": v, "fail": fail,
            "clipped_share": round(float(np.mean([x["clipped_share"] for x in rows])), 4),
            "vs_prediction": round(float(np.mean([x["vs_prediction"] for x in rows])), 4),
            "vs_ungraded": round(float(np.mean([x["vs_ungraded"] for x in rows])), 4),
            "cdl_effect": round(float(np.mean([x["cdl_effect"] for x in rows])), 4)}


def rows_to_check(job: Path, state: Path, only: list[str] | None) -> tuple[list[dict], list[str]]:
    """Manifest rows (status ok, with an output) that the state placed, joined to the placed transform and CDL."""
    man = [m for m in json.loads((job / "manifest.json").read_text()) if m.get("status") == "ok" and m.get("output")]
    pl = {p["name"]: p for p in json.loads(Path(state).read_text()).get("placed", [])}
    notes = [f"{m['name']}: not placed" for m in man if m["name"] not in pl]
    rows = [dict(m, transform=pl[m["name"]].get("transform"), cdl=pl[m["name"]].get("cdl"),
                 nodes=pl[m["name"]].get("nodes"), lut=pl[m["name"]].get("lut"),
                 record_start=pl[m["name"]].get("record_start", m.get("record_start")),
                 record_end=pl[m["name"]].get("record_end", m.get("record_end"))) for m in man if m["name"] in pl]
    if only:
        missing = [n for n in only if n not in {r["name"] for r in rows}]
        if missing:
            raise SystemExit(f"--only {missing}: not placed overlays in this job")
        rows = sorted((r for r in rows if r["name"] in only), key=lambda r: only.index(r["name"]))
    return rows, notes


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="gigsteady eval overlays --grade-render", description=__doc__.split("\n\n")[0])
    ap.add_argument("job", type=Path)
    ap.add_argument("--grade-render", required=True, help="timeline render with the overlay track on, look off")
    ap.add_argument("--record-in", type=int, required=True, help="record frame of the render's frame 0")
    ap.add_argument("--state", type=Path, required=True, help="the placement state (placed: transform, cdl)")
    ap.add_argument("--apply-list", type=Path, help="gigstills apply list (apply_list_for_video.json or apply_final.json)")
    ap.add_argument("--only", nargs="+", help="overlay names, checked in this order")
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--timeline", default="3840x2160", help="timeline resolution the transforms are in")
    ap.add_argument("--out", type=Path, help="directory for overlay_grade.json (default <job>/report)")
    a = ap.parse_args(argv)
    rows, notes = rows_to_check(a.job, a.state, a.only)
    for x in notes:
        print("not checked:", x)
    if not rows:
        print("OVERLAY GRADE nothing to check", file=sys.stderr)
        return 2
    apply_rows = None
    if a.apply_list:
        d = json.loads(a.apply_list.read_text())
        apply_rows = d.get("apply", d.get("items", [])) if isinstance(d, dict) else d
    tl = tuple(int(x) for x in a.timeline.lower().split("x"))
    rsize = probe(a.grade_render)
    results = []
    for m in rows:
        if (m.get("nodes") or 1) > 1 or m.get("lut"):
            # the prediction is node 1's CDL alone; a LUT or more nodes would read as a miss (place state: nodes, lut)
            results.append({"name": m["name"], "verdict": "not checked: the grade has a LUT or more than one node",
                            "fail": False, "nodes": m.get("nodes"), "lut": m.get("lut")})
            print(f"skip {m['name']}: {results[-1]['verdict']}")
            continue
        cdl, src = cdl_for(m, apply_rows)
        r = check(m, a.grade_render, a.record_in, cdl, a.frames, tl, rsize)
        r["cdl_from"] = src
        results.append(r)
        if not r["frames"]:
            print(f"skip {r['name']}: {r['verdict']}")
            continue
        print(f"{'FAIL' if r['fail'] else 'ok  '} {r['name']}: {r['verdict']}; vs prediction {r['vs_prediction']:.4f}, "
              f"vs ungraded {r['vs_ungraded']:.4f}, CDL effect {r['cdl_effect']:.4f}, "
              f"{100 * r['clipped_share']:.0f}% clipped and left out (CDL from {src})", flush=True)
    out = a.out or a.job / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlay_grade.json").write_text(json.dumps({
        "job": str(a.job), "render": a.grade_render, "record_in": a.record_in, "state": str(a.state),
        "apply_list": str(a.apply_list) if a.apply_list else None,
        "constants": {"tol": TOL, "noise": NOISE, "border": BORDER, "analysis": ANALYSIS, "clip": CLIP,
                      "min_keep": MIN_KEEP},
        "not_checked": notes, "overlays": results}, indent=1))
    bad = [r["name"] for r in results if r["fail"]]
    checked = sum('cdl_effect' in r for r in results)
    print(f"OVERLAY GRADE {checked} checked, {len(bad)} failed{': ' + ', '.join(bad) if bad else ''}; "
          f"{out / 'overlay_grade.json'}")
    return 1 if bad else 0 if checked else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
