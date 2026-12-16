"""Residual shake: what a job's outputs leave, against the camera source, from the picture alone on both sides.

For each rendered output, the source window it was rendered from (handles included) and the output itself are
measured the same way: frame-to-frame picture steps (track.picture_steps, no gyro, since an output carries none),
then the shake metrics of eval/shake.py over the placed frames [in, out). The source side is multiplied by the
editor's zoom on the cut and the output side by the overlay's zoom as placed (edits.overlay_zoom: the editor's zoom
over the stabiliser's, never under what covers the frame; item pan and tilt aren't read, and would only raise it), so
every number is 4K px as the viewer sees it.

Each side is measured twice: on the whole frame, and on a ring along the frame edges (track.EDGE of the width and
height in from each side of the source), which in a close-up is mostly the stage and the set behind the performer. The
output is the source cropped by the stabiliser's zoom, so the two rings cover the same picture: on the source the ring
starts inside the part the crop removes, and on the output its inner edge is where the source ring's falls (it moves
with the correction, a few % of the frame in track mode). `follow_hf` is how far the
two disagree at shake frequencies (RMS of the difference of their curvature-free high-passes, 4K px). When either
side disagrees by FOLLOW_MIN or more, the picture is following something that moves against the edges (a performer)
and the whole-frame numbers can read a held performer as "improved" while the background still shakes. Such a shot
is judged on the edges instead. When the basis (whole frame or edges) registers on under MATCHED of its steps on
either side, the verdict is "unsure": steps that don't register are interpolated, which reads as a smooth picture.
An output that still reads worse on the whole frame stays "worse".

The verdict uses jitter_hf (curvature-free, eval/shake.py): the sigma-2 jitter_rms also counts the L1 planner's
eases in and out of a move, so on an output with a large planned move it reads several px of "jitter" that isn't
shake (three photo pit shots of one 2026 job: 2.6-4.4 px Gaussian, 1.1-1.3 px curvature-free on the planned path).
jitter_rms and sway_rms are still reported beside it, on both sides.

  improved   output jitter_hf <= GAIN x source
  worse      output jitter_hf > source + WORSE_PX
  no gain    neither
  unsure     too few steps register on the basis it would be judged on

usage: gigsteady eval shake --job <job> [--only NAME ...] [--out <csv>]
       writes <csv> (default <job>/report/shake_residual.csv) and a .json beside it; exit 1 when an output is worse.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..edits import overlay_zoom
from ..track import EDGE, edge_ring
from .shake import metrics, quad_smooth, shot_zoom, xy_rot

FOLLOW_MIN = 2.0       # px at 4K: whole frame and edges disagree (a performer is being followed)
MATCHED = 0.8          # share of steps that must register, both sides, on the basis a shot is judged on
GAIN = 0.7
WORSE_PX = 0.5
SIDE_COLUMNS = ("jitter_rms", "jitter_hf", "sway_rms", "pan_fw_s_p90", "matched", "ring_jitter_hf", "ring_sway_rms",
                "ring_matched", "follow_hf")
COLUMNS = ("name", "mode", "frames", "zoom", "zoom_from", "stab_zoom",
           *(f"{side}_{c}" for side in ("src", "out") for c in SIDE_COLUMNS), "basis", "verdict", "why")


def follow(whole: np.ndarray, edges: np.ndarray, k: float, a: int, b: int, zoom: float) -> float:
    """RMS over [a, b) of the difference between two paths' curvature-free high-passes, 4K px."""
    d = (whole - quad_smooth(whole)) - (edges - quad_smooth(edges))
    v = xy_rot(d, k)[a:b] * zoom
    return round(float(np.sqrt(np.mean(np.sum(v ** 2, axis=1)))), 2) if len(v) else 0.0


def side(g: np.ndarray, a: int, b: int, zoom: float, fps: float, ring: np.ndarray | None = None) -> dict:
    """Shake of frames [a, b) of (n, h, w) analysis luma, whole frame and edge ring (default track.edge_ring)."""
    from ..track import camera_path, region_steps
    k = 3840 / g.shape[2]
    (sp, good, _), (rs, rgood, _) = region_steps(g, [None, edge_ring(*g.shape[1:]) if ring is None else ring])
    whole, edges = camera_path(sp), camera_path(rs)
    zero = np.zeros_like(whole)
    m = metrics(whole, zero, good, k, fps, a, b, zoom)
    r = metrics(edges, zero, rgood, k, fps, a, b, zoom)
    return {"jitter_rms": m["jitter_rms"], "jitter_hf": m["jitter_hf"], "sway_rms": m["sway_rms"],
            "pan_fw_s_p90": m["pan_fw_s_p90"], "matched": m["matched"], "ring_jitter_hf": r["jitter_hf"],
            "ring_sway_rms": r["sway_rms"], "ring_matched": r["matched"],
            "follow_hf": follow(whole, edges, k, a, b, zoom)}


def verdict(src: dict, out: dict) -> tuple[str, str, str]:
    """(basis, verdict, why) from the two sides' measurements."""
    fol = max(src["follow_hf"], out["follow_hf"])
    if fol >= FOLLOW_MIN:
        if min(src["ring_matched"], out["ring_matched"]) < MATCHED:
            return ("edges", "unsure", f"whole frame and edges disagree by {fol:.1f} px (a performer is followed) and "
                    f"the edges register on only {min(src['ring_matched'], out['ring_matched']):.0%} of steps")
        basis, s, o = "edges", src["ring_jitter_hf"], out["ring_jitter_hf"]
        note = f"; judged on the edges: whole frame and edges disagree by {fol:.1f} px"
    else:
        low = min(src["matched"], out["matched"])
        if low < MATCHED and out["jitter_hf"] <= src["jitter_hf"] + WORSE_PX:     # worse stays worse
            return "whole", "unsure", f"the picture registers on only {low:.0%} of steps"
        basis, s, o, note = "whole", src["jitter_hf"], out["jitter_hf"], ""
    if o > s + WORSE_PX:
        return basis, "worse", f"jitter_hf {s:.2f} -> {o:.2f}{note}"
    if o <= GAIN * s:
        return basis, "improved", f"jitter_hf {s:.2f} -> {o:.2f}{note}"
    return basis, "no gain", f"jitter_hf {s:.2f} -> {o:.2f} (over {GAIN} x source){note}"


def job_shots(job: Path, only: list[str] | None = None) -> list[tuple[dict, dict]]:
    """(report, shot) per rendered output: outputs/<name>.json with its .mov, and the shots.json row if any."""
    shots = {}
    if (job / "shots.json").exists():
        shots = {s["name"]: s for s in json.loads((job / "shots.json").read_text())}
    out = []
    for rp in sorted((job / "outputs").glob("*.json")):
        name = rp.stem
        if only and name not in only:
            continue
        rep = json.loads(rp.read_text())
        mov = rp.with_suffix(".mov")          # beside its report: the path saved at render time may have moved
        if not rep.get("output") or not mov.exists():
            continue
        out.append(({**rep, "output": str(mov)}, shots.get(name, {"name": name})))
    return out


RING_MIN = 0.05       # narrowest ring kept, share of the frame on each side


def rings(stab: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """(edge, inset) of the source and the output ring for a stabiliser zoom: the same picture on both, as far as a
    ring of at least RING_MIN allows (a zoom over about 1.4 leaves the output ring wider than the source's)."""
    inset = min(max(0.5 - 0.5 / stab, 0.0), EDGE - RING_MIN)
    return (EDGE, inset), (max(0.5 - stab * (0.5 - EDGE), RING_MIN), 0.0)


def measure(rep: dict, shot: dict) -> dict:
    from .. import io
    from ..probe import probe
    clip = probe(rep["src"])
    fps = float(clip.fps)
    a = rep["handle_in"]
    b = a + rep["out"] - rep["in"]
    z, stab = shot_zoom(shot), float(rep["zoom"])
    src_ring, out_ring = rings(stab)
    g = io.decode_gray(rep["src"], rep["start"], rep["frames"])
    if len(g) != rep["frames"]:
        raise SystemExit(f"{rep['src']}: {len(g)} frames decoded from {rep['start']}, the report says {rep['frames']}")
    src = side(g, a, b, z, fps, edge_ring(*g.shape[1:], *src_ring))
    del g
    g = io.decode_gray(rep["output"], 0, rep["frames"])
    if len(g) != rep["frames"]:
        raise SystemExit(f"{rep['output']}: {len(g)} frames decoded, the report says {rep['frames']}")
    out = side(g, a, b, overlay_zoom(z, stab), fps, edge_ring(*g.shape[1:], *out_ring))
    del g
    basis, call, why = verdict(src, out)
    return {"name": Path(rep["output"]).stem, "mode": rep.get("mode"), "frames": b - a, "zoom": z,
            "zoom_from": "shots.json" if {"zoom", "zoom_x", "item_transform", "angle_transform", "parts"} & set(shot) else
            "assumed 1.0 (no zoom in shots.json)",
            "stab_zoom": rep["zoom"], **{f"src_{k}": v for k, v in src.items()},
            **{f"out_{k}": v for k, v in out.items()}, "basis": basis, "verdict": call, "why": why}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="gigsteady eval shake --job", description=__doc__.split("\n\n")[0])
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--out", type=Path, help="CSV (default <job>/report/shake_residual.csv); a .json beside it")
    a = ap.parse_args(argv)
    todo = job_shots(a.job, a.only)
    if not todo:
        raise SystemExit(f"{a.job}: no rendered outputs (outputs/<name>.json with its .mov)")
    rows = []
    for rep, shot in todo:
        r = measure(rep, shot)
        print(json.dumps(r), flush=True)
        rows.append(r)
    out = a.out or a.job / "report" / "shake_residual.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps({"rule": {"follow_min": FOLLOW_MIN, "matched": MATCHED,
                                                             "gain": GAIN, "worse_px": WORSE_PX},
                                                    "rows": rows}, indent=1))
    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("improved", "no gain", "worse", "unsure")}
    print(f"RESIDUAL {len(rows)} outputs: " + ", ".join(f"{n} {v}" for v, n in counts.items()) + f" -> {out}")
    for r in rows:
        if r["verdict"] != "improved":
            print(f"  {r['verdict'].upper()} {r['name']}: {r['why']}")
    return 1 if counts["worse"] else 0

