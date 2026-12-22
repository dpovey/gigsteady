"""Black edges on stabilised overlays, per border, measured from the pixels; and a frame sheet to look at.

A black edge on an overlay is fill: picture that isn't there. gigsteady's own warp reflects at the border, so fill
comes from the placement (an item's zoom not covering its pan, tilt or rotation), from the source, or from a render
that pads. Fill is static (the item's transform doesn't change over the shot) and flat. Concert footage has dark
borders too (crowd silhouettes, crushed to near 0), but they carry grain that changes frame to frame. So this check
samples a few frames per overlay and, per border, looks at the outermost lines (16 at 2160 lines high):

- a pixel is *static black* when it is near black (max of R, G, B under BLACK) in every sampled frame and its value
  changes by at most FLAT between them;
- a line is *black-edged* when it holds an unbroken run of static black at least RUN_MIN of its length;
- a border's *black-edge share* is the fraction of its outer lines that are black-edged. Over THRESHOLD fails.

Each border is judged on its own, so a black edge on one side fails even when the other three are clean. With the
job's place state, each frame is also measured as placed (the item's zoom, rotation, pan and tilt applied onto black,
as the timeline shows it); without one, only the rendered file is measured. On one song's 11 overlays, the longest
static-black run on any border line was 1.7% of the line, where a black edge runs the length of the side.

Not caught: fill that moves (a stabiliser crop that fails on some frames only; gigsteady's warp reflects, so its own
outputs have none), fill thinner than about 2 lines at 4K, and a corner wedge shorter than RUN_MIN of the side.

usage: gigsteady resolve overlays <job> [--state <job>/place_state.json | place_track_state.json] [--frames 5]
       [--threshold 0.1] [--out <dir>]     writes overlays.json and overlays_sheet.jpg (default <job>/report)
       exit 1 when an overlay fails, 2 when there is nothing to check
With --grade-render <render> --record-in N it checks the overlays' grade on pixels instead (eval/overlay_grade.py).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

BORDERS = ("top", "bottom", "left", "right")
DEPTH_4K = 16            # outer lines measured, at 2160 lines high (scaled with the frame height)
BLACK = 8 / 1023         # near black, as a fraction of full scale (8 codes of 10-bit; a ProRes black fill reads 0-3)
FLAT = 2 / 1023          # the most a static-black pixel may change between sampled frames
RUN_MIN = 0.10           # an unbroken run of static black this long (fraction of the line) makes a black-edged line
THRESHOLD = 0.10         # black-edge share over this fails (2 of 16 lines at 4K)
SHEET_W, SHEET_H = 480, 270


def depth_for(h: int) -> int:
    return max(4, round(DEPTH_4K * h / 2160))


def longest_runs(mask: np.ndarray) -> np.ndarray:
    """Per row of a boolean array, the longest run of True as a fraction of the row length."""
    m = np.pad(mask.astype(np.int8), ((0, 0), (1, 1)))
    d = np.diff(m, axis=1)
    out = np.zeros(mask.shape[0])
    for r in range(mask.shape[0]):
        s, e = np.flatnonzero(d[r] == 1), np.flatnonzero(d[r] == -1)
        if len(s):
            out[r] = (e - s).max() / mask.shape[1]
    return out


def bands(img: np.ndarray, depth: int) -> dict[str, np.ndarray]:
    """Each border's outer `depth` lines as rows (outermost first), each row running along the border."""
    return {"top": img[:depth], "bottom": img[::-1][:depth], "left": img[:, :depth].swapaxes(0, 1),
            "right": img[:, ::-1][:, :depth].swapaxes(0, 1)}


def static_black(frames: list[np.ndarray]) -> np.ndarray:
    """Pixels near black in every frame and (nearly) unchanged between them. frames: HxW float in 0..1 (max of R, G,
    B), all the same size."""
    st = np.stack(frames)
    hi, lo = st.max(axis=0), st.min(axis=0)
    return (hi <= BLACK) & (hi - lo <= FLAT)


def measure(frames: list[np.ndarray], threshold: float = THRESHOLD) -> dict:
    """Per border: share (fraction of outer lines black-edged), run (longest static-black run on any outer line, as a
    fraction of the line), fail. Plus fail and the worst border overall."""
    depth = depth_for(frames[0].shape[0])
    sb = static_black(frames)
    out = {}
    for k, b in bands(sb, depth).items():
        runs = longest_runs(b)
        share = float((runs >= RUN_MIN).mean())
        out[k] = {"share": round(share, 4), "run": round(float(runs.max()), 4), "fail": share > threshold}
    worst = max(BORDERS, key=lambda k: (out[k]["share"], out[k]["run"]))
    return {"borders": out, "fail": any(out[k]["fail"] for k in BORDERS), "worst": worst,
            "worst_share": out[worst]["share"], "depth": depth}


def placed(img: np.ndarray, tr: dict, timeline: tuple[int, int] = (3840, 2160)) -> np.ndarray:
    """The frame as the timeline shows it: the item's zoom and rotation about the centre, then pan (right) and tilt
    (up), in timeline pixels, onto black. Assumes the output fills the timeline frame (same aspect)."""
    import cv2
    h, w = img.shape[:2]
    zx = float(tr.get("ZoomX") or 1.0)
    zy = float(tr.get("ZoomY") or zx)
    th = np.radians(float(tr.get("RotationAngle") or 0.0))
    A = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ np.diag([zx, zy])  # cv2's rotation sense
    c = np.array([w / 2, h / 2])
    t = np.array([float(tr.get("Pan") or 0.0) * w / timeline[0], -float(tr.get("Tilt") or 0.0) * h / timeline[1]])
    M = np.hstack([A, (c + t - A @ c)[:, None]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def probe(path: str) -> tuple[int, int, Fraction]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate", "-of", "json", path], capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    return int(s["width"]), int(s["height"]), Fraction(s["r_frame_rate"])


def grab(path: str, frame: int, w: int, h: int, fps: Fraction) -> np.ndarray:
    """One frame, full size, RGB 16-bit (full range, whatever the file's range), by an input seek: all-intra ProRes
    seeks to the frame without decoding the rest. A quarter frame early, so rounding lands on `frame`."""
    t = max(float((frame - Fraction(1, 4)) / fps), 0.0)
    b = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t:.6f}", "-i", path, "-map", "0:v:0",
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb48le", "pipe:1"],
                       capture_output=True, check=True).stdout
    if len(b) != w * h * 6:
        raise RuntimeError(f"{path}: frame {frame}: {len(b)} bytes, expected {w * h * 6}")
    return np.frombuffer(b, "<u2").reshape(h, w, 3)


def sample_frames(start: int, end: int, n: int) -> list[int]:
    """n frames spread over [start, end): first, ..., last; the middle one is in the list when n is odd."""
    return sorted(set(np.linspace(start, end - 1, max(n, 1)).round().astype(int).tolist()))


def edge_fill(sb: np.ndarray) -> np.ndarray:
    """The static black worth painting on the sheet: connected regions that touch the frame edge and run along it for
    at least RUN_MIN of that side (scattered crushed pixels in a silhouette are left out)."""
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sb.astype(np.uint8), connectivity=8)
    h, w = sb.shape
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh = stats[i, :4]
        along = max(bw / w if (y == 0 or y + bh == h) else 0.0, bh / h if (x == 0 or x + bw == w) else 0.0)
        keep[i] = along >= RUN_MIN
    return keep[lab]


def thumb(rgb16: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """A SHEET_W x SHEET_H BGR 8-bit tile; static-black pixels (mask) painted red so a thin edge shows."""
    import cv2
    t = cv2.resize((rgb16 >> 8).astype(np.uint8), (SHEET_W, SHEET_H), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    if mask is not None:
        m = cv2.resize(mask.astype(np.uint8), (SHEET_W, SHEET_H), interpolation=cv2.INTER_NEAREST) > 0
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 if m.any() else m
        t[m] = (0, 0, 255)
    return t


def mark(tile: np.ndarray, res: dict, label: str) -> np.ndarray:
    """The tile in a frame whose sides are green (border ok) or red (that border fails), drawn outside the picture so
    they hide none of it, under a caption strip."""
    import cv2
    h, w = tile.shape[:2]
    p = 5
    out = np.full((h + 2 * p + 22, w + 2 * p, 3), 40, np.uint8)
    col = {k: (0, 0, 255) if res["borders"][k]["fail"] else (0, 190, 0) for k in BORDERS}
    y0 = 22
    out[y0:y0 + p, :] = col["top"]
    out[y0 + p + h:, :] = col["bottom"]
    out[y0:, :p] = col["left"]
    out[y0:, w + p:] = col["right"]
    out[y0 + p:y0 + p + h, p:p + w] = tile
    cv2.putText(out, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def overlay_rows(job: Path, state: Path | None) -> tuple[list[dict], list[str]]:
    """Manifest rows to check (status ok, with an output), joined to the placed record (transform) when a place
    state is given; with a state, only what it placed. Returns (rows, names not checked with the reason)."""
    rows = [m for m in json.loads((job / "manifest.json").read_text()) if m.get("status") == "ok" and m.get("output")]
    notes = []
    if state is not None:
        placed = {p["name"]: p for p in json.loads(Path(state).read_text()).get("placed", [])}
        notes = [f"{m['name']}: not placed" for m in rows if m["name"] not in placed]
        rows = [dict(m, transform=placed[m["name"]].get("transform")) for m in rows if m["name"] in placed]
    return rows, notes


def check_overlay(m: dict, n_frames: int, threshold: float, timeline: tuple[int, int]) -> tuple[dict, list]:
    """Measure one overlay (raw, and as placed when it has a transform). Returns (result, sheet tiles). It fails when
    either fails: a black edge in the rendered file fails even if the placed zoom would crop it away (conservative)."""
    w, h, fps = probe(m["output"])
    fs = sample_frames(int(m["place_start"]), int(m["place_end"]), n_frames)
    show = {fs[0], fs[len(fs) // 2], fs[-1]}
    tr = m.get("transform")
    raw, pl, keep = [], [], []
    for f in fs:                     # one 4K frame in memory at a time, plus its float max-channel copies
        img = grab(m["output"], f, w, h, fps)
        raw.append(img.max(axis=2).astype(np.float32) / 65535)
        p = placed(img, tr, timeline) if tr else None
        if p is not None:
            pl.append(p.max(axis=2).astype(np.float32) / 65535)
        if f in show:
            keep.append((f, p if p is not None else img))
    res = {"name": m["name"], "output": m["output"], "frames": fs, "raw": measure(raw, threshold)}
    if pl:
        res["placed"] = measure(pl, threshold)
        res["transform"] = tr
    judged = res.get("placed", res["raw"])
    res["fail"] = res["raw"]["fail"] or judged["fail"]
    worst = max((res["raw"], judged), key=lambda r: r["worst_share"])
    res["worst"], res["worst_share"] = worst["worst"], worst["worst_share"]
    mask = edge_fill(static_black(pl if pl else raw))
    tiles = [mark(thumb(img, mask), judged, f"{m['name']} f{f} {'FAIL' if res['fail'] else 'ok'}"
                  f"{' placed' if pl else ''}") for f, img in keep]
    return res, tiles


def sheet(tiles_by_row: list[list[np.ndarray]], path: Path) -> None:
    import cv2
    n = max(len(t) for t in tiles_by_row)
    th, tw = tiles_by_row[0][0].shape[:2]
    gap = np.full((th, 6, 3), 255, np.uint8)
    rows = []
    for ts in tiles_by_row:
        ts = ts + [np.zeros((th, tw, 3), np.uint8)] * (n - len(ts))
        rows.append(np.hstack([x for t in ts for x in (t, gap)][:-1]))
        rows.append(np.full((6, rows[-1].shape[1], 3), 255, np.uint8))
    cv2.imwrite(str(path), np.vstack(rows[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if any(x == "--grade-render" or x.startswith("--grade-render=") for x in argv):             # the grade on pixels (eval.overlay_grade), not the black-edge check
        from . import overlay_grade
        return overlay_grade.main(argv)
    ap = argparse.ArgumentParser(prog="gigsteady resolve overlays", description=__doc__.split("\n\n")[0])
    ap.add_argument("job", type=Path, help="job directory (manifest.json from scripts/manifest.py)")
    ap.add_argument("--state", type=Path, help="place_state.json or place_track_state.json: measure as placed")
    ap.add_argument("--frames", type=int, default=5, help="frames sampled per overlay (first ... last)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="black-edge share over this fails")
    ap.add_argument("--timeline", default="3840x2160", help="timeline resolution the transforms are in")
    ap.add_argument("--out", type=Path, help="directory for overlays.json and overlays_sheet.jpg (default <job>/report)")
    a = ap.parse_args(argv)
    rows, notes = overlay_rows(a.job, a.state)
    for x in notes:
        print("not checked:", x)
    if not rows:
        print(f"OVERLAYS nothing to check in {a.job}", file=sys.stderr)
        return 2
    tl = tuple(int(x) for x in a.timeline.lower().split("x"))
    out = a.out or a.job / "report"
    out.mkdir(parents=True, exist_ok=True)
    results, tiles = [], []
    for m in rows:
        r, t = check_overlay(m, a.frames, a.threshold, tl)
        results.append(r)
        tiles.append(t)
        b = r.get("placed", r["raw"])["borders"]
        print(f"{'FAIL' if r['fail'] else 'ok  '} {r['name']}  worst {r['worst']} {r['worst_share']:.3f}  "
              + "  ".join(f"{k} {b[k]['share']:.2f}/{b[k]['run']:.3f}" for k in BORDERS), flush=True)
    sheet(tiles, out / "overlays_sheet.jpg")
    (out / "overlays.json").write_text(json.dumps({
        "job": str(a.job), "state": str(a.state) if a.state else None, "threshold": a.threshold,
        "constants": {"black": BLACK, "flat": FLAT, "run_min": RUN_MIN, "depth_4k": DEPTH_4K},
        "not_checked": notes, "overlays": results}, indent=1))
    bad = [r for r in results if r["fail"]]
    print(f"OVERLAYS {len(results)} checked, {len(bad)} failed; sheet {out / 'overlays_sheet.jpg'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
