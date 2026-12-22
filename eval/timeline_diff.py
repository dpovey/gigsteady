"""Compare a render of the stabilised duplicate timeline with a render of the master, cut by cut, and report every
difference that ISN'T stabilisation: timing, colour/levels, rotation, framing, and changes to cuts that weren't
replaced.

Usage: .venv/bin/python eval/timeline_diff.py <master.mov> <stab.mov> <range_start> <items.json> <job_dir> [--out f.csv]
           [--state <placement state>] [--expect-colour <apply list> ...]
Both renders start at record frame <range_start>. items.json is scripts/resolve_items.py output (V1 cuts),
job_dir holds manifest.json and the placement state: place_state.json (duplicate mode), place_track_state.json
(existing-track mode), or any file with a `placed` list of {name, transform} given with --state (an editor's own
placer's log).

--expect-colour takes one or more apply lists (items with record_in/record_out or item_start/item_end, and a `lut`
or `set_cdl`, not `held`): cuts the grade changes when the two renders differ in grading (an ungraded master
against a graded timeline). Those cuts aren't flagged for colour, and a cut not replaced is reported "graded
(expected)" rather than DIFFERS, after a check that its edges sit where the master's do (a frame slip at the timing
probes, or an edge correlation under CONTENT_MIN, still flags it). A second-hand placement log and an ungraded master gave a correct delivery a page of
false flags (one song, 2026-12-03).

Per placed cut, each frame of the stabilised render is registered to the master's frame (affine ECC on 480 px grey,
started from the stabiliser's crop). Expected: scale = the stabiliser's zoom, rotation within the stabiliser's own
roll, a shift that moves (that's the stabilisation). Anything else is reported: a constant rotation (wrong sign of the
angle transform), a scale off the crop (transform composed wrong), a better match one or two frames away (timing),
colour or level shifts after alignment. Cuts that weren't replaced must be identical.

Two rules keep the flags to real findings (one delivered song: two false flags out of three):
- Framing is judged against the stabiliser's zoom only where the editor left the cut at the angle's own sizing.
  Under the editor's own crop (place_state.json `transform` Zoom over the angle's zoom in shots.json, away from 1)
  the overlay registers at the master's framing, so the reference is 1.0: SD 273742 (1.575 = a 1.5 crop over the
  angle's 1.05) registered at 0.994 and was flagged against 1.01, while the SD cuts at the angle's 1.05 register
  at the stabiliser's 1.01-1.017.
- Timing is tested at TIMING_POINTS frames through the cut and flagged only when a majority agree on the same
  non-zero offset. One disagreeing sample is reported (timing_offsets) but not flagged: PP 273155's "-2" was one
  sample, and 5 of 5 frames registered best at 0 when re-checked.

A cut's angle comes from the item name with any Render in Place suffix removed ("... - <angle> Render 18.mov" is
<angle>), so a RiP-sourced cut is named, and matched to its placement, like the multicam cut it replaced.

Both renders are streamed in step, one ffmpeg pipe each per cut, keeping only the master frames a timing probe
compares against, so memory doesn't grow with cut length (whole cuts decoded at once peaked at 7.9 GB).
"""
import argparse
import csv
import json
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from gigsteady.probe import probe as probe_clip
from gigsteady.resolve.names import angle_of, tag as angle_tag

W, H = 960, 540
TIMING_POINTS = 5          # frames per cut tested for a better match one or two frames away
NEIGH = 2                  # the probe compares master frames f-NEIGH..f+NEIGH
FRAME_BYTES = W * H * 3
FRAMING_TOL = 0.01


STATE_FILES = ("place_state.json", "place_track_state.json")


def load_placed(job: Path, state: Path | None = None) -> tuple[dict, Path]:
    """{name: placed record} from the placement state: ``state`` if given, else the first of STATE_FILES in the job."""
    paths = [state] if state else [job / f for f in STATE_FILES]
    for p in paths:
        if p and p.exists():
            st = json.loads(p.read_text())
            if "placed" not in st:
                raise SystemExit(f"{p}: no 'placed' list")
            return {x["name"]: x for x in st["placed"]}, p
    raise SystemExit(f"no placement state: looked for {', '.join(str(p) for p in paths)}; pass --state <file> "
                     "(any JSON with a 'placed' list of {name, transform})")


def expected_colour(paths: list[Path]) -> list[tuple[int, int]]:
    """Record ranges [in, out) the apply lists grade: items with a lut or set_cdl that aren't held. Whole items
    (item_start/item_end) when the list carries them."""
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        for it in d.get("items", d.get("apply", [])):
            if it.get("held") or not (it.get("lut") or it.get("set_cdl")):
                continue
            a = it.get("item_start", it.get("record_in"))
            b = it.get("item_end", it.get("record_out"))
            if a is None or b is None:
                raise SystemExit(f"{p}: an apply item has no record range: {it}")
            out.append((int(a), int(b)))
    return out


def graded(lo: int, hi: int, ranges: list[tuple[int, int]]) -> bool:
    return any(a < hi and b > lo for a, b in ranges)


def composed_crop(transform: dict | None, angle_transform: dict | None = None) -> bool:
    """Was the overlay placed under the editor's own crop: the placed Zoom (place_state.json `transform`, the angle's
    zoom times the item's) over the angle's own zoom (shots.json `angle_transform`) away from 1?"""
    t = transform or {}
    az = ((angle_transform or {}).get("zoom") or (1.0, 1.0))
    return any(abs(float(t.get(k) or 1.0) / float(z or 1.0) - 1.0) > 1e-3 for k, z in zip(("ZoomX", "ZoomY"), az))


def timing_verdict(offsets: list[int]) -> int | None:
    """The offset a majority of the tested frames agree on, if it is non-zero; else None (no timing flag)."""
    if not offsets:
        return None
    vals, counts = np.unique(offsets, return_counts=True)
    best = int(vals[np.argmax(counts)])
    return best if best != 0 and counts.max() * 2 > len(offsets) and counts.max() >= 2 else None


def colour_note(dc: np.ndarray) -> str:
    """The largest per-channel shift (stab minus master, 8-bit codes) over mean, p5 and p95, e.g. 'B p5 -3.0'."""
    stat = {0: "mean", 1: "p5", 3: "p95"}
    ch, col = max(((c, k) for c in range(3) for k in stat), key=lambda ck: abs(dc[ck[0], ck[1]]))
    return f"{'RGB'[ch]} {stat[col]} {dc[ch, col]:+.1f}"


def stream(path: str, start: int, n: int) -> Iterator[np.ndarray]:
    """Up to n RGB frames (H x W x 3) from frame `start`, one at a time from one ffmpeg pipe, so memory holds only
    the frames the caller keeps. Raises CalledProcessError if ffmpeg fails."""
    ss = ["-ss", f"{(start - 0.25) / float(probe_clip(path).fps):.6f}"] if start > 0 else []
    cmd = ["ffmpeg", "-nostdin", "-v", "error", *ss, "-i", path, "-frames:v", str(n),
           # to RGB at full size first: resizing in YUV before the conversion biases RGB by ~2 codes
           "-vf", f"format=gbrp16le,scale={W}:{H}:flags=area,format=rgb24", "-f", "rawvideo", "-"]
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=FRAME_BYTES)
        try:
            while len(raw := p.stdout.read(FRAME_BYTES)) == FRAME_BYTES:
                yield np.frombuffer(raw, np.uint8).reshape(H, W, 3)
            if raw:
                raise ValueError(f"{path}: partial frame at the end of the stream ({len(raw)} bytes)")
            if p.wait() != 0:
                err.seek(0)
                raise subprocess.CalledProcessError(p.returncode, cmd, stderr=err.read())
        finally:
            if p.poll() is None:  # the consumer stopped early (the other render ran out, or an error)
                p.kill()
                p.wait()
            p.stdout.close()


def paired(master: str, stab: str, start: int, n: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(master, stab) frames in step from both renders, stopping at the shorter. Both streams are read to the end, so
    an ffmpeg failure on either raises even when the other ran out first."""
    gm, gs = stream(master, start, n), stream(stab, start, n)
    try:
        yield from zip(gm, gs)
        for g in (gm, gs):
            for _ in g:
                pass
    finally:
        gm.close()
        gs.close()


def diff_unchanged(pairs: Iterable[tuple[np.ndarray, np.ndarray]]) -> tuple[int, float, int]:
    """Frames compared, mean and max absolute difference over every pixel and channel."""
    count, total, peak = 0, 0, 0
    for m, s in pairs:
        d = np.abs(m.astype(np.int16) - s.astype(np.int16))
        total += int(d.sum(dtype=np.int64))
        peak = max(peak, int(d.max()))
        count += 1
    return count, (total / (count * d.size) if count else float("nan")), peak


CONTENT_MIN = 0.5   # edge correlation under which a graded cut is "different content": the same frame regraded keeps
                    # its edges (corr near 1); another take or a black frame does not. Deliberately loose, gross check.


def edges(f: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-norm Sobel magnitude of the grey frame at 240x135: where the edges are, not how bright."""
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (240, 135), interpolation=cv2.INTER_AREA).astype(np.float32)
    e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    e -= e.mean()
    return e / (np.linalg.norm(e) + 1e-6)


def graded_content(pairs: Iterable[tuple[np.ndarray, np.ndarray]], n: int) -> tuple[list[int], float | None]:
    """For a cut graded on one render only: at the timing probes, the offset (-NEIGH..+NEIGH) whose master frame's
    edges best match the other render's, and the median edge correlation at offset 0. A grade moves colour, not edges,
    so a majority non-zero offset is a timing slip and a low correlation is different content."""
    probe = probe_frames(n)
    want = {f + d for f in probe for d in range(-NEIGH, NEIGH + 1)}
    me, se = {}, {}
    for k, (m, st) in enumerate(pairs):
        if k in want:
            me[k] = edges(m)
        if k in probe:
            se[k] = edges(st)
    offs, c0 = [], []
    for f in probe:
        if f not in se:
            continue
        cs = {d: float((se[f] * me[f + d]).sum()) for d in range(-NEIGH, NEIGH + 1) if f + d in me}
        offs.append(max(cs, key=cs.get))
        c0.append(cs.get(0, 0.0))
    return offs, (float(np.median(c0)) if c0 else None)


def probe_frames(n: int) -> list[int]:
    """The TIMING_POINTS frames of an n-frame cut tested for a better match one or two frames away."""
    return sorted({int(round(n * (j + 1) / (TIMING_POINTS + 1))) for j in range(TIMING_POINTS)})


def measure_placed(pairs: Iterable[tuple[np.ndarray, np.ndarray]], n: int, step: int, ref: float):
    """Register the stab frame to the master's on the --step grid and at the timing probes, holding only the master
    frames a probe compares against (f-NEIGH..f+NEIGH). n is the cut's expected length; the probes depend on it.
    Returns (frames read, fit, timing offsets, stab colour stats, master colour stats)."""
    probe = set(probe_frames(n))
    todo = set(range(0, n, step)) | probe
    fit, offs, cs, cm = [], [], [], []
    mask = np.zeros((H, W), bool)
    mask[int(H * .1):int(H * .9), int(W * .1):int(W * .9)] = True
    mbuf: dict[int, np.ndarray] = {}
    sbuf: dict[int, np.ndarray] = {}

    def one(f: int) -> None:
        w, cc = register(sbuf[f], mbuf[f], ref)
        if w is None or cc < 0.5:
            return
        if f in probe:  # timing: does a neighbouring master frame match better?
            g = grey(sbuf[f])
            sc = {}
            for o in range(-NEIGH, NEIGH + 1):
                if f + o in mbuf:
                    mo = cv2.warpAffine(mbuf[f + o], w, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                    sc[o] = float(np.corrcoef(g.ravel(), grey(mo).ravel())[0, 1])
            offs.append(max(sc, key=sc.get))
        if f % step:  # a timing probe only: framing and colour stay on the --step grid
            return
        fit.append((*decompose(w), cc))
        mw = cv2.warpAffine(mbuf[f], w, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        cs.append(stats(sbuf[f], mask))
        cm.append(stats(mw, mask))

    count = 0
    for i, (m, s) in enumerate(pairs):
        count = i + 1
        mbuf[i] = m
        if i in todo:
            sbuf[i] = s
        f = i - NEIGH  # every master frame f needs has now arrived
        if f in todo:
            one(f)
        sbuf.pop(f, None)
        mbuf.pop(f - NEIGH, None)
    for f in range(max(0, count - NEIGH), count):
        if f in todo:
            one(f)
    return count, fit, offs, cs, cm


def grey(f: np.ndarray, size=(480, 270)) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def register(stab: np.ndarray, master: np.ndarray, zoom: float):
    """Affine W with master(W x) ~ stab(x), at 480 px. Returns W (scaled to 960 px coordinates) and the ECC score."""
    s = 1 / zoom
    cx, cy = 240, 135
    w0 = np.array([[s, 0, (1 - s) * cx], [0, s, (1 - s) * cy]], np.float32)
    try:
        cc, w = cv2.findTransformECC(grey(stab), grey(master), w0, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
    except cv2.error:
        return None, 0.0
    w = w.copy()
    w[:, 2] *= 2
    return w, float(cc)


def decompose(w: np.ndarray) -> tuple[float, float, float, float]:
    a, b, c, d = w[0, 0], w[0, 1], w[1, 0], w[1, 1]
    sx, sy = np.hypot(a, c), np.hypot(b, d)
    rot = np.degrees(np.arctan2(c, a))  # rotation of the master->stab mapping's inverse; sign checked by stats
    return 1 / sx, 1 / sy, -rot, float(w[0, 2]), float(w[1, 2])


def stats(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per channel: mean and 5/50/95 percentiles of a and m inside the valid mask m (bool)."""
    out = []
    for ch in range(3):
        v = a[..., ch][m]
        out.append([v.mean(), *np.percentile(v, (5, 50, 95))])
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("master")
    ap.add_argument("stab")
    ap.add_argument("range_start", type=int)
    ap.add_argument("items", type=Path)
    ap.add_argument("job", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--step", type=int, default=2, help="register every Nth frame")
    ap.add_argument("--unchanged", nargs="*", default=[],
                    help="placed cuts whose overlay is disabled: must match master exactly")
    ap.add_argument("--state", type=Path, help="placement state (default: place_state.json or "
                                               "place_track_state.json in the job)")
    ap.add_argument("--expect-colour", nargs="*", type=Path, default=[],
                    help="apply lists of cuts graded on the stabilised timeline but not on the master")
    a = ap.parse_args()
    all_items = json.loads(a.items.read_text())["items"]
    items = [i for i in all_items if i["track"] == 1]
    overlays = [(i["start"], i["end"]) for i in all_items if i["track"] > 1 and i["type"] not in (None,)]
    man = {m["name"]: m for m in json.loads((a.job / "manifest.json").read_text())}
    placed_all, state_p = load_placed(a.job, a.state)
    placed = {k: v for k, v in placed_all.items() if k not in a.unchanged}
    colour = expected_colour(a.expect_colour)
    print(f"placement state: {state_p}; {len(colour)} cuts expected to change colour", flush=True)
    shots_file = a.job / "shots.json"
    angle_tr = ({s["name"]: s.get("angle_transform") for s in json.loads(shots_file.read_text())}
                if shots_file.exists() else {})
    if not shots_file.exists():
        print(f"warning: no {shots_file}; an angle's own zoom will read as the editor's crop", flush=True)
    n_total = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                                  "stream=nb_read_packets", "-of", "csv=p=0", a.stab],
                                 capture_output=True, text=True, check=True).stdout.split()[0])
    rows = []
    for it in items:
        lo, hi = max(it["start"], a.range_start), min(it["end"], a.range_start + n_total)
        if hi <= lo:
            continue
        ang = angle_of(it["name"])      # a Render in Place item is "... - <angle> Render NN.mov"
        name = f"{angle_tag(ang)}_rec{it['start']}"
        k, n = lo - a.range_start, hi - lo
        row = {"cut": name, "angle": ang, "rec_start": lo, "frames": n, "placed": name in placed,
               "graded": graded(lo, hi, colour),
               # titles composited over a moved background differ at their edges; that's expected
               "under_title_frames": sum(max(0, min(hi, e) - max(lo, b)) for b, e in overlays)}
        if name not in placed:
            row["frames"], mean_abs, max_abs = diff_unchanged(paired(a.master, a.stab, k, n))
            if not row["frames"]:  # a render ran out before this cut: nothing compared is not a pass
                row.update(verdict="NO FRAMES")
            else:
                v = "identical" if max_abs == 0 else ("near" if mean_abs < 0.5 else "DIFFERS")
                if v != "identical" and row["graded"]:
                    # colour is expected to differ; timing and content are not
                    offs, c0 = graded_content(paired(a.master, a.stab, k, n), n)
                    t = timing_verdict(offs)
                    row.update(timing_offsets=" ".join(map(str, offs)), edge_corr=c0 and round(c0, 3))
                    flags = ([f"timing {t:+d}"] if t is not None else []) + \
                            ([f"content (edge corr {c0:.2f})"] if c0 is not None and c0 < CONTENT_MIN else [])
                    v = "CHECK: graded, " + ", ".join(flags) if flags else "graded (expected)"
                row.update(mean_abs=round(mean_abs, 3), max_abs=max_abs, verdict=v)
            rows.append(row)
            print(row, flush=True)
            continue
        z = man[name]["stab_zoom"]
        composed = composed_crop(placed[name].get("transform"), angle_tr.get(name))
        ref = 1.0 if composed else z          # what the overlay's scale against the master should be
        got, fit, offs, cs, cm = measure_placed(paired(a.master, a.stab, k, n), n, a.step, ref)
        if 0 < got < n:  # a render ran short: the probes and grid follow the frames there are, so measure again
            n = got
            got, fit, offs, cs, cm = measure_placed(paired(a.master, a.stab, k, n), n, a.step, ref)
        row["frames"] = got
        if not fit:
            row.update(verdict="NOT REGISTERED")
            rows.append(row)
            print(row, flush=True)
            continue
        F = np.array(fit)
        dc = np.mean(np.array(cs) - np.array(cm), axis=0)  # stab minus master, 8-bit code values, per channel/stat
        row.update(registered=len(F), median_cc=round(float(np.median(F[:, 5])), 3),
                   stab_zoom=z, composed_crop=composed, framing_ref=ref,
                   zoom_meas=round(float(np.median(F[:, 0])), 4),
                   zoom_err=round(float(np.median(F[:, 0]) - ref), 4),
                   aspect_err=round(float(np.median(F[:, 0] - F[:, 1])), 4),
                   rot_median=round(float(np.median(F[:, 2])), 3), rot_spread=round(float(np.std(F[:, 2])), 3),
                   shift_spread_px=round(float(np.hypot(F[:, 3].std(), F[:, 4].std()) * 4), 1),
                   timing_offsets=" ".join(map(str, offs)),
                   d_mean_rgb=" ".join(f"{v:+.2f}" for v in dc[:, 0]),
                   d_p5_rgb=" ".join(f"{v:+.2f}" for v in dc[:, 1]),
                   d_p95_rgb=" ".join(f"{v:+.2f}" for v in dc[:, 3]))
        flags = []
        if abs(row["zoom_err"]) > FRAMING_TOL:
            flags.append("framing")
        if abs(row["rot_median"]) > 0.3:
            flags.append("rotation")
        t = timing_verdict(offs)
        if t is not None:
            flags.append(f"timing {t:+d}")
        if row["graded"]:
            row["colour_note"] = "graded (expected): " + colour_note(dc)
        elif np.abs(dc[:, 0]).max() > 2 or np.abs(dc[:, 1]).max() > 3 or np.abs(dc[:, 3]).max() > 3:
            flags.append(f"colour/levels ({colour_note(dc)})")
        row["verdict"] = "ok" if not flags else "CHECK: " + ", ".join(flags)
        rows.append(row)
        print({k: row[k] for k in ("cut", "verdict", "zoom_meas", "framing_ref", "rot_median", "timing_offsets",
                                   "d_mean_rgb", "d_p5_rgb", "d_p95_rgb")}, flush=True)
    out = a.out or a.job / "check" / "timeline_diff.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))  # first-seen order, the same every run
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["verdict"] not in ("identical", "ok", "graded (expected)")]
    print(f"TIMELINE DIFF {len(rows)} cuts, {sum(r['placed'] for r in rows)} placed, {len(bad)} to check -> {out}")
    for r in bad:
        print("  ", r["cut"], r["verdict"])


if __name__ == "__main__":
    main()
