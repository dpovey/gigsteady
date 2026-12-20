"""Shake per cut, measured on the camera source before any render, and the stabilise / leave rule checked against
the editor's calls.

The camera path is gigsteady's raw track-mode path (picture steps fused with the recorded gyro, on the shot's own
gyro calibration only: this runs before a batch, so there is no job calibration (gyro/calib.py) yet, and a
close-up whose own fit is under R2 0.8 is measured on the picture alone, which may follow the performer), analysed
with HANDLES frames each side; the metrics cover [in, out) only. Units are px at 4K (3840 wide), multiplied by the
editor's zoom on the cut, because a 1.5x crop shows shake 1.5x larger.

  jitter_rms    translation and rotation-at-corner residual after a sigma-2 frame Gaussian: the fast buzz
  jitter_p95    95th percentile of the same residual's magnitude
  jitter_hf     the same residual after a local quadratic fit (Gaussian weights, sigma 3 frames) instead of the
                Gaussian: about the same band (periods of 2-6 frames pass at 0.96-1.0, 8 frames at 0.75 against
                0.71), but a steady acceleration (an ease in or out of a pan, as the L1 planner makes) leaves nothing,
                where the sigma-2 Gaussian reads 1 px/frame^2 as 2 px of jitter. The residual check (--job) uses it.
  sway_rms      sigma-2 minus sigma-12 band: the handheld wobble and bob (about 0.3-2 Hz)
  pan_fw_s_p90  90th-percentile speed of the sigma-12 path, frame widths a second: the deliberate move
  travel_fw     net sigma-12 displacement over the cut, frame widths
  l1_corr_max   the largest correction the L1 planner applies at crop 1.10 (px at 4K)

The rule (Dean, 2026-12-06): stabilise when jitter_rms >= JITTER_MIN (3 px). There is no wobble line: sway_rms is
measured and recorded but doesn't decide, and slow pans and travel never count. On Immigrant Song the 11 cuts Dean
stabilised are exactly those at jitter >= 3 px (the gap is 1.97 -> 3.55), and he left 21774 alone at sway 109 px,
jitter 0.96 px, which a 100 px wobble line would have stabilised. The 3 px line still rests on that one song's gap, so
every song with the editor's calls is recorded in the label file (``--record``), and ``--labels`` reports where the
rule and the calls disagree. ``--sway N`` tries a wobble line against the labels; it is off by default.

usage: gigsteady eval shake <shots.json> [--out shake.csv] [--labels <calls>] [--jitter 3] [--sway N]
                            [--from-csv <earlier shake.csv>] [--record <song> [--db <label file>]]
       gigsteady eval shake --summary [--db <label file>]
       gigsteady eval shake --job <job> [--only NAME ...] [--out <csv>]   residual shake: see eval/residual.py

shots.json: gigsteady's shots list, or any list of {name, src, in, out (exclusive), zoom}, in source frames. The zoom
is ``zoom`` when given, else the item's ZoomX times the angle's zoom (item_transform, angle_transform).
<calls>: a shots.selection.json (``selected`` true = stabilise), or {name: "stabilise" | "leave"}.
--from-csv takes the metrics from an earlier run instead of measuring (the same columns).
The label file defaults to eval/shake_labels.json in the records checkout (gigsteady.records), which the author's
checkout links at the same path in this repository.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from ..records import records_path

HANDLES = 25
JITTER_MIN = 3.0           # px rms at 4K
SWAY_MIN = None            # no wobble line (Dean, 2026-12-06); a number tries one, px rms at 4K
HALF_DIAG_4K = float(np.hypot(1920, 1080))
CALLS = ("stabilise", "leave")
COLUMNS = ("name", "in", "out", "frames", "zoom", "jitter_rms", "jitter_p95", "jitter_hf", "sway_rms", "pan_fw_s_p90",
           "travel_fw", "l1_corr_max", "matched", "gyro", "r2")
HF_SIGMA = 3.0             # frames: Gaussian weights of the local quadratic fit behind jitter_hf
LABELS = "eval/shake_labels.json"     # a record: the editor's calls on real shows (gigsteady.records)


def default_db() -> Path:
    """The label file: in this repository before the records cutover, in the records checkout after it."""
    return records_path(LABELS)


def xy_rot(path: np.ndarray, k: float) -> np.ndarray:
    """(n, 3): dx, dy in 4K px, and rotation as px of arc at the frame corner."""
    return np.column_stack([path[:, 0] * k, path[:, 1] * k, path[:, 2] * HALF_DIAG_4K])


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(a ** 2, axis=1)))) if len(a) else 0.0


def shot_zoom(shot: dict) -> float:
    """The editor's zoom on the cut: ``zoom``, else the item's (item_transform "zoom" as gigsteady shots and the FCPXML
    reader write it, ``zoom_x``, or a Resolve-style ZoomX) times the angle's (angle_transform "zoom").
    A shot merged across a through-edit keeps its items' transforms in ``parts``: the first part's is taken."""
    if shot.get("zoom") is not None:
        return float(shot["zoom"])
    it = shot.get("item_transform") or ((shot.get("parts") or [{}])[0].get("item_transform")) or {}
    item = (it.get("zoom") or (None,))[0] or shot.get("zoom_x") or it.get("ZoomX") or 1.0
    angle = ((shot.get("angle_transform") or {}).get("zoom") or (1.0, 1.0))[0]
    return float(item) * float(angle)


def quad_smooth(path: np.ndarray, sigma: float = HF_SIGMA) -> np.ndarray:
    """Each column through a Gaussian-weighted local quadratic fit (3 sigma each side, fewer frames at the ends):
    a smoother that passes steady accelerations exactly, unlike a Gaussian."""
    n = len(path)
    if n < 3:
        return path.copy()
    h = int(np.ceil(3 * sigma))
    out = np.empty_like(path, dtype=float)
    for i in range(n):
        lo, hi = max(0, i - h), min(n, i + h + 1)
        t = np.arange(lo, hi) - i
        w = np.exp(-t ** 2 / (2 * sigma * sigma))
        X = np.column_stack([np.ones_like(t), t, t * t]).astype(float)
        coef = np.linalg.lstsq(X.T @ (w[:, None] * X), (X * w[:, None]).T, rcond=None)[0][0]
        out[i] = coef @ path[lo:hi]
    return out


def metrics(path: np.ndarray, p: np.ndarray, good: np.ndarray, k: float, fps: float, a: int, b: int,
            zoom: float) -> dict:
    """The shake numbers over frames [a, b) of an analysed window (track.TrackResult path, p and good, in analysis
    px; k = 3840 / analysis width, so every number is in 4K px whatever the source width; fps as a float)."""
    from ..track import gauss_smooth
    s2, s12 = gauss_smooth(path, 2.0), gauss_smooth(path, 12.0)
    jit = xy_rot(path - s2, k)[a:b] * zoom
    hf = xy_rot(path - quad_smooth(path), k)[a:b] * zoom
    sway = xy_rot(s2 - s12, k)[a:b] * zoom
    lo = s12[a:b, :2] * k
    speed = np.hypot(*np.diff(lo, axis=0).T) * fps / 3840 if len(lo) > 1 else np.zeros(0)
    corr = np.hypot(p[a:b, 0] * k, p[a:b, 1] * k)
    return {"frames": b - a, "zoom": zoom,
            "jitter_rms": round(rms(jit), 2),
            "jitter_p95": round(float(np.percentile(np.linalg.norm(jit, axis=1), 95)), 2) if len(jit) else 0.0,
            "jitter_hf": round(rms(hf), 2),
            "sway_rms": round(rms(sway), 2),
            "pan_fw_s_p90": round(float(np.percentile(speed, 90)), 3) if len(speed) else 0.0,
            "travel_fw": round(float(np.hypot(*(lo[-1] - lo[0])) / 3840), 3) if len(lo) else 0.0,
            "l1_corr_max": round(float(corr.max() * zoom), 1) if len(corr) else 0.0,
            "matched": round(float(good[a:b].mean()), 3) if b > a else 0.0}


def measure(shot: dict) -> dict:
    """Decode the shot with handles (luma at analysis size), analyse it as the stabiliser would, and measure."""
    from .. import io
    from ..gyro.fuse import gyro_fuser
    from ..probe import probe
    from ..track import analyse_track
    clip = probe(shot["src"])
    start = max(0, shot["in"] - HANDLES)
    end = min(clip.frames or shot["out"] + HANDLES, shot["out"] + HANDLES)
    g = io.decode_gray(shot["src"], start, end - start)
    k = clip.width / g.shape[2]
    fuse = gyro_fuser(shot["src"], start, end - start, clip.fps) if clip.has_rtmd else None
    t = analyse_track(g, k, clip.width, clip.height, budget=1.10, smoother="l1", fuse_steps=fuse)
    k4 = 3840 / g.shape[2]           # 4K units for every source width (an HD angle's px would read half)
    del g
    m = metrics(t.path, t.p, t.good, k4, float(clip.fps), shot["in"] - start, shot["out"] - start, shot_zoom(shot))
    return {"name": shot["name"], "in": shot["in"], "out": shot["out"], **m,
            "gyro": t.report.get("gyro", "none"), "r2": t.report.get("r2")}


def rule_call(row: dict, jitter_min: float = JITTER_MIN, sway_min: float | None = SWAY_MIN) -> tuple[str, str]:
    j, s = float(row["jitter_rms"]), float(row["sway_rms"])
    why = []
    if j >= jitter_min:
        why.append(f"jitter {j:.2f} >= {jitter_min}")
    if sway_min is not None and s >= sway_min:
        why.append(f"sway {s:.1f} >= {sway_min}")
    if why:
        return "stabilise", "; ".join(why)
    return "leave", f"jitter {j:.2f} < {jitter_min}" + (f", sway {s:.1f} < {sway_min}" if sway_min is not None else "")


def read_labels(path: Path) -> dict[str, str]:
    """{name: "stabilise" | "leave"} from a shots.selection.json (``selected``) or a {name: call} mapping."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, list):
        return {r["name"]: "stabilise" if r["selected"] else "leave" for r in d if "selected" in r}
    if isinstance(d, dict) and all(v in CALLS for v in d.values()):
        return dict(d)
    raise SystemExit(f"{path}: want a shots.selection.json list or {{name: 'stabilise' | 'leave'}}")


def compare(rows: list[dict], labels: dict[str, str], jitter_min: float = JITTER_MIN,
            sway_min: float | None = SWAY_MIN) -> dict:
    """The rule against the calls: agreement, each disagreement, and the gap each metric leaves between the calls
    (the largest value left alone and the smallest stabilised)."""
    lab = [r for r in rows if r["name"] in labels]
    dis = []
    for r in lab:
        call, why = rule_call(r, jitter_min, sway_min)
        if call != labels[r["name"]]:
            dis.append({"name": r["name"], "call": labels[r["name"]], "rule": call, "why": why,
                        "jitter_rms": r["jitter_rms"], "sway_rms": r["sway_rms"]})
    gap = {}
    for m in ("jitter_rms", "sway_rms"):
        st = [float(r[m]) for r in lab if labels[r["name"]] == "stabilise"]
        lv = [float(r[m]) for r in lab if labels[r["name"]] == "leave"]
        gap[m] = {"leave_max": max(lv, default=None), "stabilise_min": min(st, default=None),
                  "separates": bool(st and lv and max(lv) < min(st))}
    return {"labelled": len(lab), "unlabelled": [r["name"] for r in rows if r["name"] not in labels],
            "agree": len(lab) - len(dis), "disagree": dis, "gap": gap,
            "rule": {"jitter_min": jitter_min, "sway_min": sway_min}}


def load_db(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"note": "", "songs": []}


def record(db_path: Path, song: str, rows: list[dict], labels: dict[str, str], source: str) -> dict:
    """Write one song's measured rows with the editor's calls into the label file (replacing that song's entry)."""
    db = load_db(db_path)
    entry = {"song": song, "recorded": dt.date.today().isoformat(), "source": source,
             "rows": [{**{k: r.get(k) for k in COLUMNS if k in r}, "call": labels.get(r["name"])} for r in rows]}
    db["songs"] = [s for s in db["songs"] if s["song"] != song] + [entry]
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_text(json.dumps(db, indent=1) + "\n")
    return entry


def summary(db: dict, jitter_min: float = JITTER_MIN, sway_min: float | None = SWAY_MIN) -> dict:
    """Every labelled song pooled: the rule's agreement and each metric's gap."""
    rows, labels = [], {}
    for s in db["songs"]:
        for r in s["rows"]:
            if r.get("call") in CALLS:
                key = f"{s['song']}: {r['name']}"
                rows.append({**r, "name": key})
                labels[key] = r["call"]
    out = compare(rows, labels, jitter_min, sway_min)
    out["songs"] = [{"song": s["song"], "labelled": sum(r.get("call") in CALLS for r in s["rows"])} for s in db["songs"]]
    return out


def _from_csv(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            row = {k: (r[k] if k in ("name", "gyro") else (None if r[k] in ("", "None") else float(r[k]))) for k in r}
            out[r["name"]] = {k: int(v) if k in ("in", "out", "frames") and v is not None else v for k, v in row.items()}
    return out


def _report(cmp: dict) -> str:
    sw = cmp["rule"]["sway_min"]
    lines = [f"rule (jitter >= {cmp['rule']['jitter_min']}{f' or sway >= {sw}' if sw is not None else ''}) against the calls: "
             f"{cmp['agree']} of {cmp['labelled']} agree"]
    for d in cmp["disagree"]:
        lines.append(f"  DISAGREE {d['name']}: called {d['call']}, rule says {d['rule']} ({d['why']})")
    for m, g in cmp["gap"].items():
        lines.append(f"  {m}: largest left alone {g['leave_max']}, smallest stabilised {g['stabilise_min']}"
                     f"{'' if g['separates'] else ' (overlap: this metric alone does not separate the calls)'}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if any(x == "--job" or x.startswith("--job=") for x in argv):
        from . import residual
        return residual.main(argv)
    ap = argparse.ArgumentParser(prog="gigsteady eval shake", description=__doc__.split("\n\n")[0])
    ap.add_argument("shots", type=Path, nargs="?")
    ap.add_argument("--out", type=Path, help="CSV of the measurements (a .json beside it holds the rows and calls)")
    ap.add_argument("--labels", type=Path, help="the editor's calls: shots.selection.json or {name: call}")
    ap.add_argument("--jitter", type=float, default=JITTER_MIN)
    ap.add_argument("--sway", type=float, default=SWAY_MIN, help="try a wobble line (off by default: Dean, 2026-12-06)")
    ap.add_argument("--from-csv", type=Path, help="take the metrics from an earlier shake CSV instead of measuring")
    ap.add_argument("--record", metavar="SONG", help="write this song's rows and calls into the label file")
    ap.add_argument("--db", type=Path, help="the label file (default: eval/shake_labels.json, see gigsteady.records)")
    ap.add_argument("--summary", action="store_true", help="the rule against every song in the label file")
    a = ap.parse_args(argv)
    a.db = a.db or default_db()
    if a.summary:
        s = summary(load_db(a.db), a.jitter, a.sway)
        print(", ".join(f"{x['song']} ({x['labelled']} labelled)" for x in s["songs"]))
        print(_report(s))
        return 0
    if a.shots is None:
        ap.error("shots.json is required (or --summary)")
    if a.record and not a.labels:
        ap.error("--record needs --labels: the label file holds the editor's calls beside the numbers")
    shots = json.loads(a.shots.read_text())
    done = _from_csv(a.from_csv) if a.from_csv else {}
    rows = []
    for s in shots:
        if a.from_csv and s["name"] not in done:
            raise SystemExit(f"{s['name']} is not in {a.from_csv}")
        r = done.get(s["name"]) or measure(s)
        r["rule"], r["rule_why"] = rule_call(r, a.jitter, a.sway)
        print(json.dumps(r), flush=True)
        rows.append(r)
    labels = read_labels(a.labels) if a.labels else {}
    for r in rows:
        r["call"] = labels.get(r["name"])
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(COLUMNS), extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        a.out.with_suffix(".json").write_text(json.dumps({"rule": {"jitter_min": a.jitter, "sway_min": a.sway},
                                                          "rows": rows}, indent=1))
    if labels:
        print(_report(compare(rows, labels, a.jitter, a.sway)))
    if a.record:
        e = record(a.db, a.record, rows, labels, source=a.from_csv.name if a.from_csv else a.shots.name)
        print(f"recorded {len(e['rows'])} rows for {a.record} in {a.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
