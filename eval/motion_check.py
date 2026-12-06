"""Frame-to-frame motion and sharpness of a placed shot, in the source, the gigsteady output, the Render in Place file
and the delivered render, aligned on record frames.

Usage: .venv/bin/python eval/motion_check.py <job_dir> <shot> <out_dir> [--rip FILE] [--render FILE --render-zero N]

Each stream is decoded once at 960 px wide, luma only, two frames held at a time. Per step (frame t-1 -> t):
- a 4 x 3 grid of tiles, each phase-correlated on a high-passed image (lighting changes mostly cancel);
- a similarity fit (dx, dy, rot, scale) to the tile shifts, weighted by the phase-correlation peak, one round of
  outlier rejection;
- non-rigid residual = rms of tile shift minus the fit (rolling-shutter jello and parallax show up here, because the
  stabiliser's warp is one similarity per frame and cannot remove them);
- shear = top-row dx minus bottom-row dx (rolling shutter under a horizontal shake).
Per frame: sharpness = mean |Laplacian| of the high-passed image, and its directional split (x vs y gradient energy),
so blurred frames can be set against how much the picture moves on that step.
All pixel figures are scaled to 4K (x4). Writes <out_dir>/<shot>_<stream>.csv per stream and prints a summary.
For the RiP / render streams it also writes <shot>_align_<stream>.csv: per record frame, high-pass NCC against the
gigsteady output at offsets -1, 0, +1 and a least-squares blend weight (render ~ a*out[t] + b*out[t+1]).
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gigsteady.io import _input  # noqa: E402
from gigsteady.probe import probe  # noqa: E402

W, H, K = 960, 540, 4.0
COLS, ROWS = 4, 3


def frames(path: str, start: int, n: int):
    clip = probe(path)
    p = subprocess.Popen([*_input(clip, start, n), "-vf", f"scale={W}:{H}:flags=area,format=gray",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    try:
        while len(b := p.stdout.read(W * H)) == W * H:
            yield np.frombuffer(b, np.uint8).reshape(H, W).astype(np.float32)
    finally:
        p.stdout.close()
        p.wait()


def hp(g: np.ndarray) -> np.ndarray:
    return g - cv2.GaussianBlur(g, (0, 0), 6)


def tiles():
    tw, th = W // COLS, H // ROWS
    return [(c * tw, r * th, tw, th) for r in range(ROWS) for c in range(COLS)]


TILES = tiles()
WIN = cv2.createHanningWindow((W // COLS, H // ROWS), cv2.CV_32F)


def step(a: np.ndarray, b: np.ndarray) -> dict:
    pts, sh, wt = [], [], []
    for x, y, w, h in TILES:
        (dx, dy), r = cv2.phaseCorrelate(a[y:y + h, x:x + w], b[y:y + h, x:x + w], WIN)
        pts.append((x + w / 2 - W / 2, y + h / 2 - H / 2))
        sh.append((dx, dy))
        wt.append(max(r, 1e-3))
    P, S, w8 = np.array(pts), np.array(sh), np.array(wt)
    keep = np.ones(len(P), bool)
    for _ in range(2):
        # similarity: [dx, dy] = [t_x - th*y + s*x, t_y + th*x + s*y]
        A = np.zeros((2 * keep.sum(), 4))
        Pk, Sk, wk = P[keep], S[keep], np.sqrt(w8[keep])
        A[0::2] = np.column_stack([np.ones(len(Pk)), np.zeros(len(Pk)), -Pk[:, 1], Pk[:, 0]])
        A[1::2] = np.column_stack([np.zeros(len(Pk)), np.ones(len(Pk)), Pk[:, 0], Pk[:, 1]])
        y = Sk.reshape(-1)
        ww = np.repeat(wk, 2)
        sol, *_ = np.linalg.lstsq(A * ww[:, None], y * ww, rcond=None)
        full = np.zeros((2 * len(P), 4))
        full[0::2] = np.column_stack([np.ones(len(P)), np.zeros(len(P)), -P[:, 1], P[:, 0]])
        full[1::2] = np.column_stack([np.zeros(len(P)), np.ones(len(P)), P[:, 0], P[:, 1]])
        res = (S.reshape(-1) - full @ sol).reshape(-1, 2)
        rn = np.hypot(res[:, 0], res[:, 1])
        new = rn <= max(3 * np.median(rn[keep]), 1.0)
        if new.sum() < 6 or (new == keep).all():
            break
        keep = new
    top, bot = S[:COLS, 0], S[-COLS:, 0]
    return {"dx": sol[0] * K, "dy": sol[1] * K, "rot_deg": np.degrees(sol[2]), "scale": sol[3],
            "nonrigid": float(np.sqrt((rn[keep] ** 2).mean())) * K, "outliers": int((~keep).sum()),
            "shear": float(np.median(top) - np.median(bot)) * K, "peak": float(np.median(w8))}


def sharp(g: np.ndarray) -> dict:
    h = hp(g)
    gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0), cv2.Sobel(h, cv2.CV_32F, 0, 1)
    return {"sharp": float(np.abs(cv2.Laplacian(h, cv2.CV_32F)).mean()), "ex": float((gx ** 2).mean()),
            "ey": float((gy ** 2).mean())}


def measure(path: str, start: int, n: int) -> list[dict]:
    rows, prev = [], None
    for i, f in enumerate(frames(path, start, n)):
        h = hp(f)
        r = {"i": i, **sharp(f)}
        if prev is not None:
            r.update(step(prev, h))
        rows.append(r)
        prev = h
    return rows


def summary(rows: list[dict]) -> dict:
    st = [r for r in rows if "dx" in r]
    d = np.array([[r["dx"], r["dy"]] for r in st])
    path = np.cumsum(d, 0)
    ker = np.ones(9) / 9
    sm = np.column_stack([np.convolve(np.pad(path[:, k], 4, mode="edge"), ker, "valid") for k in range(2)])
    jit = path - sm
    acc = np.diff(d, axis=0)
    speed = np.hypot(d[:, 0], d[:, 1])
    sh = np.array([r["sharp"] for r in rows])[1:]
    nr = np.array([r["nonrigid"] for r in st])
    shear = np.array([r["shear"] for r in st])
    rot = np.array([r["rot_deg"] for r in st])
    return {"n": len(rows), "speed_med": np.median(speed), "speed_p90": np.percentile(speed, 90),
            "jitter_rms": np.sqrt((jit[4:-4] ** 2).sum(1).mean()), "accel_rms": np.sqrt((acc ** 2).sum(1).mean()),
            "accel_max": np.hypot(acc[:, 0], acc[:, 1]).max(), "accel_max_at": int(np.argmax(np.hypot(acc[:, 0], acc[:, 1]))) + 2,
            "rot_jit_deg": np.std(np.diff(rot)), "nonrigid_med": np.median(nr), "nonrigid_p90": np.percentile(nr, 90),
            "shear_rms": np.sqrt((shear ** 2).mean()), "sharp_cv": np.std(sh) / np.mean(sh),
            "sharp_hf": np.std(sh - np.convolve(np.pad(sh, 2, mode="edge"), np.ones(5) / 5, "valid")) / np.mean(sh)}


def align(out_path: str, out_start: int, other: str, other_start: int, n: int) -> list[dict]:
    """Per record frame: NCC of the other stream against output frames t-1, t, t+1, and a blend weight."""
    rows, buf = [], []
    o = frames(out_path, max(out_start - 1, 0), n + 2)
    first = hp(next(o))
    buf = [first, first] if out_start == 0 else [first, hp(next(o))]   # no frame before 0: repeat it
    for i, g in enumerate(frames(other, other_start, n)):
        try:
            buf.append(hp(next(o)))
        except StopIteration:
            buf.append(buf[-1])
        prv, cur, nxt = buf[-3], buf[-2], buf[-1]
        h = hp(g)

        def ncc(a, b):
            a, b = a - a.mean(), b - b.mean()
            return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

        A = np.column_stack([prv.ravel(), cur.ravel(), nxt.ravel()])
        coef, *_ = np.linalg.lstsq(A, h.ravel(), rcond=None)
        rows.append({"i": i, "ncc_prev": ncc(h, prv), "ncc_cur": ncc(h, cur), "ncc_next": ncc(h, nxt),
                     "w_prev": coef[0], "w_cur": coef[1], "w_next": coef[2]})
    return rows


def write(path: Path, rows: list[dict]) -> None:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "i", k))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("shot")
    ap.add_argument("out")
    ap.add_argument("--rip")
    ap.add_argument("--render")
    ap.add_argument("--render-zero", type=int, default=0, help="timeline frame of render file frame 0")
    ap.add_argument("--extra-before", type=int, default=0, help="also measure this many handle frames before")
    a = ap.parse_args()
    job, out = Path(a.job), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = next(r for r in csv.DictReader((job / "manifest.csv").open()) if r["name"] == a.shot)
    rec, src_in, n = int(m["record_start"]), int(m["src_in"]), int(m["record_end"]) - int(m["record_start"])
    h_in = int(m["handle_in"])
    streams = {"source": (m["src"], src_in), "output": (m["output"], h_in)}
    if a.rip:
        streams["rip"] = (a.rip, 0)
    if a.render:
        streams["render"] = (a.render, rec - a.render_zero)
    summ = {}
    for name, (p, s) in streams.items():
        rows = measure(p, s, n)
        write(out / f"{a.shot}_{name}.csv", rows)
        summ[name] = {k: round(float(v), 3) for k, v in summary(rows).items()}
        print(a.shot, name, summ[name], flush=True)
    for name in ("rip", "render"):
        if name in streams:
            rows = align(m["output"], h_in, *streams[name], n)
            write(out / f"{a.shot}_align_{name}.csv", rows)
            best = np.array([np.argmax([r["ncc_prev"], r["ncc_cur"], r["ncc_next"]]) - 1 for r in rows])
            wn = np.array([max(abs(r["w_prev"]), abs(r["w_next"])) / max(abs(r["w_cur"]), 1e-6) for r in rows])
            summ[f"align_{name}"] = {"frames_not_current": int((best != 0).sum()), "ncc_cur_min": round(min(r["ncc_cur"] for r in rows), 3),
                                     "neighbour_weight_max": round(float(wn.max()), 3), "neighbour_weight_med": round(float(np.median(wn)), 3)}
            print(a.shot, f"align_{name}", summ[f"align_{name}"], flush=True)
    (out / f"{a.shot}_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
