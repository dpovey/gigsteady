"""Write the synthetic fixtures in this folder (made-up numbers in the shape of the recorded ones; no show data).

  python tests/synthetic/make_fixtures.py

boundaries.json   pair rows (scale, inliers) around the overlay boundaries of one made-up render, one case per rule
                  of `gigsteady resolve boundaries`; the expected results are in tests/unit/test_boundaries.py.
shots.json        a shot list in the recorded format (name, src, start, n, rec_start).
motion/*.csv      a correction path per shot in the prototype's format (4K pixels), for the lock parity test.
shake_labels.json a label file in the recorded format of `gigsteady dev shake --record`: one made-up song, its
                  cuts' numbers and stabilise / leave calls; the expected results are in tests/unit/test_shake.py.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECORD_IN, FRAMES = 1000, 600


def boundaries() -> dict:
    rng = np.random.default_rng(11)
    pairs: dict[int, list] = {}

    def around(k, scale=1.0, inliers=900, base=1.0, spread=6):
        """Same-picture pairs k-spread..k+spread at `base` (camera zoom per frame), pair k itself at scale/inliers."""
        for j in range(k - spread, k + spread + 1):
            if 1 <= j < FRAMES:
                pairs[j] = [round(base * float(np.exp(rng.normal(0, 0.002))), 5), int(rng.integers(600, 1400))]
        pairs[k] = [None if scale is None else round(scale, 5), inliers]

    overlays = [
        # through-edit: the stabilised crop reads as a x1.10 zoom jump (fails); its end cuts to another camera
        {"name": "A_rec1100", "record_start": 1100, "record_end": 1180},
        # cut in from another camera (few inliers); its end steps x1.01, under the noise floor
        {"name": "B_rec1250", "record_start": 1250, "record_end": 1300},
        # deliberate wide/tight cuts between two framings of the same stage: x2.35 in, x0.45 out (same picture, pass)
        {"name": "C_rec1350", "record_start": 1350, "record_end": 1400},
        # slow camera zoom across the edit (the pair moves with its neighbours); the end pair did not register
        {"name": "D_rec1450", "record_start": 1450, "record_end": 1460},
        # a punch-out: x1/1.08 (fails); its end cuts to another camera
        {"name": "E_rec1520", "record_start": 1520, "record_end": 1540},
        # starts with too few measured neighbours; ends past the end of the render (skipped)
        {"name": "F_rec1597", "record_start": 1597, "record_end": 1650},
    ]
    around(100, 1.10, 1000)
    around(180, 0.97, 9)
    around(250, 1.0, 11)
    around(300, 1.01, 950)
    around(350, 2.35, 120)
    around(400, 0.45, 110)
    around(450, 1.006 ** 1, 800, base=1.006)
    around(460, None, 0, base=1.006)
    around(520, 1 / 1.08, 900)
    around(540, 1.02, 7)
    pairs[597] = [1.05, 900]
    pairs[599] = [1.0, 900]
    return {"render": "synthetic render (25 fps)", "record_in": RECORD_IN, "frames": FRAMES, "overlays": overlays,
            "pairs": {str(k): pairs[k] for k in sorted(pairs)}}


SHOTS = [{"name": "LOCK_synth_a", "src": "synthetic/card1/clip0001.MP4", "start": 5000, "n": 80, "rec_start": 12000},
         {"name": "LOCK_synth_b", "src": "synthetic/card1/clip0002.MP4", "start": 200, "n": 40, "rec_start": 13000}]


def motion(shot: dict, seed: int) -> list[dict]:
    """A hand-held-ish correction path: smooth drift plus shake, in 4K pixels (4x the 960-wide analysis frame)."""
    rng = np.random.default_rng(seed)
    n = shot["n"]
    drift = np.cumsum(rng.normal(0, 0.8, (n, 2)), 0)
    xy = drift - drift.mean(0) + rng.normal(0, 4.0, (n, 2))
    rot = rng.normal(0, 0.03, n)
    return [{"frame": shot["start"] + k, "dx_4k": f"{xy[k, 0]:.2f}", "dy_4k": f"{xy[k, 1]:.2f}",
             "rot_deg": f"{rot[k]:.4f}", "scale": "1.00000", "ecc_corr": f"{0.85 + 0.1 * math.sin(k / 7):.4f}",
             "matched": 1} for k in range(n)]


# name, jitter_rms, sway_rms, call (px rms at 4K). Jitter alone separates the calls (2.4 left, 3.2 stabilised); the
# first cut has a big wobble and was left alone, so a 100 px wobble line disagrees on it alone. The last is uncalled.
SHAKE_ROWS = (("S_rec1100", 0.9, 109.0, "leave"), ("S_rec1300", 1.6, 12.0, "leave"), ("S_rec1500", 2.4, 30.0, "leave"),
              ("S_rec1700", 3.2, 8.0, "stabilise"), ("S_rec1900", 4.1, 25.0, "stabilise"),
              ("S_rec2100", 6.0, 60.0, "stabilise"), ("S_rec2300", 5.0, 5.0, None))


def shake_labels() -> dict:
    rows = []
    for i, (name, jitter, sway, call) in enumerate(SHAKE_ROWS):
        rows.append({"name": name, "in": 100 * i, "out": 100 * i + 60, "frames": 60, "zoom": 1.0, "jitter_rms": jitter,
                     "jitter_p95": round(jitter * 1.6, 2), "sway_rms": sway, "pan_fw_s_p90": 0.02, "travel_fw": 0.01,
                     "l1_corr_max": 40.0, "matched": 1.0, "gyro": "used", "r2": 0.9, "call": call})
    return {"note": "Synthetic: made-up numbers and calls in the shape of eval/shake_labels.json.",
            "songs": [{"song": "Synthetic song A", "recorded": "2026-01-01", "source": "synthetic.csv", "rows": rows}],
            "rule": {"jitter_min": 3.0, "sway_min": None, "ruling": "made up: stabilise on jitter_rms >= 3 px only"}}


def main():
    (HERE / "boundaries.json").write_text(json.dumps(boundaries(), indent=1) + "\n")
    (HERE / "shots.json").write_text(json.dumps(SHOTS, indent=1) + "\n")
    (HERE / "shake_labels.json").write_text(json.dumps(shake_labels(), indent=1) + "\n")
    (HERE / "motion").mkdir(exist_ok=True)
    for i, s in enumerate(SHOTS):
        rows = motion(s, 20 + i)
        with open(HERE / "motion" / f"{s['name']}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
