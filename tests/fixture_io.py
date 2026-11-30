"""Readers for the fixture formats (recorded or synthetic): boundary pair rows, shot lists, motion paths."""
import csv
import json
from pathlib import Path

import numpy as np


def load_boundaries(path: Path) -> tuple[dict, dict[int, tuple[float, int]]]:
    """A boundaries fixture and its pair rows: frame -> (scale, inliers), nan where the pair did not register."""
    d = json.loads(Path(path).read_text())
    pairs = {int(k): (v[0] if v[0] is not None else float("nan"), v[1]) for k, v in d["pairs"].items()}
    return d, pairs


def find_shot(path: Path, name: str) -> dict:
    return next(x for x in json.loads(Path(path).read_text()) if x["name"] == name)


def read_motion(path: Path) -> tuple[int, int, np.ndarray]:
    """A motion path CSV: (first frame, frame count, (n, 2) dx/dy in 4K pixels)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return int(rows[0]["frame"]), len(rows), np.array([[float(r["dx_4k"]), float(r["dy_4k"])] for r in rows])
