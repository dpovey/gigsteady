"""Track mode, for handheld cameras: follow the camera frame to frame, then plan a smooth path.

Steps across a light jump or strobe (correlation < 0.4) are not trusted: they are filled from the neighbouring
steps, or from the gyro when the camera recorded one (gyro.fuse), so a lighting change can't kick the picture.

Smoother "l1" (default, paths.plan): the least-jerk path that never needs more crop than the budget; held still
where it can be, constant-speed pans, smooth eases between. "gauss": one Gaussian sigma for the whole shot,
lowered until the crop fits the budget.
"""
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .paths import plan
from .prep import prep
from .register import ecc, in_chunks, params
from .warp import needed_zoom


@dataclass
class TrackResult:
    p: np.ndarray          # (n, 4) correction frame -> planned path, analysis px
    good: np.ndarray       # (n,) step matched by the picture
    corr: np.ndarray       # (n,) step ECC correlation
    path: np.ndarray       # (n, 4) raw camera path
    steps: np.ndarray      # (n, 4) steps used (after filling / gyro fusion)
    report: dict = field(default_factory=dict)
    picture: np.ndarray | None = None   # (n, 4) picture-only steps, before gyro fusion


def picture_steps(g: np.ndarray, min_cc: float = 0.4, region: np.ndarray | None = None):
    """Frame-to-frame (dx, dy, rot, scale) steps prev -> cur, unmatched steps filled by interpolation.
    region: optional (h, w) mask at analysis size; matching then uses only the textured part of it (the top 40% of
    the region's own pixels), e.g. a ring along the frame edges to follow the background instead of a performer."""
    return region_steps(g, [region], min_cc)[0]


def region_steps(g: np.ndarray, regions: list, min_cc: float = 0.4) -> list[tuple]:
    """picture_steps for several regions (None: the whole frame) in one pass."""
    insides = [None if r is None else r.astype(bool) for r in regions]
    if any(i is not None and not i.any() for i in insides):
        raise ValueError("picture_steps: empty region")
    n = len(g)
    if not n:
        raise ValueError("picture_steps: no frames")

    def run(chunk):
        out, a = [], prep(g[chunk[0] - 1])
        for i in chunk:
            b = prep(g[i])
            blur = cv2.GaussianBlur(a, (0, 0), 3)
            fits = []
            for inside in insides:
                if inside is None:
                    m = (blur > np.percentile(a, 60)).astype(np.uint8)
                else:
                    m = ((blur > np.percentile(a[inside], 60)) & inside).astype(np.uint8)
                fits.append(step(a, b, m, min_cc))
            out.append(fits)
            a = b
        return out

    fits = [[(np.eye(2, 3), 1.0)] * len(regions), *in_chunks(run, np.arange(1, n))]
    return [_filled([f[r][0] for f in fits], [f[r][1] for f in fits], n) for r in range(len(regions))]


def step(a: np.ndarray, b: np.ndarray, mask: np.ndarray, min_cc: float):
    """(warp a -> b or None, correlation) for two prepped frames. ECC from no movement finds steps up to about 7 px
    (28 px at 4K); past that, or when it fails, it starts again from the shift phase correlation finds.

    That shift can be a sweeping light's, not the camera's. So a retried fit must be near perfect, or the picture must
    match nowhere when held still: under moving lights, whatever is lit of a still set shows through."""
    W, cc = ecc(a, b, mask, np.eye(2, 3, dtype=np.float32))
    if W is None or cc < min_cc:
        window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(a * window, b * window)     # given a window, OpenCV multiplies a and b in place
        W2, cc2 = ecc(a, b, mask, np.array([[1, 0, dx], [0, 1, dy]], np.float32))
        if W2 is not None and cc2 > cc and (cc2 >= SURE or still_match(a, b) < STILL):
            W, cc = W2, cc2
    return (W if W is not None and cc >= min_cc else None), cc


SURE = 0.95
STILL = 0.10    # most real pans of 10-40 px measured under 0.10; a still set with a third of it lit, 0.13 or more


def still_match(a: np.ndarray, b: np.ndarray, rows: int = 4, cols: int = 6) -> float:
    """How well two prepped frames match without moving either: the upper quartile of the correlation over a
    grid of tiles. Not the median: at a gig, most of the frame can be dark, and dark tiles match nothing."""
    tiles = [(ta, tb) for ra, rb in zip(np.array_split(a, rows), np.array_split(b, rows))
             for ta, tb in zip(np.array_split(ra, cols, 1), np.array_split(rb, cols, 1))]
    return float(np.percentile([float(cv2.matchTemplate(x, y, cv2.TM_CCOEFF_NORMED)[0, 0]) for x, y in tiles], 75))


def _filled(steps: list, corr: list, n: int) -> tuple:
    sp = np.array([params(W) if W is not None else (np.nan,) * 4 for W in steps])
    good = ~np.isnan(sp[:, 0])
    idx = np.arange(n)
    for k in range(4):
        sp[:, k] = np.interp(idx, idx[good], sp[good, k]) if good.any() else (1.0 if k == 3 else 0.0)
    return sp, good, np.array(corr)


EDGE = 0.18   # edge ring width, share of the frame width / height on each side


def edge_ring(h: int, w: int, edge: float = EDGE, inset: float = 0.0) -> np.ndarray:
    """(h, w) uint8 mask of a ring along the frame edges: in a close-up, mostly the stage and set behind the subject.
    The ring runs from `inset` to `edge` of the width and height in from each side."""
    m = np.zeros((h, w), np.uint8)
    m[int(h * inset):h - int(h * inset), int(w * inset):w - int(w * inset)] = 1
    m[int(h * edge):h - int(h * edge), int(w * edge):w - int(w * edge)] = 0
    return m


def camera_path(sp: np.ndarray) -> np.ndarray:
    """Absolute path (first frame -> each frame) in parameter space (small-angle approximation)."""
    return np.column_stack([np.cumsum(sp[:, 0]), np.cumsum(sp[:, 1]), np.cumsum(sp[:, 2]), np.cumprod(sp[:, 3])])


def _correction(smooth: np.ndarray, path: np.ndarray) -> np.ndarray:
    return np.column_stack([smooth[:, 0] - path[:, 0], smooth[:, 1] - path[:, 1], smooth[:, 2] - path[:, 2],
                            smooth[:, 3] / path[:, 3]])


def gauss_smooth(path: np.ndarray, sig: float) -> np.ndarray:
    pad = int(3 * sig)
    ext = np.pad(path, ((pad, pad), (0, 0)), mode="reflect", reflect_type="odd")
    ker = cv2.getGaussianKernel(2 * pad + 1, sig).ravel()
    return np.column_stack([np.convolve(ext[:, k], ker, "valid") for k in range(4)])


def analyse_track(g: np.ndarray, k: float, fw: int, fh: int, budget: float = 1.10, smoother: str = "l1",
                  sigma: float = 10.0, fuse_steps: Callable | None = None, steps=None,
                  region: str = "whole") -> TrackResult:
    """g: (n, h, w) uint8 luma at analysis size; k = full width / analysis width.
    fuse_steps(steps, corr_where_good) -> (steps, report), e.g. gyro fusion; optional.
    steps: precomputed picture_steps(g) output, to share between several planners.
    region: "whole" frame, or "edges" (edge_ring): match only the edges, so a close-up is held on the background and
    the subject moves as shot (see eval/residual.py for when the two disagree)."""
    n, ah, aw = g.shape
    if steps is not None and region != "whole":
        raise ValueError("region applies when analyse_track computes the steps; pass steps from picture_steps(region=...)")
    if steps is None:
        steps = picture_steps(g, region=edge_ring(ah, aw) if region == "edges" else None)
    sp, good, corr = steps
    pic = sp.copy()
    sp = sp.copy()
    report: dict = {}
    if fuse_steps is not None:
        sp, report = fuse_steps(sp, np.where(good, corr, 0.0))
    path = camera_path(sp)
    zoom = lambda c: needed_zoom(c, k, fw, fh)  # noqa: E731
    if smoother == "l1" and budget:
        eff = budget
        for _ in range(4):  # the margin maths is small-angle; tighten if the real crop overshoots
            c = _correction(plan(path, eff, aw, ah), path)
            if zoom(c) <= budget + 0.006:
                break
            eff = 1 + (eff - 1) * 0.9
        report["smoother"] = "l1"
        return TrackResult(c, good, corr, path, sp, report, pic)
    c = _correction(gauss_smooth(path, sigma), path)
    if budget and zoom(c) > budget:
        lo, hi = 1.0, sigma  # bisect the strongest smoothing that fits the budget
        for _ in range(8):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if zoom(_correction(gauss_smooth(path, mid), path)) <= budget else (lo, mid)
        sigma = lo
        c = _correction(gauss_smooth(path, sigma), path)
    report.update(smoother="gauss", sigma=round(float(sigma), 2))
    return TrackResult(c, good, corr, path, sp, report, pic)
