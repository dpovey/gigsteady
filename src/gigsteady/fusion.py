"""Temporal fusion for vibration blur on fixed cameras: which frames, which pixels, how much.

Each stabilised frame is cached with half-res luminance, a crispness map and an ECC input. For output frame t:

  1. Candidates: neighbours within +-radius at least min_gain (5%) crisper overall. None -> frame t as is.
  2. Align each candidate to frame t: sub-pixel ECC (shift + rotation) on lighting-normalised gradients at 960 px.
     (Dense optical flow was tried: on dark, hazy Log footage it reported 18-64 px row shifts where the true wobble is
     ~5 px, and flagged ~90% of the frame as moving.)
  3. Weights per pixel: crispness ratio ** sharp, capped x16 after the exponent (uncapped, ratio**8 reached ~1e9 and
     overrode the similarity gate), minus 1, times a similarity gate; zero wherever any candidate differs at coarse
     scale (sigma 8), dilated 31 px: moving areas are off limits (without it a waving hand came out with repeated
     fingers). Crispness is squared edge steepness after light smoothing (a band-pass score rewarded doubled edges).
  4. Blend at full size.

denoise > 0 also lets equally crisp neighbours in (classic temporal denoise, slightly softer).

This module holds every decision; the array work is in fuse_cpu (OpenCV) and gpu (PyTorch), one subclass each.
"""
from collections import OrderedDict

import numpy as np

from .register import ecc

AW = 960                # width the alignment and the whole-frame crispness score work at
CRISP_SHARE = 20        # the crispness score is the mean of the sharpest 1/20 of the picture
MIN_CC, MAX_SHIFT = 0.5, 4.0     # an alignment below this correlation, or longer than this at 960 px, isn't trusted
LUMA_FLOOR = 0.01
CONTRAST_FLOOR = 0.005  # ~5 10-bit codes: below this, local contrast is noise
DILATE = 31             # half-res px around anything that moves
MIN_SIM, MAX_RATIO, MIN_WEIGHT = 0.3, 16.0, 0.02


def crispness(edge_map: np.ndarray) -> float:
    """One number per frame from its edge map at AW wide."""
    k = edge_map.size // CRISP_SHARE
    return float(np.partition(edge_map, -k, axis=None)[-k:].mean())


def scaled(W: np.ndarray, k: float) -> np.ndarray:
    """A warp found at AW wide, for a picture k times as wide."""
    out = W.astype(np.float64).copy()
    out[:, 2] *= k
    return out


class TemporalFuser:
    """add() each stabilised frame in order, then output(t) once its +-radius neighbours are in.

    A backend gives FRAME (a cache entry with .crisp, .Q, .width) and `weights` and `blend`."""

    FRAME: type

    def __init__(self, radius=4, sharp=8.0, denoise=0.0, tau=0.06, min_gain=0.05, contrast=0.4):
        self.radius, self.sharp, self.denoise, self.tau, self.min_gain = radius, sharp, denoise, tau, min_gain
        self.contrast = contrast     # 0 = no local-contrast test
        self.cache: "OrderedDict[int, object]" = OrderedDict()
        self.stats = {"frames": 0, "fused": 0, "pairs": 0}

    def add(self, idx: int, warped_full) -> None:
        self.cache[idx] = self.FRAME(warped_full)

    def drop_before(self, idx: int) -> None:
        for k in [k for k in self.cache if k < idx]:
            del self.cache[k]

    def candidates(self, t: int) -> list[int]:
        js = [j for j in range(t - self.radius, t + self.radius + 1) if j != t and j in self.cache]
        if self.denoise == 0:
            js = [j for j in js if self.cache[j].crisp > self.cache[t].crisp * (1 + self.min_gain)]
        return js

    def align(self, c, n) -> np.ndarray:
        """W at AW wide with n(W x) ~ c(x). Both frames are already stabilised, so a poor fit falls back to none."""
        W, cc = ecc(c.Q, n.Q, None, np.eye(2, 3, dtype=np.float32))
        if W is None or cc < MIN_CC or np.hypot(W[0, 2], W[1, 2]) > MAX_SHIFT:
            return np.eye(2, 3, dtype=np.float32)
        return W

    def output(self, t: int):
        self.stats["frames"] += 1
        c = self.cache[t]
        ns = [self.cache[j] for j in self.candidates(t)]
        if not ns:
            return c.full
        self.stats["pairs"] += len(ns)
        warps = [self.align(c, n) for n in ns]
        weights = self.weights(c, ns, [scaled(W, c.width / 2 / AW) for W in warps])
        if weights is None:
            return c.full
        self.stats["fused"] += 1
        return self.blend(c, ns, weights, [scaled(W, c.width / AW) for W in warps])

    def weights(self, c, ns: list, warps: list):
        """Per-candidate half-res weight maps, or None when nothing reaches MIN_WEIGHT."""
        raise NotImplementedError

    def blend(self, c, ns: list, weights: list, warps: list):
        raise NotImplementedError
