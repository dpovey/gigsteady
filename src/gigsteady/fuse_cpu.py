"""The de-blur (fusion.py) on the CPU with OpenCV. Blends only the tiles that have weight in them."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .fusion import (AW, CONTRAST_FLOOR, DILATE, LUMA_FLOOR, MAX_RATIO, MIN_SIM, MIN_WEIGHT, TemporalFuser, crispness)
from .prep import prep

TILE = 240   # full-res px (4K); scaled with width
THREADS = 8


def smooth_half(im: np.ndarray, sigma: float) -> np.ndarray:
    """Wide Gaussian blur of a half-res map, computed at quarter res."""
    h, w = im.shape
    q = cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(q, (0, 0), sigma / 2), (w, h), interpolation=cv2.INTER_LINEAR)


class Frame:
    __slots__ = ("full", "width", "Y", "E", "coarse", "crisp", "Q")

    def __init__(self, full: np.ndarray):
        fh, fw = full.shape[:2]
        self.full, self.width = full, fw
        h = cv2.resize(full, (fw // 2, fh // 2), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0
        self.Y = h @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        g = cv2.GaussianBlur(self.Y, (0, 0), 1.5)
        self.E = smooth_half(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2, 6) + 1e-8
        self.coarse = smooth_half(self.Y, 8)
        size = (AW, int(round(fh * AW / fw / 2)) * 2)
        self.crisp = crispness(cv2.resize(self.E, size, interpolation=cv2.INTER_AREA))
        self.Q = prep(cv2.resize(self.Y, size, interpolation=cv2.INTER_AREA) * 255.0)


class Fuser(TemporalFuser):
    FRAME = Frame

    def weights(self, c, ns, warps):
        h, w = c.Y.shape
        L = smooth_half(c.Y, 6) + LUMA_FLOOR
        aligned = [[cv2.warpAffine(im, W, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT) for im in (n.Y, n.E, n.coarse)]
                   for n, W in zip(ns, warps)]
        moving = np.zeros(c.Y.shape, bool)
        if self.contrast > 0:  # motion against local contrast: catches people moving behind haze (bright, flat)
            C = np.sqrt(smooth_half((c.Y - c.coarse) ** 2, 8)) + CONTRAST_FLOOR
        for _, _, coarse in aligned:
            d = np.abs(coarse - c.coarse)
            moving |= d / L > self.tau
            if self.contrast > 0:
                moving |= d / C > self.contrast
        moving = cv2.dilate(moving.astype(np.uint8), np.ones((DILATE, DILATE), np.uint8)).astype(bool)
        out = []
        for Y, E, _ in aligned:
            sim = np.exp(-(smooth_half(np.abs(Y - c.Y), 3) / L / self.tau) ** 2)
            sim[(sim < MIN_SIM) | moving] = 0.0
            r = np.clip((E / c.E) ** self.sharp, 1 / MAX_RATIO, MAX_RATIO)
            out.append((sim * np.where(r > 1, self.denoise + (r - 1), self.denoise * r)).astype(np.float32))
        return out if np.sum(out, axis=0).max() >= MIN_WEIGHT else None

    def blend(self, c, ns, weights, warps):
        fh, fw = c.full.shape[:2]
        hh, hw = c.Y.shape
        total = np.sum(weights, axis=0)
        out = c.full.copy()
        tile = max(16, int(round(TILE * fw / 3840 / 2)) * 2)
        th = tile // 2

        def one(at):
            ty, tx = at
            sl = (slice(ty * 2, ty * 2 + tile), slice(tx * 2, tx * 2 + tile))
            acc = c.full[sl].astype(np.float32)
            size = acc.shape[1::-1]
            tot = np.ones(acc.shape[:2], np.float32)
            gx, gy = np.meshgrid(np.arange(tx * 2, tx * 2 + size[0], dtype=np.float32),
                                 np.arange(ty * 2, ty * 2 + size[1], dtype=np.float32))
            for n, w, W in zip(ns, weights, warps):
                wt = cv2.resize(w[ty:ty + th, tx:tx + th], size, interpolation=cv2.INTER_LINEAR)
                if wt.max() < MIN_WEIGHT:
                    continue
                mx = (W[0, 0] * gx + W[0, 1] * gy + W[0, 2]).astype(np.float32)
                my = (W[1, 0] * gx + W[1, 1] * gy + W[1, 2]).astype(np.float32)
                nt = cv2.remap(n.full, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                acc += nt.astype(np.float32) * wt[..., None]
                tot += wt
            out[sl] = np.clip(acc / tot[..., None], 0, 65535).astype(np.uint16)

        tiles = [(ty, tx) for ty in range(0, hh, th) for tx in range(0, hw, th)
                 if total[ty:ty + th, tx:tx + th].max() >= MIN_WEIGHT]
        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(one, tiles))
        return out
