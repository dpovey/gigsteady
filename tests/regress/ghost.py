"""How much the de-blur changes a region where people move, against the rest of the frame."""
import subprocess

import numpy as np

W, H = 1920, 1080


def frames(path: str):
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vf",
                          f"format=gbrp16le,scale={W}:{H}:flags=area,format=gray16le", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE)
    while len(b := p.stdout.read(W * H * 2)) == W * H * 2:
        yield np.frombuffer(b, np.uint16).reshape(H, W).astype(np.float32) / 64
    p.wait()


def ghost(plain: str, fused: str, box: tuple[int, int, int, int]):
    """Per frame: (mean |fused - plain| inside box, same outside), 10-bit luma codes at half resolution."""
    x, y, w, h = (v // 2 for v in box)
    g, act = [], []
    for P, Fz in zip(frames(plain), frames(fused)):
        d = np.abs(Fz - P)
        inside = d[y:y + h, x:x + w]
        g.append(float(inside.mean()))
        act.append(float((d.sum() - inside.sum()) / (d.size - inside.size)))
    return np.array(g), np.array(act)
