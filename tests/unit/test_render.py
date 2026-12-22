"""`stabilise` with its defaults on a made-up stage, and the de-blur on its own: the CPU and GPU versions agree."""
import json
import subprocess

import cv2
import numpy as np
import pytest

from gigsteady import cli, io
from gigsteady.fuse_cpu import Fuser
from gigsteady.probe import probe
from gigsteady.register import to_matrix

W, H = 960, 540


def stage(seed=0) -> np.ndarray:
    """A textured still, float 0..1."""
    rng = np.random.default_rng(seed)
    f = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 3)
    f = 0.25 + 0.25 * (f - f.min()) / np.ptp(f)
    for _ in range(60):
        x, y, w, h = (int(v) for v in (rng.integers(0, W - 80), rng.integers(0, H - 80), *rng.integers(15, 80, 2)))
        cv2.rectangle(f, (x, y), (x + w, y + h), float(rng.uniform(0.1, 0.8)), 2)
    return f


def moved(f, x, y) -> np.ndarray:
    return cv2.warpAffine(f, to_matrix(x, y, 0, 1), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def smeared(f, px: int) -> np.ndarray:
    """The blur of a frame shot while the camera dropped px."""
    return cv2.blur(f, (1, px), borderType=cv2.BORDER_REFLECT)


def clip(path, frames) -> str:
    raw = b"".join(np.clip(f * 255, 0, 255).astype(np.uint8).tobytes() for f in frames)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "25", "-i", "-",
                    "-c:v", "libx264", "-crf", "8", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-y", str(path)],
                   input=raw, check=True)
    return str(path)


def edge(f: np.ndarray) -> float:
    return float((cv2.Sobel(f.astype(np.float32), cv2.CV_32F, 0, 1) ** 2).mean())


def shake(path: str, start: int, n: int) -> float:
    """RMS frame-to-frame movement, px."""
    g = io.decode_gray(path, start, n, width=W).astype(np.float32)
    win = cv2.createHanningWindow((W - 200, H - 200), cv2.CV_32F)
    c = [f[100:-100, 100:-100] for f in g]
    return float(np.sqrt(np.mean([np.square(cv2.phaseCorrelate(a, b, win)[0]).sum() for a, b in zip(c, c[1:])])))


def run(src, out, *flags) -> dict:
    assert cli.main(["stabilise", src, "--in", "10", "--out", "35", "--handles", "5", "--min-free-gb", "0",
                     "-o", str(out), *flags]) == 0
    c = probe(str(out))
    assert (c.codec, c.frames, c.width, c.height) == ("prores", 35, W, H)
    return json.loads(out.with_suffix(".json").read_text())


@pytest.mark.parametrize("flags", [(), ("--cpu",)])
def test_a_fixed_camera_is_held_still_and_its_blurred_frames_sharpened(tmp_path, flags):
    rng, base = np.random.default_rng(1), stage()
    frames = [moved(base, *rng.normal(0, 1.5, 2)) for _ in range(45)]
    frames[25] = smeared(frames[25], 5)
    src = clip(tmp_path / "in.mp4", frames)
    rep = run(src, tmp_path / "o.mov", *flags)
    assert rep["mode"] == "lock" and rep["fusion"]["fused"] >= 1
    assert shake(str(tmp_path / "o.mov"), 0, 35) < 0.2 * shake(src, 5, 35)
    g = io.decode_gray(str(tmp_path / "o.mov"), 0, 35, width=W)
    near = edge(g[20])
    assert edge(io.decode_gray(src, 25, 1, width=W)[0]) < 0.6 * near and near > 0.7 * edge(g[25])   # source frame 25


def test_a_moving_camera_is_smoothed_and_keeps_moving(tmp_path):
    rng, base = np.random.default_rng(2), stage()
    src = clip(tmp_path / "in.mp4", [moved(base, 2.5 * i + rng.normal(0, 1.5), rng.normal(0, 1.5)) for i in range(45)])
    rep = run(src, tmp_path / "o.mov")
    assert rep["mode"] == "track" and rep["lock_rejected"] == "moved" and 1 < rep["zoom"] <= 1.11
    path = np.genfromtxt(tmp_path / "o.csv", delimiter=",", names=True)
    assert len(path) == 35 and path["frame"][0] == 5
    g = io.decode_gray(str(tmp_path / "o.mov"), 0, 35, width=W).astype(np.float32)[:, 100:-100, 100:-100]
    win = cv2.createHanningWindow(g.shape[:0:-1], cv2.CV_32F)
    steps = np.array([cv2.phaseCorrelate(a, b, win)[0] for a, b in zip(g, g[1:])])
    assert (np.sign(steps[:, 0]) == np.sign(steps[0, 0])).all() and steps.std(0).max() < 0.3     # as shot: spread 2.1


@pytest.mark.parametrize("d", [2, 9, 40])          # px at 960: the largest is a whip, 160 px a frame at 4K
def test_a_step_is_found_however_fast_the_camera_moves(d):
    from gigsteady.prep import prep
    from gigsteady.track import step
    base = stage(6)
    a, b = (prep((f * 255).astype(np.uint8)) for f in (base, moved(base, d, -d / 2)))
    a0, b0 = a.copy(), b.copy()
    M, cc = step(a, b, np.ones(a.shape, np.uint8), 0.4)
    assert cc > 0.9 and np.abs(M[:, 2] - (d, -d / 2)).max() < 0.1
    assert (a == a0).all() and (b == b0).all()                 # the next step reuses them


@pytest.mark.parametrize("seen, level", [(1.0, 0.15), (0.5, 0.15), (0.35, 0.15), (0.35, 0.3)])
def test_lights_sweeping_over_a_still_set_are_not_a_camera_move(seen, level):
    """seen: the share of the frame, from the left, where the set isn't in the dark."""
    from gigsteady.prep import prep
    from gigsteady.track import step
    rng = np.random.default_rng(0)
    spots = [(int(rng.integers(-100, W + 100)), int(rng.integers(0, H)), int(rng.integers(6, 22))) for _ in range(70)]

    def lit(dx):
        f = np.zeros((H, W), np.float32)
        for x, y, r in spots:
            cv2.circle(f, (x + dx, y), r, 1.0, -1)
        dark = np.arange(W) < seen * W
        return stage(1) * level * dark + rng.normal(0, 1.5 / 255, (H, W)) + cv2.GaussianBlur(f, (0, 0), 1.2) * 0.6
    a, b = (prep(np.clip(f * 255, 0, 255).astype(np.uint8)) for f in (lit(0), lit(30)))
    M, _ = step(a, b, np.ones(a.shape, np.uint8), 0.4)
    assert M is None or np.abs(M[:, 2]).max() < 1


def fused(cls, frames, to=lambda f: f, back=lambda f: f, **kw) -> tuple[np.ndarray, dict]:
    f = cls(radius=2, **kw)
    for i, x in enumerate(frames):
        f.add(i, to(x))
    return back(f.output(2)), f.stats


def rgb16(f) -> np.ndarray:
    return np.repeat(np.clip(f * 65535, 0, 65535).astype(np.uint16)[..., None], 3, 2)


def performer(f, x: int) -> np.ndarray:
    """A brighter, soft-edged shape, as a person crossing the picture."""
    m = np.zeros((H, W), np.float32)
    m[300:420, x:x + 90] = 1
    m = cv2.GaussianBlur(m, (0, 0), 4)
    return f * (1 - m) + 0.7 * m


def deblur_case():
    frames = [performer(stage(3), 400 + 60 * i) for i in range(5)]
    frames[2] = smeared(frames[2], 5)
    return [rgb16(f) for f in frames]


def test_the_deblur_sharpens_the_set_and_leaves_movement_alone():
    frames = deblur_case()
    out, stats = fused(Fuser, frames)
    assert stats["fused"] == 1
    still, here = np.s_[80:220, 100:860, 1], np.s_[300:420, 520:610]
    assert edge(out[still]) > 1.5 * edge(frames[2][still])
    assert (out[here] == frames[2][here]).all()             # where the block is
    was, clean = np.s_[300:420, 400:490], rgb16(stage(3)).astype(np.float32)        # where it was: no trace of it
    assert np.abs(out[was] - clean[was]).mean() <= np.abs(frames[2][was] - clean[was]).mean()


def test_the_deblur_leaves_an_evenly_sharp_shot_untouched():
    frames = [rgb16(stage(4))] * 5
    out, stats = fused(Fuser, frames)
    assert (out == frames[2]).all() and stats["fused"] == 0


def test_the_gpu_and_cpu_deblur_agree():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("no GPU")
    from gigsteady import gpu as G
    frames = deblur_case()
    a, sa = fused(Fuser, frames)
    b, sb = fused(G.FuserGPU, frames, G.upload, G.download)
    assert sa == sb
    d = np.abs(a.astype(np.int32) - b)[20:-20, 20:-20] / 65535
    gain = np.abs(a.astype(np.int32) - frames[2])[20:-20, 20:-20] / 65535
    assert np.sqrt((d ** 2).mean()) < 0.1 * np.sqrt((gain ** 2).mean()), (d.max(), gain.max())


def test_progress_in_a_log_is_a_few_lines(capsys):
    from gigsteady.progress import Progress
    p = Progress("rendering", 1000)
    for i in range(1000):
        p.update(i + 1)
    p.done()
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 5 and lines[0] == "rendering: 1000 frames" and "50%" in lines[2] and "done" in lines[-1]
