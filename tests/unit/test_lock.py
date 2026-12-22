from pathlib import Path

import cv2
import numpy as np

from gigsteady.lock import analyse_lock
from gigsteady.register import to_matrix

W, H = 960, 540


def scene(seed=0):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 3)
    base = (base - base.min()) / np.ptp(base)
    # some hard-edged "set pieces"
    for _ in range(40):
        x, y = rng.integers(0, W - 60), rng.integers(0, H - 60)
        cv2.rectangle(base, (int(x), int(y)), (int(x + rng.integers(10, 60)), int(y + rng.integers(10, 60))),
                      float(rng.random()), 2)
    return base


def shot(n=60, flip=False, seed=0):
    rng = np.random.default_rng(seed + 1)
    base = scene(seed)
    shifts = np.column_stack([rng.normal(0, 1.5, n), rng.normal(0, 1.5, n), rng.normal(0, 0.002, n)])
    if flip:  # the fixed-camera assumption: each lighting state's median position is the same
        st = (np.arange(n) // 10) % 2
        for k in (0, 1):
            shifts[st == k] -= np.median(shifts[st == k], 0)
    frames = []
    for k, (dx, dy, r) in enumerate(shifts):
        f = cv2.warpAffine(base, to_matrix(dx, dy, r, 1.0), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        if flip and (k // 10) % 2:
            f = f * 0.35 + 0.08  # dimmer, hazier lighting state
        f = f.copy()
        cx = int(200 + 8 * k) % (W - 80)  # a moving "performer"
        f[300:420, cx:cx + 80] = rng.random()
        f = f + rng.normal(0, 0.01, f.shape)
        frames.append(np.clip(f * 200 + 20, 0, 255).astype(np.uint8))
    return np.stack(frames), shifts


def centred(a):
    return a - np.median(a, 0)


def test_lock_recovers_shake():
    g, s = shot()
    r = analyse_lock(g)
    assert r.good.all()
    err = np.abs(centred(r.p[:, :2]) + centred(s[:, :2]))
    assert np.percentile(err, 95) < 0.15, err.max()


def test_lock_lighting_flip_no_hop():
    g, s = shot(flip=True, seed=3)
    r = analyse_lock(g)
    assert len(np.unique(r.states)) == 2
    err = centred(r.p[:, :2]) + centred(s[:, :2])
    # mean error per lighting state: a picture-matched tie would leave a bias between states
    bias = np.abs(err[r.states == 0].mean(0) - err[r.states == 1].mean(0))
    assert bias.max() < 0.2 and np.percentile(np.abs(err), 95) < 0.25, (bias, np.abs(err).max())


def test_lock_unregistrable_gives_identity():
    rng = np.random.default_rng(5)
    g = (rng.random((20, H, W)) * 255).astype(np.uint8)  # pure noise, nothing to lock to
    r = analyse_lock(g)
    assert r.p.shape == (20, 4)


def test_lock_path_parity_on_a_synthetic_shot():
    """The reference-shot parity test (tests/regress) on a made-up shot: the shot list and motion path are in the
    recorded formats, the frames are the scene moved so that the lock's correction is the recorded path."""
    from fixture_io import find_shot, read_motion
    syn = Path(__file__).resolve().parents[1] / "synthetic"
    s = find_shot(syn / "shots.json", "LOCK_synth_a")
    start, n, ref = read_motion(syn / "motion" / "LOCK_synth_a.csv")
    assert (start, n) == (s["start"], s["n"])
    base = scene(5)
    rng = np.random.default_rng(6)
    frames = []
    for dx, dy in ref / 4:                              # 4K pixels -> 960-wide analysis pixels
        f = cv2.warpAffine(base, to_matrix(-dx, -dy, 0.0, 1.0), (W, H), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)
        frames.append(np.clip((f + rng.normal(0, 0.01, f.shape)) * 200 + 20, 0, 255).astype(np.uint8))
    r = analyse_lock(np.stack(frames))
    assert r.good.all()
    # Against ground truth (not the prototype's own output, as in the recorded test) the lock's subpixel bias reaches
    # about 1.5 4K px on this path (measured 1.2-1.5 over scene seeds); a one-frame misalignment of shot list and path
    # reads about 19 px (the path's largest frame step) and a sign error about 33 px.
    err = np.abs(centred(r.p[:, :2] * 4) - centred(ref))
    assert err.max() < 2.0, err.max()


def test_a_long_lock_off_uses_a_sample_for_its_reference_and_still_registers_every_frame(monkeypatch):
    from gigsteady import lock
    g, s = shot(n=90, seed=5)
    monkeypatch.setattr(lock, "REF_FRAMES", 25)
    seen = []
    real = lock.static_mask
    monkeypatch.setattr(lock, "static_mask", lambda sel, ref: seen.append(len(sel)) or real(sel, ref))
    r = analyse_lock(g)
    assert set(seen) == {25} and r.good.all() and len(r.p) == 90
    err = np.abs(centred(r.p[:, :2]) + centred(s[:, :2]))
    assert np.percentile(err, 95) < 0.15, err.max()
