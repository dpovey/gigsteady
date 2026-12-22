import pytest
import numpy as np

from gigsteady.gyro.fuse import calibrate, interval_angles


def test_calibration_recovers_offset_and_axes():
    rng = np.random.default_rng(0)
    t = np.arange(0, 12, 0.0005)                                       # 2 kHz
    g = np.column_stack([np.convolve(rng.normal(0, 30, len(t)), np.ones(200) / 200, "same") for _ in range(3)])
    frame_t = 1.0 + np.arange(250) / 25
    true_off = 0.024
    X = interval_angles(t, g, frame_t + true_off)
    M = np.array([[0.0, 40.0, 0.0], [-40.0, 0.0, 0.0], [0.0, 0.0, 0.0175], [0.1, -0.2, 0.0]])  # swapped axes, scale
    Y = np.column_stack([X, np.ones(len(X))]) @ M + rng.normal(0, 0.05, (len(X), 3))
    ok = np.ones(len(Y), bool)
    r2, off, Mf = calibrate(t, g, frame_t, None, Y, ok)
    assert abs(off - true_off) < 0.0021 and r2 > 0.95
    assert np.allclose(Mf[:3, :2], M[:3, :2], atol=1.0)


def _synthetic(seed=0, n=250, off=0.02):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 12, 0.0005)
    g = np.column_stack([np.convolve(rng.normal(0, 30, len(t)), np.ones(200) / 200, "same") for _ in range(3)])
    frame_t = 1.0 + np.arange(n) / 25
    return rng, t, g, frame_t, interval_angles(t, g, frame_t + off)


M_TRUE = np.array([[0.0, 40.0, 0.0], [-40.0, 0.0, 0.0], [0.0, 0.0, 0.0175]])


def test_pool_uses_only_well_tracked_shots_and_recovers_M():
    from gigsteady.gyro import calib
    fits = {}
    for i, follows_performer in enumerate([False, False, True]):
        rng, t, g, frame_t, X = _synthetic(i)
        Y = X @ M_TRUE + rng.normal(0, 0.05, (len(X), 3))
        if follows_performer:                           # a performer: picture steps unrelated to the gyro
            Y = rng.normal(0, 3, Y.shape)
        ok = np.ones(len(Y), bool)
        r2, off, _ = calibrate(t, g, frame_t, None, np.column_stack([Y]), ok)
        A = calib.design(t, g, frame_t, None, off)
        fits[f"s{i}"] = {"r2": r2, "offset": off, "steps": len(Y), "ibis": False, "A": (A - A.mean(0)).tolist(), "Y": (Y - Y.mean(0)).tolist()}
    cal = calib.pool(fits)
    assert cal["shots"] == ["s0", "s1"]
    assert np.allclose(np.array(cal["M"])[:, :2], M_TRUE[:, :2], atol=1.0)


def test_fixed_offset_finds_offset_and_bias():
    from gigsteady.gyro import calib
    rng, t, g, frame_t, X = _synthetic(3, off=0.03)
    Y = X @ M_TRUE + np.array([0.5, -0.3, 0.0]) + rng.normal(0, 0.05, (len(X), 3))
    off, G, r2 = calib.fixed_offset(t, g, frame_t, None, M_TRUE, Y, np.ones(len(Y), bool))
    assert abs(off - 0.03) < 0.0021 and r2 > 0.95 and np.abs(G - Y).mean() < 0.2


def _fuse_with(monkeypatch, Y_pic, cal, seed=4):
    from gigsteady.gyro import fuse
    rng, t, g, frame_t, X = _synthetic(seed)
    monkeypatch.setattr(fuse, "window", lambda *a: (t, g, None, frame_t))
    steps = np.vstack([[0, 0, 0, 1.0], np.column_stack([Y_pic, np.ones(len(Y_pic))])])
    f = fuse.gyro_fuser("x", 0, len(steps), 25, cal=cal)
    return f(steps, np.ones(len(steps))), X @ M_TRUE


def test_close_up_with_job_calibration_goes_gyro_only(monkeypatch):
    rng, *_, X = _synthetic(4)
    cam = X @ M_TRUE
    pic = cam + rng.normal(0, 8, cam.shape) * [1, 1, 0]   # a performer's own motion on top of the camera's
    from gigsteady.gyro.calib import Cal
    (out, rep), G = _fuse_with(monkeypatch, pic, Cal(M_TRUE, 0.02))
    assert rep["gyro"] == "gyro-only" and rep["gyro_cal"] == "job"
    # exactly the job calibration's gyro steps at the offset re-found from the picture: nothing of the picture
    from gigsteady.gyro import calib
    _, t, g, frame_t, _ = _synthetic(4)
    _, G_fit, _ = calib.fixed_offset(t, g, frame_t, None, M_TRUE, pic, np.ones(len(pic), bool), centre=0.02)
    assert np.allclose(out[1:, :3], G_fit) and np.all(out[1:, 3] == 1.0)
    assert abs(rep["offset_ms"] - 20) <= 6.01                # searched only around the job's offset


def test_poor_own_fit_without_job_calibration_is_rejected(monkeypatch):
    rng, *_, X = _synthetic(4)
    pic = X @ M_TRUE + rng.normal(0, 8, (len(X), 3)) * [1, 1, 0]
    (out, rep), _ = _fuse_with(monkeypatch, pic, None)
    assert rep["gyro"] == "rejected" and rep["r2"] < 0.8
    assert np.array_equal(out[1:, :2], pic[:, :2])


def test_good_own_fit_fuses(monkeypatch):
    rng, *_, X = _synthetic(4)
    pic = X @ M_TRUE + rng.normal(0, 0.05, (len(X), 3))
    (out, rep), _ = _fuse_with(monkeypatch, pic, None)
    assert rep["gyro"] == "used" and rep["gyro_cal"] == "shot" and rep["disagree_p95_4k"] < 20


def test_good_own_fit_fast_pan_is_not_gyro_only(monkeypatch):
    """A fast pan with a good own fit: a large absolute error that is small against the motion stays fused."""
    rng, *_, X = _synthetic(5)
    cam = X @ M_TRUE * 10                                    # fast: big steps
    from gigsteady.gyro import fuse
    _, t, g, frame_t, _ = _synthetic(5)
    monkeypatch.setattr(fuse, "window", lambda *a: (t, g, None, frame_t))
    pic = cam + rng.normal(0, 0.12, cam.shape) * np.abs(cam).mean(0) * [1, 1, 0]
    steps = np.vstack([[0, 0, 0, 1.0], np.column_stack([pic, np.ones(len(pic))])])
    out, rep = fuse.gyro_fuser("x", 0, len(steps), 25)(steps, np.ones(len(steps)))
    assert rep["gyro_cal"] == "shot" and rep["r2"] >= 0.8
    assert rep["disagree_p95_4k"] > fuse.DISAGREE_4K and rep["gyro"] == "used"


def test_job_calibration_with_small_disagreement_fuses(monkeypatch):
    from gigsteady.gyro.calib import Cal
    rng, *_, X = _synthetic(4)
    M_small = M_TRUE * 0.1                                     # a slow camera: small steps, so noise sinks the own fit
    pic = X @ M_small + rng.normal(0, 1.2, (len(X), 3)) * [1, 1, 0]
    (out, rep), _ = _fuse_with(monkeypatch, pic, Cal(M_small, 0.02))
    assert rep["r2"] < 0.8
    assert rep["gyro_cal"] == "job" and rep["disagree_p95_4k"] <= 20 and rep["gyro"] == "used"


def test_ibis_mismatch_is_reported(monkeypatch):
    from gigsteady.gyro.calib import Cal
    rng, *_, X = _synthetic(4)
    pic = X @ M_TRUE + rng.normal(0, 8, (len(X), 3)) * [1, 1, 0]
    (out, rep), _ = _fuse_with(monkeypatch, pic, Cal(np.vstack([M_TRUE, M_TRUE]), 0.02))   # a 6-row (IBIS) M
    assert rep["gyro"] == "rejected" and rep["gyro_cal"].startswith("mismatch")


def _fit(rng, ibis, steps):
    A = rng.normal(0, 1, (steps, 3))
    return {"r2": 0.9, "offset": 0.02, "steps": steps, "ibis": ibis, "A": A.tolist(), "Y": (A @ M_TRUE).tolist()}


def test_pool_takes_the_larger_ibis_group_and_needs_enough_steps():
    from gigsteady.gyro import calib
    rng = np.random.default_rng(1)
    cal = calib.pool({"a": _fit(rng, False, 60), "b": _fit(rng, False, 30), "c": _fit(rng, True, 25)})
    assert cal["shots"] == ["a", "b"] and not cal["ibis"] and cal["offset"] == 0.02
    assert calib.pool({"a": _fit(rng, False, 30)}) is None                   # under MIN_STEPS


def test_load_matches_resolved_paths_and_refuses_a_missing_file(tmp_path):
    import json
    from gigsteady.gyro import calib
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"")
    f = tmp_path / "cal.json"
    f.write_text(json.dumps({str(src): {"M": M_TRUE.tolist(), "offset": 0.02}}))
    cal = calib.load(f, str(tmp_path / "x" / ".." / "clip.mp4"))
    assert cal is not None and cal.offset == 0.02 and np.allclose(cal.M, M_TRUE)
    assert calib.load(f, str(tmp_path / "other.mp4")) is None
    with pytest.raises(FileNotFoundError):
        calib.load(tmp_path / "missing.json", str(src))


def test_held_blur_counts_smeared_frames_held_still(monkeypatch):
    from gigsteady import pipeline
    from gigsteady.gyro import cache
    n = 20
    monkeypatch.setattr(cache, "load", lambda *a: {"frames": np.array([[0.0, 20.0, 9.0, 0.0]])})  # 1/50 s at 25p
    sp = np.zeros((n, 4)); sp[:, 3] = 1.0
    sp[5:10, 0] = 10.0                               # 10 analysis px = 40 px at 4K a step: 20 px of blur
    p = np.zeros((n, 4)); p[:, 3] = 1.0
    p[:, 0] = -np.cumsum(sp[:, 0])                   # the output holds that content still
    r = pipeline.held_blur("x", 0, n, 25, {"picture": sp, "p": p}, 4.0)
    assert r["exposure_frac"] == 0.5 and sum(r["held_blur_steps"]) == 5


# the calibration at 50 mm; a corner-referenced roll (row 3) moves dx, dy by the same amount at any focal length
M_50 = np.array([[0.0, 40.0, 0.0], [-40.0, 0.0, 0.0], [4.0, -8.0, 0.0175]])


def _at(X, f):
    """Image steps of a camera with M_50, at focal length f (scalar or per step)."""
    s = (np.ones(len(X)) * f / 50.0)[:, None]
    return np.column_stack([(X[:, :2] @ M_50[:2, :2]) * s, np.zeros(len(X))]) + X[:, [2]] * M_50[2]


def _shot(seed, f, focal=True, noise=0.02):
    rng, t, g, frame_t, X = _synthetic(seed)
    Y = _at(X, f) + rng.normal(0, noise, (len(X), 3)) * [1, 1, 0.01] + [0.4, -0.2, 0.0]
    fit = {"r2": 0.95, "offset": 0.02, "steps": len(X), "ibis": False, "A": X.tolist(), "Y": Y.tolist(),
           "focal": (np.ones(len(X)) * f).tolist() if focal else None}
    return fit, (t, g, frame_t, X, Y)


def test_pool_brings_shots_of_different_focal_lengths_together():
    from gigsteady.gyro import calib
    cal = calib.pool({"wide": _shot(0, 25.0)[0], "mid": _shot(1, 50.0)[0], "long": _shot(2, 70.0)[0]})
    assert cal["f_ref"] == 50.0 and cal["focal_range"] == [25.0, 70.0]
    assert np.allclose(np.array(cal["M"])[:, :2], M_50[:, :2], atol=0.2) and min(cal["r2"]) > 0.99


def test_pool_at_one_focal_length_is_unchanged_by_it():
    from gigsteady.gyro import calib
    a = calib.pool({"a": _shot(0, 68.0)[0], "b": _shot(1, 68.0)[0]})
    b = calib.pool({"a": _shot(0, 68.0, focal=False)[0], "b": _shot(1, 68.0, focal=False)[0]})
    assert np.allclose(a["M"], b["M"], rtol=1e-12, atol=1e-12) and a["f_ref"] == 68.0 and b["f_ref"] is None


def test_pool_without_every_focal_length_does_not_scale():
    from gigsteady.gyro import calib
    cal = calib.pool({"a": _shot(0, 50.0)[0], "b": _shot(1, 50.0, focal=False)[0]})
    assert cal["f_ref"] is None and cal["focal_range"] is None


@pytest.mark.parametrize("f", [25.0, np.linspace(30.0, 70.0, 249)])    # another focal length; a zoom during the shot
def test_job_calibration_is_scaled_to_the_shots_focal_length(f):
    from gigsteady.gyro import calib
    _, (t, g, frame_t, X, Y) = _shot(3, f)
    ok = np.ones(len(Y), bool)
    _, _, r2_plain = calib.fixed_offset(t, g, frame_t, None, M_50, Y, ok, centre=0.02)
    _, G, r2 = calib.fixed_offset(t, g, frame_t, None, M_50, Y, ok, centre=0.02, s=np.ones(len(Y)) * f / 50.0)
    assert r2 > 0.99 and r2 > r2_plain + 0.01 and np.abs(G - Y)[:, :2].max() < 0.2


def test_fuser_scales_the_job_calibration_and_reports_it(monkeypatch):
    from gigsteady.gyro import calib, fuse
    _, (t, g, frame_t, X, Y) = _shot(3, 25.0)
    pic = Y + np.random.default_rng(9).normal(0, 5, Y.shape) * [1, 1, 0]        # a performer: the own fit is poor
    steps = np.vstack([[0, 0, 0, 1.0], np.column_stack([pic, np.ones(len(pic))])])
    monkeypatch.setattr(fuse, "window", lambda *a: (t, g, None, frame_t))
    monkeypatch.setattr(calib, "focal_mm", lambda src, start, n, fps: np.full(n, 25.0))
    move = lambda out: np.std(out[1:, :2] - Y[:, :2])                            # noqa: E731 (left after the true motion)
    out, rep = fuse.gyro_fuser("x", 0, len(steps), 25, cal=calib.Cal(M_50, 0.02, 50.0))(steps, np.ones(len(steps)))
    old, rep_old = fuse.gyro_fuser("x", 0, len(steps), 25, cal=calib.Cal(M_50, 0.02))(steps, np.ones(len(steps)))
    assert rep["gyro"] == "gyro-only" and rep["focal_ratio"] == [0.5, 0.5] and "focal_ratio" not in rep_old
    monkeypatch.setattr(calib, "focal_mm", lambda *a: None)
    _, rep_unknown = fuse.gyro_fuser("x", 0, len(steps), 25, cal=calib.Cal(M_50, 0.02, 50.0))(steps, np.ones(len(steps)))
    assert rep_unknown["focal_ratio"] == "unknown"
    _, G, _ = calib.fixed_offset(t, g, frame_t, None, M_50, pic, np.ones(len(pic), bool), centre=0.02, s=np.full(len(pic), 0.5))
    assert np.allclose(out[1:, :3], G) and move(out) < 0.5 * move(old)


def test_load_reads_f_ref_and_accepts_files_without_it(tmp_path):
    import json
    from gigsteady.gyro import calib
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"")
    f = tmp_path / "cal.json"
    for extra, want in (({"f_ref": 68.0}, 68.0), ({}, None), ({"f_ref": None}, None)):
        f.write_text(json.dumps({str(src): {"M": M_TRUE.tolist(), "offset": 0.02, **extra}}))
        assert calib.load(f, str(src)).f_ref == want


def test_check_gyro_passes_a_steadied_background_and_fails_a_shaken_one(monkeypatch):
    from gigsteady.eval import gyro_cross as X
    from gigsteady.gyro import calib
    rng, t, g, frame_t, steps = _synthetic(5)
    Y = steps @ M_TRUE
    monkeypatch.setattr(X, "window", lambda *a: (t, g, None, frame_t))
    monkeypatch.setattr(calib, "focal_ratio", lambda *a: None)
    path = np.vstack([[0, 0], np.cumsum(Y[:, :2], 0)]) * 4
    smooth = np.column_stack([np.convolve(np.pad(path[:, k], 20, mode="edge"), np.ones(41) / 41, "valid") for k in (0, 1)])
    n = len(path)
    d = {"name": "s", "fps": 25, "sp": np.vstack([[0, 0, 0, 1], np.column_stack([Y, np.ones(len(Y))])]), "px": 4,
         "good": np.ones(n, bool), "corr": np.ones(n), "exp": float("nan"), "fit": {"r2": 0.9},
         "rep": {"src": "x", "start": 0, "frames": n, "handle_in": 0, "in": 0, "out": n, "gyro": "used"}}
    cal = calib.Cal(M_TRUE, 0.02, None)
    good, bad = X.check({**d, "p": smooth - path}, cal), X.check({**d, "p": path - smooth}, cal)
    assert good["bg_shake_source"] > 3 and good["verdict"] == "pass" and good["bg_shake_output"] < 0.3 * good["bg_shake_source"]
    assert bad["verdict"].startswith("FAIL: background")


FAKE_GS_GYRO = """#!/bin/sh
for e in imu:7 ibis:6 frames:4 focal:2; do
  python3 -c "import struct,sys;sys.stdout.buffer.write(struct.pack('<d',40.0)+struct.pack('<d',35.0)*(${{e#*:}}-1))" > "$2.${{e%:*}}"
done
echo x >> {log}
"""


def test_the_reader_runs_once_per_chunk_and_what_it_wrote_is_kept(tmp_path, monkeypatch):
    from gigsteady.gyro import cache, fuse
    src, exe, log = tmp_path / "clip.mp4", tmp_path / "gs", tmp_path / "log"
    src.write_bytes(b"")
    exe.write_text(FAKE_GS_GYRO.format(log=log))
    exe.chmod(0o755)
    monkeypatch.setenv("GIGSTEADY_GS_GYRO", str(exe))
    monkeypatch.setenv("GIGSTEADY_CACHE", str(tmp_path / "cache"))
    assert np.allclose(fuse.focal_mm(str(src), 0, 5, 25), 35.0)
    assert len(cache.load(str(src), 0, 1000)["imu"]) == 1
    monkeypatch.setenv("GIGSTEADY_GS_GYRO", str(tmp_path / "missing"))           # not needed for what is cached
    assert len(cache.load(str(src), 0, 1000)["imu"]) == 1 and log.read_text() == "x\n"
    assert not [f for f in (tmp_path / "cache").rglob("*") if ".tmp" in f.name]
