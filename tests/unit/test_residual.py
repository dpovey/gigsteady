"""gigsteady eval shake --job (residual shake), the curvature-free jitter, and track mode on the frame edges."""
import json

import cv2
import numpy as np
import pytest

from gigsteady.eval import residual as R
from gigsteady.eval import shake as S
from gigsteady.track import analyse_track, camera_path, edge_ring, picture_steps

H, W = 270, 480            # analysis-size frames: k = 3840 / 480 = 8 4K px per px


def _texture(h, w, seed):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 6.0)
    return cv2.normalize(t, None, 20, 235, cv2.NORM_MINMAX).astype(np.uint8)


def scene(n=60, cam_px=2, subject_px=0, seed=0):
    """Frames of a textured background shaken by the camera (alternating +-cam_px in x, analysis px) with a textured
    subject filling the centre that moves on its own (+-subject_px in y, out of step) on top of the camera's shake."""
    bg = _texture(H + 40, W + 40, seed)
    subj = _texture(H // 2, W // 2, seed + 1)
    frames = []
    for t in range(n):
        cx = cam_px * (1 if t % 2 else -1)
        f = bg[20:20 + H, 20 + cx:20 + cx + W].copy()
        sy = subject_px * (1 if (t // 2) % 2 else -1)
        y0, x0 = H // 4 + sy, W // 4 - cx
        f[y0:y0 + H // 2, x0:x0 + W // 2] = subj
        frames.append(f)
    return np.stack(frames)


def test_jitter_hf_ignores_a_steady_acceleration_and_keeps_buzz():
    n, k = 200, 4.0
    t = np.arange(n, dtype=float)
    ease = np.column_stack([0.5 * t ** 2 / k, np.zeros(n), np.zeros(n), np.ones(n)])   # 1 px/frame^2 at 4K
    m = S.metrics(ease, np.zeros((n, 4)), np.ones(n, bool), k, 25.0, 25, 175, 1.0)
    assert m["jitter_rms"] == pytest.approx(2.0, rel=0.05) and m["jitter_hf"] < 0.01   # the Gaussian reads an ease
    buzz = np.column_stack([(5.0 / k) * np.where(t % 2, 1, -1), np.zeros(n), np.zeros(n), np.ones(n)])
    b = S.metrics(buzz, np.zeros((n, 4)), np.ones(n, bool), k, 25.0, 25, 175, 1.0)
    assert b["jitter_hf"] == pytest.approx(5.0, rel=0.05) and b["jitter_rms"] == pytest.approx(5.0, rel=0.05)
    assert "jitter_hf" in S.COLUMNS


def test_edge_ring():
    m = edge_ring(100, 200, 0.2)
    assert m[0, 0] and m[99, 199] and m[50, 10] and not m[50, 100]
    assert m.sum() == 100 * 200 - 60 * 120


def test_edge_ring_inset():
    m = edge_ring(100, 200, 0.2, inset=0.05)
    assert not m[0, 0] and not m[2, 100] and m[5, 100] and m[50, 15] and not m[50, 100]


def test_analyse_track_refuses_region_with_given_steps():
    g = scene(n=10)
    with pytest.raises(ValueError):
        analyse_track(g, 8.0, 3840, 2160, steps=picture_steps(g), region="edges")


def test_edges_follow_the_camera_when_a_subject_moves_on_its_own():
    g = scene(cam_px=2, subject_px=4)
    whole = camera_path(picture_steps(g)[0])
    sp, good, _ = picture_steps(g, region=edge_ring(H, W))
    edges = camera_path(sp)
    assert good.mean() > 0.95
    # the edges see the camera: x alternates by 4 px a step, y is still
    assert np.abs(np.diff(edges[:, 0])).mean() == pytest.approx(4.0, abs=0.5)
    assert np.abs(edges[:, 1] - edges[0, 1]).max() < 0.5
    # the whole frame is pulled by the subject, so the two disagree
    assert R.follow(whole, edges, 3840 / W, 5, 55, 1.0) > R.FOLLOW_MIN


def test_side_reports_follow_only_when_the_subject_moves():
    still = R.side(scene(cam_px=2, subject_px=0), 5, 55, 1.0, 25.0)
    assert still["follow_hf"] < 1.0 and still["ring_matched"] > 0.95
    assert still["jitter_hf"] == pytest.approx(still["ring_jitter_hf"], rel=0.15) and still["jitter_hf"] > 10
    moving = R.side(scene(cam_px=2, subject_px=4), 5, 55, 1.0, 25.0)
    assert moving["follow_hf"] >= R.FOLLOW_MIN


def test_track_on_the_edges_holds_the_background():
    g = scene(cam_px=2, subject_px=4)
    k = 3840 / W
    t = analyse_track(g, k, 3840, 2160, region="edges")
    edges = camera_path(picture_steps(g, region=edge_ring(H, W))[0])
    held = np.column_stack([edges[:, :3] + t.p[:, :3], edges[:, 3]])
    z = np.zeros_like(held)
    before = S.metrics(edges, z, np.ones(len(g), bool), k, 25.0, 5, 55, 1.0)["jitter_hf"]
    after = S.metrics(held, z, np.ones(len(g), bool), k, 25.0, 5, 55, 1.0)["jitter_hf"]
    assert before > 10 and after < 0.1 * before


def _m(jit, ring_jit=None, follow=0.0, ring_matched=1.0):
    return {"jitter_hf": jit, "ring_jitter_hf": jit if ring_jit is None else ring_jit, "follow_hf": follow,
            "ring_matched": ring_matched, "matched": 1.0}


def test_verdicts():
    assert R.verdict(_m(10), _m(2))[:2] == ("whole", "improved")
    assert R.verdict(_m(10), _m(8))[1] == "no gain"
    assert R.verdict(_m(2), _m(3))[1] == "worse"
    # a held performer: the whole frame reads improved, the edges didn't move
    basis, call, why = R.verdict(_m(10, 10, follow=1.0), _m(1, 9.5, follow=8.0))
    assert (basis, call) == ("edges", "no gain") and "disagree by 8.0" in why
    assert R.verdict(_m(10, 10, follow=3.0), _m(1, 2, follow=3.0))[:2] == ("edges", "improved")
    assert R.verdict(_m(10, follow=3.0, ring_matched=0.5), _m(1, follow=3.0))[1] == "unsure"


def test_job_shots_reads_finished_outputs(tmp_path):
    (tmp_path / "outputs").mkdir()
    mov = tmp_path / "outputs" / "a.mov"
    mov.write_bytes(b"")
    (tmp_path / "outputs" / "a.json").write_text(json.dumps({"output": str(mov), "src": "x"}))
    (tmp_path / "outputs" / "b.json").write_text(json.dumps({"output": str(tmp_path / "outputs" / "b.mov")}))
    (tmp_path / "shots.json").write_text(json.dumps([{"name": "a", "zoom": 1.5}]))
    got = R.job_shots(tmp_path)
    assert [(r["src"], s["zoom"]) for r, s in got] == [("x", 1.5)]
    assert R.job_shots(tmp_path, only=["b"]) == []
    moved = tmp_path.parent / "moved"                             # a moved job: the .mov beside the report is used
    tmp_path.rename(moved)
    assert [r["output"] for r, _ in R.job_shots(moved)] == [str(moved / "outputs" / "a.mov")]


def test_a_picture_that_barely_registers_is_unsure_not_improved():
    assert R.verdict(_m(5), dict(_m(0.1), matched=0.1))[:2] == ("whole", "unsure")
    assert R.verdict(_m(1), dict(_m(6), matched=0.75))[1] == "worse"


@pytest.mark.parametrize("stab", [1.0, 1.1, 1.3, 1.7, 2.5])
def test_rings_stay_valid_at_any_stabiliser_zoom(stab):
    (se, si), (oe, oi) = R.rings(stab)
    assert 0 <= si < se <= 0.5 and 0 < oe <= 0.5 and oi == 0
    assert edge_ring(H, W, se, si).any() and edge_ring(H, W, oe, oi).any()
    if stab <= 1.3:                     # the output ring's inner edge is where the source ring's falls
        assert 0.5 - oe == pytest.approx(stab * (0.5 - se))


def test_empty_region_is_refused():
    with pytest.raises(ValueError, match="empty region"):
        picture_steps(scene(n=3), region=np.zeros((H, W), np.uint8))
