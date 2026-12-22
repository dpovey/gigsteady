"""gigsteady resolve overlays: proved on known-bad input (a one-sided black edge fails, a full picture passes, a dark
grainy border passes) before it is run on real overlays."""
import json
import subprocess

import numpy as np
import pytest

from gigsteady.edits import cover_zoom
from gigsteady.eval import overlays as ov

H, W = 360, 640
rng = np.random.default_rng(7)


def picture(n=3, dark_left=0):
    """n frames of picture with fresh grain each frame; optionally a dark, grainy (crushed) silhouette at the left."""
    out = []
    for _ in range(n):
        f = rng.uniform(0.15, 0.8, (H, W)).astype(np.float32)
        if dark_left:
            f[:, :dark_left] = rng.integers(0, 7, (H, dark_left)) / 1023
        out.append(f)
    return out


def test_one_sided_black_edge_fails_on_that_side_only():
    fr = picture()
    for f in fr:
        f[:, -8:] = 0.0                       # a static black bar on the right, 8 of 640 columns
    r = ov.measure(fr)
    assert r["fail"] and r["worst"] == "right" and r["borders"]["right"]["share"] == 1.0
    assert not any(r["borders"][k]["fail"] for k in ("top", "bottom", "left"))
    # the old check took the brightest border's mean, which this frame passes easily
    e = fr[0]
    assert max(e[:3].mean(), e[-3:].mean(), e[:, :3].mean(), e[:, -3:].mean()) > 0.4


def test_full_picture_passes():
    r = ov.measure(picture())
    assert not r["fail"] and all(r["borders"][k]["share"] == 0 for k in ov.BORDERS)


def test_dark_grainy_border_passes_but_the_same_border_frozen_fails():
    fr = picture(dark_left=60)
    assert not ov.measure(fr)["fail"]
    frozen = [f.copy() for f in fr]
    for f in frozen:
        f[:, :60] = fr[0][:, :60]             # the same dark pixels in every frame: indistinguishable from fill
    assert ov.measure(frozen)["borders"]["left"]["fail"]


def test_partial_edge_and_thin_edge():
    fr = picture()
    for f in fr:
        f[:2, :] = 0.0                         # 2 of 4 outer lines at this height: share 0.5
    assert ov.measure(fr)["borders"]["top"]["share"] == 0.5
    fr = picture()
    for f in fr:
        f[:, -8:][: H // 20] = 0.0             # a bar along 5% of the side only: under RUN_MIN
    assert not ov.measure(fr)["fail"]


@pytest.mark.parametrize("tr, side", [({"ZoomX": 1.0, "Pan": 200.0}, "left"), ({"ZoomX": 1.0, "Pan": -200.0}, "right"),
                                      ({"ZoomX": 1.0, "Tilt": 150.0}, "bottom"), ({"ZoomX": 1.0, "RotationAngle": 3.0}, None)])
def test_placement_that_does_not_cover_fails_and_cover_zoom_passes(tr, side):
    fr = picture()
    r = ov.measure([ov.placed(f, tr) for f in fr])
    assert r["fail"]
    if side:
        assert r["worst"] == side and r["borders"][side]["share"] == 1.0
    z = cover_zoom(tr.get("Pan", 0.0), tr.get("Tilt", 0.0), rotation=tr.get("RotationAngle", 0.0))
    ok = dict(tr, ZoomX=z, ZoomY=z)
    assert not ov.measure([ov.placed(f, ok) for f in fr])["fail"]


def _prores(path, frames):
    raw = b"".join((np.dstack([f] * 3) * 255).astype(np.uint8).tobytes() for f in frames)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25",
                    "-i", "-", "-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", str(path)],
                   input=raw, check=True)


def test_end_to_end_through_prores(tmp_path):
    job = tmp_path / "job"
    (job / "outputs").mkdir(parents=True)
    clean = picture(8)
    bad = picture(8)
    for f in bad:
        f[:16] = 0.0                            # a black band on top, through the codec
    _prores(job / "outputs/clean.mov", clean)
    _prores(job / "outputs/bad.mov", bad)
    rows = [{"name": n, "status": "ok", "output": str(job / f"outputs/{n}.mov"), "place_start": 2, "place_end": 7,
             "record_start": 100 * i, "record_end": 100 * i + 5} for i, n in enumerate(("clean", "bad"))]
    (job / "manifest.json").write_text(json.dumps(rows))
    assert ov.main([str(job), "--frames", "3", "--out", str(tmp_path / "r")]) == 1
    rep = {r["name"]: r for r in json.loads((tmp_path / "r/overlays.json").read_text())["overlays"]}
    assert not rep["clean"]["fail"] and rep["bad"]["fail"] and rep["bad"]["worst"] == "top"
    assert rep["bad"]["frames"] == [2, 4, 6]
    assert (tmp_path / "r/overlays_sheet.jpg").stat().st_size > 10_000
    # as placed: a pan the zoom doesn't cover fails the clean file on that side; only placed overlays are checked
    (job / "place_state.json").write_text(json.dumps({"placed": [
        {"name": "clean", "transform": {"ZoomX": 1.0, "ZoomY": 1.0, "Pan": 300.0, "Tilt": 0.0, "RotationAngle": 0.0}}]}))
    assert ov.main([str(job), "--state", str(job / "place_state.json"), "--frames", "3", "--out", str(tmp_path / "p")]) == 1
    rep = json.loads((tmp_path / "p/overlays.json").read_text())
    assert [r["name"] for r in rep["overlays"]] == ["clean"] and rep["not_checked"] == ["bad: not placed"]
    o = rep["overlays"][0]
    assert not o["raw"]["fail"] and o["placed"]["fail"] and o["worst"] == "left"


def test_sheet_paints_edge_fill_not_scattered_dark_pixels():
    sb = np.zeros((H, W), bool)
    sb[:, -8:] = True                           # a bar down the right side
    sb[100:103, 0:2] = True                     # a few static dark pixels at the left edge (a crushed silhouette)
    sb[200, 300] = True
    m = ov.edge_fill(sb)
    assert m[:, -8:].all() and not m[:, :-8].any()
