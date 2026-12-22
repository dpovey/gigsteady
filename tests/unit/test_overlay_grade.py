"""eval overlays --grade-render (eval/overlay_grade.py) against fixture files: a lossless stabilised output and timeline
renders made from it under a known CDL and placed transform. Nothing renders from Resolve."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from gigsteady.eval import overlay_grade as OG
from gigsteady.eval.overlays import placed

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

OW, OH = 384, 216                  # the stabilised output, and the timeline the transforms are in
RW, RH = 192, 108                  # the timeline render
N_OUT = 60
PLACE_START = 5
REC_IN, REC_START, REC_END = 1000, 1010, 1040
TR = {"ZoomX": 1.2, "ZoomY": 1.2, "RotationAngle": 0.0, "Pan": 12.0, "Tilt": -6.0}
GRADE = {"NodeIndex": "1", "Slope": "1.0709 1.0000 1.4108", "Offset": "-0.0709 0.0000 -0.4108",
         "Power": "0.9380 0.9380 0.9380", "Saturation": "1.0000"}


def _out_frame(k):
    yy, xx = np.mgrid[0:OH, 0:OW]
    f = np.stack([(xx * 0.6 + 7 * k) % 256, (yy * 1.1 + 3 * k) % 256, 128 + 100 * np.sin((xx + yy + 5 * k) / 23)], -1)
    return (f / 255).astype(np.float32)


def _write(path, frames, w, h, pix):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", "25",
                          "-i", "-", "-c:v", "ffv1", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def _render(path, cdl, tr):
    """The timeline from REC_IN: plain grey outside the overlay, the placed (and graded) overlay inside it."""
    import cv2
    frames = []
    for r in range(REC_IN, REC_END + 5):
        if REC_START <= r < REC_END:
            src = _out_frame(PLACE_START + r - REC_START)
            img = placed(OG.cdl_apply(src, cdl) if cdl else src, tr, (OW, OH))
            img = cv2.resize(img, (RW, RH), interpolation=cv2.INTER_AREA)
        else:
            img = np.full((RH, RW, 3), 0.5, np.float32)
        frames.append((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))      # an 8-bit render
    _write(path, frames, RW, RH, "rgb24")


@pytest.fixture
def job(tmp_path):
    j = tmp_path / "job"
    j.mkdir()
    _write(j / "A_rec1010.mkv", [(_out_frame(k) * 65535 + 0.5).astype("<u2") for k in range(N_OUT)], OW, OH, "rgb48le")
    (j / "manifest.json").write_text(json.dumps([
        {"name": "A_rec1010", "status": "ok", "output": str(j / "A_rec1010.mkv"), "record_start": REC_START,
         "record_end": REC_END, "place_start": PLACE_START, "place_end": PLACE_START + REC_END - REC_START},
        {"name": "A_rec2000", "status": "ok", "output": str(j / "missing.mkv"), "record_start": 2000,
         "record_end": 2050, "place_start": 25, "place_end": 75}]))
    (j / "state.json").write_text(json.dumps({"placed": [
        {"name": "A_rec1010", "record_start": REC_START, "record_end": REC_END, "transform": TR, "cdl": GRADE}]}))
    return j


def _run(job, render, *extra):
    return OG.main([str(job), "--grade-render", str(render), "--record-in", str(REC_IN), "--state",
                    str(job / "state.json"), "--timeline", f"{OW}x{OH}", *extra])


def _result(job):
    return json.loads((job / "report" / "overlay_grade.json").read_text())


def test_graded_overlay_matches_its_prediction(job):
    _render(job / "r.mkv", GRADE, TR)
    assert _run(job, job / "r.mkv") == 0
    d = _result(job)
    r = d["overlays"][0]
    assert r["verdict"] == "ok" and r["vs_prediction"] < 0.005 and r["cdl_effect"] > 0.02
    assert r["cdl_from"] == "place state read-back" and d["not_checked"] == ["A_rec2000: not placed"]


def test_dropped_cdl_fails_as_not_landed(job):
    """What CopyGrades does: the overlay renders ungraded. Its frames match the control, not the prediction."""
    _render(job / "r.mkv", None, TR)
    assert _run(job, job / "r.mkv") == 1
    r = _result(job)["overlays"][0]
    assert r["fail"] and r["verdict"].startswith("FAIL") and r["vs_ungraded"] < r["vs_prediction"]


def test_wrong_zoom_misses_the_prediction(job):
    _render(job / "r.mkv", GRADE, dict(TR, ZoomX=1.0, ZoomY=1.0))
    assert _run(job, job / "r.mkv") == 1
    assert _result(job)["overlays"][0]["verdict"] == "FAIL: misses its prediction"


def test_apply_list_is_the_cdl_source_when_given(job, tmp_path):
    _render(job / "r.mkv", GRADE, TR)
    al = tmp_path / "apply_list_for_video.json"
    al.write_text(json.dumps({"apply": [{"cut": 7, "item_start": 1005, "item_end": 1040, "set_cdl": GRADE}]}))
    assert _run(job, job / "r.mkv", "--apply-list", str(al)) == 0
    assert _result(job)["overlays"][0]["cdl_from"] == "apply list (cut 7)"
    # an apply list with no row for the overlay means no CDL: the graded render then differs from the ungraded one
    al.write_text(json.dumps({"apply": []}))
    assert _run(job, job / "r.mkv", "--apply-list", str(al)) == 1
    assert _result(job)["overlays"][0]["verdict"] == "FAIL: differs from the ungraded overlay"


def test_only_checks_the_named_overlays_in_order(job):
    _render(job / "r.mkv", GRADE, TR)
    assert _run(job, job / "r.mkv", "--only", "A_rec1010") == 0
    with pytest.raises(SystemExit, match="not placed"):
        _run(job, job / "r.mkv", "--only", "A_rec9999")


def test_through_the_cli(job):
    from gigsteady.cli import main
    _render(job / "r.mkv", GRADE, TR)
    assert main(["resolve", "overlays", str(job), "--grade-render", str(job / "r.mkv"), "--record-in", str(REC_IN),
                 "--state", str(job / "state.json"), "--timeline", f"{OW}x{OH}"]) == 0


def test_cdl_arithmetic_and_verdicts():
    x = np.array([[[0.5, 0.25, 0.9]]], np.float32)
    c = {"Slope": "2 1 1", "Offset": "0 0 -0.1", "Power": "1 2 1", "Saturation": "1"}
    assert OG.cdl_apply(x, c)[0, 0] == pytest.approx([1.0, 0.0625, 0.8], abs=1e-6)
    grey = OG.cdl_apply(x, dict(c, Slope="1 1 1", Offset="0 0 0", Power="1 1 1", Saturation="0"))[0, 0]
    assert grey[0] == pytest.approx(grey[1]) == pytest.approx(grey[2])
    assert OG.is_identity(None) and OG.is_identity({"Slope": "1 1 1", "Offset": "0 0 0", "Power": "1 1 1",
                                                    "Saturation": 1.0})
    row = lambda p, u, e: [{"vs_prediction": p, "vs_ungraded": u, "cdl_effect": e}]
    assert OG.verdict(row(0.003, 0.003, 0.001), True) == ("at noise (matches, but the CDL can't be told from none)", False)
    assert OG.verdict(row(0.006, 0.002, 0.006), True)[1]                  # closer to ungraded: did not land
    assert OG.verdict(row(0.004, 0.03, 0.03), True) == ("ok", False)


def test_a_grade_with_a_lut_is_not_checked(job):
    st = json.loads((job / "state.json").read_text())
    st["placed"][0].update(nodes=1, lut="Show/cam.cube")
    (job / "state.json").write_text(json.dumps(st))
    _render(job / "r.mkv", GRADE, TR)
    assert _run(job, job / "r.mkv") == 2                                  # nothing was checked
    assert _result(job)["overlays"][0]["verdict"].startswith("not checked")


def _clip_job(job, rows):
    """The output's top `rows` lines clipped at 1.0, and the render Resolve makes from the real values (1.3) there under a
    CDL that halves the picture: brighter than a prediction that starts at 1.0."""
    import cv2
    half = dict(GRADE, Slope="0.5 0.5 0.5", Offset="0 0 0", Power="1 1 1")
    file, frames = [], []
    for k in range(N_OUT):
        f = _out_frame(k) * 0.9
        f[:rows] = 1.0
        file.append((f * 65535 + 0.5).astype("<u2"))
    _write(job / "A_rec1010.mkv", file, OW, OH, "rgb48le")
    for r in range(REC_IN, REC_END + 5):
        f = _out_frame(max(PLACE_START + r - REC_START, 0)) * 0.9
        f[:rows] = 1.3
        img = cv2.resize(placed(f * 0.5, TR, (OW, OH)), (RW, RH), interpolation=cv2.INTER_AREA)
        frames.append((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    _write(job / "r.mkv", frames, RW, RH, "rgb24")
    st = json.loads((job / "state.json").read_text())
    st["placed"][0]["cdl"] = half
    (job / "state.json").write_text(json.dumps(st))


def test_clipped_highlights_are_left_out(job, monkeypatch):
    _clip_job(job, OH // 2)
    assert _run(job, job / "r.mkv") == 0
    r = _result(job)["overlays"][0]
    assert r["verdict"] == "ok" and r["vs_prediction"] < 0.005 and 0.35 < r["clipped_share"] < 0.6
    monkeypatch.setattr(OG, "CLIP", 2.0)                                  # without the mask: the false fail
    assert _run(job, job / "r.mkv") == 1


def test_a_wrong_grade_still_fails_beside_clipped_highlights(job):
    _clip_job(job, OH // 2)
    st = json.loads((job / "state.json").read_text())
    st["placed"][0]["cdl"] = dict(st["placed"][0]["cdl"], Slope="0.6 0.6 0.6")
    (job / "state.json").write_text(json.dumps(st))
    assert _run(job, job / "r.mkv") == 1


def test_an_overlay_clipped_all_over_is_not_checked(job):
    _clip_job(job, OH)
    assert _run(job, job / "r.mkv") == 2
    r = _result(job)["overlays"][0]
    assert r["verdict"].startswith("not checked: clipped") and len(r["skipped_frames"]) == 3 and not r["fail"]


def test_equals_form_of_the_flag_and_a_render_starting_late(job):
    from gigsteady.eval.overlays import main
    _render(job / "r.mkv", GRADE, TR)
    base = [str(job), "--state", str(job / "state.json"), "--timeline", f"{OW}x{OH}"]
    assert main(base + [f"--grade-render={job / 'r.mkv'}", "--record-in", str(REC_IN)]) == 0
    with pytest.raises(SystemExit, match="before the render's record_in"):
        main(base + [f"--grade-render={job / 'r.mkv'}", "--record-in", str(REC_START + 1)])
