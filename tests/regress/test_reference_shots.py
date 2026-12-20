"""Reference shots with known results (pit-stabilise README). Needs the media drives: pytest -m footage, and the
recorded shot lists and prototype paths (records repo)."""
from pathlib import Path

import numpy as np
import pytest

from gigsteady import io
from gigsteady.lock import analyse_lock
from gigsteady.pipeline import Options, stabilise
from gigsteady.probe import probe
from gigsteady.records import records_path
from gigsteady.track import analyse_track
from fixture_io import find_shot, read_motion
from media import dev_dir, local, syd26

FIX = records_path("tests/fixtures")
SD = str(syd26("STATIC DESKCAM/3O1A7144.MP4"))
PIT = str(syd26("PHOTOPIT_ROAMING/0V6A0922.MP4"))
pytestmark = [pytest.mark.footage, pytest.mark.skipif(not Path(SD).exists(), reason="set GIGSTEADY_MEDIA_SYD26 to the folder holding STATIC DESKCAM/")]


def needs_records(*rel: str):
    """Skip unless every recorded file the test reads (relative to the fixtures folder) is there."""
    gone = [r for r in rel if not (FIX / r).is_file()]
    return pytest.mark.skipif(bool(gone), reason=f"recorded fixtures not found under {FIX}: {', '.join(gone)}")


def proto(name):
    return read_motion(FIX / "proto_paths" / f"{name}.csv")


@pytest.mark.records
@pytest.mark.parametrize("name", [pytest.param(n, marks=needs_records(f"proto_paths/{n}.csv"))
                                  for n in ("SD_unstab_308139", "SD_render8", "SD_render7", "SD_unstab_320904")])
def test_lock_path_parity(name):
    start, n, ref = proto(name)
    r = analyse_lock(io.decode_gray(SD, start, n))
    assert np.abs(r.p[:, :2] * 4 - ref).max() < 0.5


@pytest.mark.records
@pytest.mark.parametrize("name,shots,smoother", [
    pytest.param(n, sh, sm, marks=needs_records(sh, f"proto_paths/{n}.csv"))
    for n, sh, sm in (("PP_rec297197", "v2_photopit_shots.json", "gauss"),
                      ("HARD00_src26401", "pit_hard_shots.json", "l1"))])
def test_track_path_parity(name, shots, smoother):
    s = find_shot(FIX / shots, name)
    _, _, ref = proto(name)
    src = local(s["src"])
    c = probe(src)
    g = io.decode_gray(src, s["start"], s["n"])
    r = analyse_track(g, c.width / g.shape[2], c.width, c.height, budget=1.10, smoother=smoother)
    assert np.abs(r.p[:, :2] * 4 - ref).max() < 0.5


def test_sd_unstab_308139_burst_and_wobble():
    from gigsteady.eval.sharp import compare
    from gigsteady.eval.steady import measure
    dev = dev_dir()
    plain, fused = dev / "t_308139_plain.mov", dev / "t_308139_fuse.mov"
    stabilise(SD, 218179, 218338, plain, Options(handles=0, fuse=0))
    rep = stabilise(SD, 218179, 218338, fused, Options(handles=0))
    assert rep["mode"] == "lock" and rep["zoom"] <= 1.03 and rep["fusion"]["fused"] >= 35
    r = compare([str(plain), str(fused)])
    s0, s1 = r[str(plain)]["sharp"], r[str(fused)]["sharp"]
    # burst repaired: prototype 70 -> 92; since the exact BT.709 conversion (v0.1.2) the same frames read 67 -> 86-88
    assert s0[122:124].max() < 75 and (s1[122:124] - s0[122:124]).min() >= 15
    assert np.median(s1) >= 0.98 * np.median(s0)
    m = measure(str(fused), 0, 159, rep["zoom"])
    assert m["wobble"] <= 0.45 and m["pc_wobble"] <= 0.7               # original 5.4 / 5.2; prototype 0.36 / 0.56


def test_no_deblur_ghost_through_haze():
    """good 4 u SD_rec155859 (Dean, 2026-11-03): people moving behind haze were blended from neighbouring frames.
    Ghost in the people box on de-blurred frames (10-bit codes, max/mean): gate off 10.3/2.3, 0.5 1.5/0.7,
    0.4 1.3/0.5 (the default; 0.35 and below lose the SD_unstab_308139 burst repair)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
    from ghost_check import ghost
    dev = dev_dir()
    plain, fused = dev / "t_155859_plain.mov", dev / "t_155859_fuse.mov"
    stabilise(SD, 65899, 66004, plain, Options(handles=0, fuse=0))
    rep = stabilise(SD, 65899, 66004, fused, Options(handles=0))
    g, act = ghost(str(plain), str(fused), (1750, 650, 500, 450))
    on = act > 0                        # frames de-blur actually changed
    assert rep["fusion"]["fused"] >= 5 and on.sum() >= 5
    assert g[on].max() < 1.6 and g[on].mean() < 0.65
