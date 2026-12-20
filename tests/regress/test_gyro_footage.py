"""Gyro on the roaming FX3 test clip (C5691): ranged dump = prototype full dump; T1/T3 fused paths = prototype
(records repo)."""
from pathlib import Path

import numpy as np
import pytest

from gigsteady.gyro import cache
from gigsteady.pipeline import Options, analyse
from gigsteady.records import records_path
from fixture_io import read_motion
from media import bottb, proto

SRC = str(bottb("Footage/CAM A (Roaming)/C5691.MP4"))
PROTO = proto()
FIX = records_path("tests/fixtures/proto_paths")
pytestmark = [pytest.mark.footage, pytest.mark.skipif(not Path(SRC).exists(), reason="set GIGSTEADY_MEDIA_BOTTB to the folder holding Footage/")]


def test_cache_matches_full_dump():
    full = PROTO / "gyro/C5691.bin"
    if not full.exists():
        pytest.skip("prototype dump not present")
    d = cache.load(SRC, 530_000, 535_000)
    f = np.fromfile(full, "<f8").reshape(-1, 7)
    f = f[(f[:, 0] >= 530_000) & (f[:, 0] < 535_000)]
    assert len(d["imu"]) == len(f) and np.array_equal(d["imu"][:, 1:4], f[:, 1:4])
    assert np.abs(d["imu"][:, 0] - f[:, 0]).max() < 0.05


@pytest.mark.parametrize("name,start", [pytest.param(n, s, marks=pytest.mark.records(FIX / f"{n}.csv"))
                                        for n, s in (("T1_fused_l1", 13300), ("T3_fused_l1", 15400))])
def test_fused_track_parity(name, start):
    a = analyse(SRC, start, 350, Options(mode="track"))
    _, _, ref = read_motion(FIX / f"{name}.csv")
    assert a["report"]["gyro"] == "used" and a["report"]["r2"] >= 0.84 and a["report"]["ibis"]
    assert np.abs(a["p"][:, :2] * a["k"] - ref).max() < 0.5
