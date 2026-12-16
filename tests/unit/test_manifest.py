"""scripts/manifest.py: the gyro outcome a report carries, in the manifest's words."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from gigsteady.gyro.status import gyro_fields

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("rep, used, status", [
    ({"gyro": "used", "r2": 0.9}, True, "used"),
    ({"gyro": "gyro-only", "r2": 0.4}, True, "gyro-only"),
    ({"gyro": "rejected", "r2": 0.42}, False, "rejected (own fit R2 0.42)"),
    ({"gyro": "rejected", "r2": 0.42, "gyro_cal": "mismatch: IBIS data differs from the job's"}, False,
     "rejected (mismatch: IBIS data differs from the job's; own fit R2 0.42)"),
    ({"gyro": "too few picture matches to calibrate"}, False, "too few picture matches to calibrate"),
    ({"gyro": "unavailable: no cache"}, False, "unavailable: no cache"),
    ({"gyro": "none"}, False, "none")])
def test_gyro_is_true_only_when_it_shaped_the_path(rep, used, status):
    assert gyro_fields(rep) == {"gyro": used, "gyro_status": status}


def test_a_report_without_gyro_was_never_tried():
    f = gyro_fields({})
    assert f["gyro"] is False and f["gyro_status"].startswith("not tried")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_the_manifest_keeps_the_reason(tmp_path):
    (tmp_path / "outputs").mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x36:r=25:d=0.4", "-c:v", "prores_ks",
                    str(tmp_path / "outputs" / "A.mov")], check=True)
    (tmp_path / "shots.json").write_text(json.dumps([{"name": "A", "src": "/m/a.mp4", "in": 2, "out": 8}]))
    (tmp_path / "outputs" / "A.json").write_text(json.dumps(
        {"handle_in": 2, "handle_out": 2, "mode": "track", "zoom": 1.1, "gyro": "rejected", "r2": 0.42,
         "options_key": "k", "version": "0"}))
    subprocess.run([sys.executable, str(REPO / "scripts/manifest.py"), str(tmp_path)], check=True, capture_output=True)
    m = json.loads((tmp_path / "manifest.json").read_text())[0]
    assert m["status"] == "ok" and m["gyro"] is False and m["gyro_status"] == "rejected (own fit R2 0.42)"
    assert "rejected (own fit R2 0.42)" in (tmp_path / "manifest.csv").read_text()
