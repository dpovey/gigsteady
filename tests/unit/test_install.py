"""What a pip/uv install needs: the gyro reader is found wherever it was installed, and the disk check works on any
volume."""
import shutil
from collections import namedtuple
from fractions import Fraction
from pathlib import Path

import pytest

from gigsteady import pipeline
from gigsteady.gyro import cache


def _exe(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("#!/bin/sh\n")
    p.chmod(0o755)
    return p


def test_gs_gyro_prefers_env_then_package_then_checkout(tmp_path, monkeypatch):
    env, pkg, co = _exe(tmp_path / "env/gs-gyro"), tmp_path / "pkg/gs-gyro", tmp_path / "co/gs-gyro"
    monkeypatch.setattr(cache, "PACKAGED", pkg)
    monkeypatch.setattr(cache, "CHECKOUT", co)
    monkeypatch.setenv("GIGSTEADY_GS_GYRO", str(env))
    assert cache.gs_gyro() == env
    monkeypatch.delenv("GIGSTEADY_GS_GYRO")
    _exe(co)
    assert cache.gs_gyro() == co
    _exe(pkg)
    assert cache.gs_gyro() == pkg


def test_gs_gyro_missing_says_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PACKAGED", tmp_path / "a")
    monkeypatch.setattr(cache, "CHECKOUT", tmp_path / "b")
    monkeypatch.delenv("GIGSTEADY_GS_GYRO", raising=False)
    with pytest.raises(FileNotFoundError, match="GIGSTEADY_GS_GYRO"):
        cache.gs_gyro()
    monkeypatch.setenv("GIGSTEADY_GS_GYRO", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        cache.gs_gyro()


Clip = namedtuple("Clip", "fps width height")
Usage = namedtuple("Usage", "total used free")


def test_check_disk_keeps_the_floor_on_the_outputs_disk(tmp_path, monkeypatch):
    clip, a_min = Clip(Fraction(25), 3840, 2160), pipeline.PRORES_HQ_GB_PER_MIN_4K
    asked = []
    monkeypatch.setattr(shutil, "disk_usage", lambda p: asked.append(p) or Usage(0, 0, int((25 + a_min + 1) * 1e9)))
    pipeline.check_disk(tmp_path / "out.mov", 25 * 60, clip, 25)                 # one minute fits, 1 GB to spare
    assert asked == [tmp_path]
    with pytest.raises(SystemExit, match="--min-free-gb"):
        pipeline.check_disk(tmp_path / "out.mov", 25 * 120, clip, 25)            # two don't
    pipeline.check_disk(tmp_path / "out.mov", 25 * 120, clip, 1)
