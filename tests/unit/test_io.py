from fractions import Fraction

import numpy as np
import pytest

from conftest import read_code
from gigsteady import io, timecode
from gigsteady.probe import probe


@pytest.mark.parametrize("name", ["h264_25", "h264_2997", "hevc_25"])
@pytest.mark.parametrize("start", [0, 1, 47, 48, 49, 137, 290])
def test_ranged_decode_is_frame_exact(coded_clips, name, start):
    g = io.decode_gray(coded_clips[name], start, 5, width=640)
    assert [read_code(f) for f in g] == list(range(start, min(start + 5, 300)))


@pytest.mark.parametrize("name", ["h264_2997", "hevc_25"])
def test_rgb_reader_matches_and_counts(coded_clips, name):
    frames = list(io.read_rgb48(coded_clips[name], 100, 4))
    assert len(frames) == 4 and frames[0].dtype == np.uint16
    assert [read_code((f[..., 1] >> 8).astype(np.uint8)) for f in frames] == [100, 101, 102, 103]


def test_rgb_reader_raises_past_end(coded_clips):
    with pytest.raises(RuntimeError, match="decoder ended"):
        list(io.read_rgb48(coded_clips["h264_25"], 298, 5))


def test_probe(coded_clips):
    c = probe(coded_clips["h264_2997"])
    assert c.fps == Fraction(30000, 1001) and (c.width, c.height) == (640, 360) and c.frames == 300


def test_prores_roundtrip(coded_clips, tmp_path):
    out = str(tmp_path / "o.mov")
    w = io.ProResWriter(out, 640, 360, Fraction(25), timecode="01:00:00:10")
    for f in io.read_rgb48(coded_clips["hevc_25"], 10, 6):
        w.write(f)
    w.close()
    c = probe(out)
    assert c.codec == "prores" and c.frames == 6 and c.timecode == "01:00:00:10"
    assert [read_code(f) for f in io.decode_gray(out, 0, 6, width=640)] == list(range(10, 16))


NTSC, NTSC60 = Fraction(30000, 1001), Fraction(60000, 1001)


@pytest.mark.parametrize("tc, fps, n", [
    ("01:00:00:10", Fraction(25), 90010), ("00:01:00:00", NTSC, 1800),       # non-drop counts every number
    ("00:00:59;29", NTSC, 1799), ("00:01:00;02", NTSC, 1800), ("00:10:00;00", NTSC, 17982),
    ("01:00:00;00", NTSC, 107892), ("00:00:59;59", NTSC60, 3599), ("00:01:00;04", NTSC60, 3600),
    ("01:00:00;00", NTSC60, 215784), ("00:01:00;08", Fraction(120000, 1001), 7200)])
def test_timecode_both_ways(tc, fps, n):
    assert timecode.to_frames(tc, fps) == n
    assert timecode.from_frames(n, fps, timecode.is_drop(tc)) == tc


def test_a_drop_frame_mark_at_a_rate_without_one_is_ignored():
    assert timecode.to_frames("00:01:00;00", 25) == 1500 and timecode.from_frames(1500, 25, True) == "00:01:00:00"


@pytest.mark.parametrize("fps", [NTSC, NTSC60])
def test_drop_frame_survives_every_frame_of_eleven_minutes(fps):
    tcs = [timecode.from_frames(n, fps, True) for n in range(round(660 * fps))]
    assert len(set(tcs)) == len(tcs)
    assert all(timecode.to_frames(tc, fps) == n for n, tc in enumerate(tcs))


def test_hardware_prores_falls_back_to_software_when_ffmpeg_cannot_open_it(monkeypatch, capsys):
    from gigsteady import io as gio
    monkeypatch.setattr(gio, "_encoder_ok", {})
    monkeypatch.setattr(gio.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 1})())
    assert gio.usable_encoder("prores_videotoolbox") == "prores_ks"
    assert gio.usable_encoder("prores_videotoolbox") == "prores_ks"
    assert capsys.readouterr().err.count("not available") == 1
    assert gio.usable_encoder("prores_ks") == "prores_ks"
