import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gigsteady import cli
from gigsteady.pipeline import Options
from gigsteady.probe import probe


def _parse(*argv):
    return cli.parser().parse_args(argv)


def test_the_commands_defaults_are_the_options_defaults():
    assert cli.options(_parse("stabilise", "a.mp4", "-o", "b.mov")) == Options()
    assert cli.options(_parse("batch", "s.json", "job")) == Options()


def test_every_flag_reaches_the_options():
    a = _parse("stabilise", "a.mp4", "-o", "b.mov", "--mode", "track", "--handles", "3", "--crop-budget", "1.2",
               "--smoother", "gauss", "--track-region", "edges", "--zoom", "1.3", "--fuse", "2", "--fuse-denoise", "0.5",
               "--fuse-contrast", "0.1", "--no-gyro", "--gyro-cal", "c.json", "--cpu", "--min-free-gb", "1")
    assert cli.options(a) == Options(mode="track", handles=3, crop_budget=1.2, smoother="gauss", track_region="edges",
                                     zoom=1.3, fuse=2, fuse_denoise=0.5, fuse_contrast=0.1, gyro="off",
                                     gyro_cal="c.json", gpu=False, min_free_gb=1)


@pytest.mark.parametrize("group, command", [(g, c) for g, (_, cs) in cli.GROUPS.items() for c in cs])
def test_every_grouped_command_answers_help_under_its_own_name(group, command, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([group, command, "--help"])
    assert e.value.code == 0 and f"gigsteady {group} {command}" in capsys.readouterr().out


@pytest.mark.parametrize("old, new", cli.MOVED.items())
def test_an_old_name_says_what_it_is_called_now(old, new, capsys):
    group, command = new.split()
    assert command in cli.GROUPS[group][1]
    assert cli.main([*old.split(), "x"]) == 2
    assert f"gigsteady {new}" in capsys.readouterr().err


def test_a_clip_that_is_not_there_is_one_line_not_a_traceback(tmp_path):
    with pytest.raises(SystemExit, match="nope.mp4"):
        cli.main(["probe", str(tmp_path / "nope.mp4")])


def test_no_ffmpeg_says_how_to_get_it(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit, match="brew install ffmpeg"):
        cli.main(["probe", "a.mp4"])


@pytest.mark.parametrize("span", [("60", "60"), ("300", "310")])
def test_a_range_outside_the_clip_is_refused(coded_clips, tmp_path, span):
    with pytest.raises(SystemExit, match="--in"):
        cli.main(["stabilise", coded_clips["h264_25"], "--in", span[0], "--out", span[1], "-o", str(tmp_path / "o.mov")])


def test_a_batch_with_a_failed_shot_exits_1(coded_clips, tmp_path):
    (tmp_path / "s.json").write_text(json.dumps([{"name": "x", "src": str(tmp_path / "gone.mp4"), "in": 0, "out": 9}]))
    assert cli.main(["batch", str(tmp_path / "s.json"), str(tmp_path / "job"), "--no-gyro", "--min-free-gb", "0"]) == 1


def test_probe_describes_a_clip(coded_clips, capsys):
    assert cli.main(["probe", coded_clips["h264_2997"]]) == 0
    out = capsys.readouterr().out
    assert "640x360" in out and "29.97 fps" in out and "300 frames, 10.0 s" in out


def test_the_source_is_never_the_output(coded_clips, tmp_path):
    src = tmp_path / "a.mov"
    src.write_bytes(Path(coded_clips["h264_25"]).read_bytes())
    (tmp_path / "link.mov").symlink_to(src)
    partial = tmp_path / "b.partial.mov"        # b.mov is written under this name first
    partial.write_bytes(src.read_bytes())
    for clip, out in ((src, "a.mov"), (src, "link.mov"), (partial, "b.mov")):
        with pytest.raises(SystemExit, match="overwrite the source"):
            cli.main(["stabilise", str(clip), "-o", str(tmp_path / out)])
        assert clip.read_bytes() == Path(coded_clips["h264_25"]).read_bytes()
    assert src.read_bytes() == Path(coded_clips["h264_25"]).read_bytes()


@pytest.mark.parametrize("argv, says", [
    (["stabilise", "CLIP", "-o", "out.mp4"], "name it .mov"), (["batch", "none.json", "job"], "none.json: no such file")])
def test_an_ordinary_mistake_is_one_line(coded_clips, argv, says):
    with pytest.raises(SystemExit, match=says):
        cli.main([coded_clips["h264_25"] if a == "CLIP" else a for a in argv])


def test_a_range_too_long_for_memory_is_refused():
    from types import SimpleNamespace
    from gigsteady.pipeline import check_memory
    hd = SimpleNamespace(width=3840, height=2160)
    check_memory(1500, hd)
    with pytest.raises(SystemExit, match="in parts"):
        check_memory(10 ** 7, hd)
    most = int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 / (960 * 540))
    check_memory(int(most * 0.9), hd)
    with pytest.raises(SystemExit, match="lower --jobs"):       # two shots at once share it
        check_memory(int(most * 0.9), hd, jobs=2)


def test_a_variable_frame_rate_is_refused_with_the_way_out(tmp_path):
    src = str(tmp_path / "vfr.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=60:d=4", "-vf",
                    "select='gte(t,2)+not(mod(n,2))'", "-fps_mode", "vfr", "-c:v", "libx264", src], check=True)
    assert "variable" in probe(src).describe()
    with pytest.raises(SystemExit, match="ffmpeg -i vfr.mp4 -vf fps=60"):
        cli.main(["stabilise", src, "-o", str(tmp_path / "o.mov")])


@pytest.mark.parametrize("text, says", [
    ("[{", "isn't valid JSON"), ('{"name": 1}', "must be a list"),
    ('[{"name": "a", "src": "x.mov", "in": "ten", "out": 20}]', "in is 'ten', not a frame number")])
def test_a_bad_shot_list_is_one_line(tmp_path, text, says):
    (tmp_path / "shots.json").write_text(text)
    with pytest.raises(SystemExit, match=says):
        cli.main(["batch", str(tmp_path / "shots.json"), str(tmp_path / "job")])


def test_paths_that_cannot_work_are_one_line(coded_clips, tmp_path):
    (tmp_path / "file").write_text("")
    for argv in (["batch", str(tmp_path), str(tmp_path / "job")], ["check", "gyro", str(tmp_path / "nojob")],
                 ["stabilise", coded_clips["h264_25"], "-o", str(tmp_path / "file" / "o.mov")]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert isinstance(e.value.code, str) and str(tmp_path) in e.value.code


def test_a_source_without_video_fails_alone(coded_clips, tmp_path):
    aud = str(tmp_path / "a.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", aud], check=True)
    with pytest.raises(SystemExit, match="has no video"):
        cli.main(["probe", aud])
    from gigsteady.batch import _has_rtmd
    assert _has_rtmd(aud) is False


def test_a_portrait_phone_clip_comes_out_upright(coded_clips, tmp_path):
    """Phones store a sideways picture and a rotation tag."""
    from conftest import read_code
    from gigsteady import io
    src = str(tmp_path / "r.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", coded_clips["h264_25"], "-c", "copy", src],
                   check=True)
    c = probe(src)
    assert (c.width, c.height) == (360, 640) and c.rotation in (90, 270)
    frames = list(io.read_rgb48(src, 37, 3))
    assert frames[0].shape == (640, 360, 3)
    turned = [np.rot90((f[..., 1] >> 8).astype(np.uint8), -1 if c.rotation == 90 else 1) for f in frames]
    assert [read_code(f) for f in turned] == [37, 38, 39]
    assert io.decode_gray(src, 0, 1).shape[1:] == (1706, 960)
