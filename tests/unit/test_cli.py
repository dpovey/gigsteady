import json

import pytest

from gigsteady import cli
from gigsteady.pipeline import Options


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
