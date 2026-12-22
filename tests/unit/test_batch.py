import json

import pytest

from gigsteady.batch import run_batch
from gigsteady.pipeline import Options


def test_batch_resume_and_option_change(coded_clips, tmp_path):
    shots = tmp_path / "shots.json"
    shots.write_text(json.dumps([{"name": "a", "src": coded_clips["h264_25"], "in": 40, "out": 60}]))
    job = tmp_path / "job"
    opt = Options(handles=5, fuse=0, gpu=False)
    r1 = run_batch(shots, job, opt, jobs=1)
    assert r1[0]["status"] == "ok" and r1[0]["frames"] == 30 and r1[0]["handle_in"] == 5
    assert (job / "outputs/a.mov").exists() and not (job / "outputs/a.partial.mov").exists()
    assert run_batch(shots, job, opt, jobs=1)[0]["status"] == "skipped"
    (job / "outputs/a.partial.mov").write_bytes(b"junk")              # a killed earlier run
    r3 = run_batch(shots, job, Options(handles=5, fuse=0, gpu=False, crop_budget=1.05), jobs=1)
    assert r3[0]["status"] == "ok" and not (job / "outputs/a.partial.mov").exists()


def test_handles_clamp_at_file_start(coded_clips, tmp_path):
    shots = tmp_path / "shots.json"
    shots.write_text(json.dumps([{"name": "b", "src": coded_clips["h264_25"], "in": 3, "out": 20}]))
    r = run_batch(shots, tmp_path / "job", Options(handles=10, fuse=0, gpu=False), jobs=1, render=False)
    assert r[0]["handle_in"] == 3 and r[0]["handle_out"] == 10


def test_gyro_cal_from_reuses_an_earlier_jobs_calibration(tmp_path, monkeypatch):
    import json
    import os
    from gigsteady import batch
    from gigsteady.pipeline import Options
    earlier = tmp_path / "v1"
    (earlier / "gyro_cal").mkdir(parents=True)
    (earlier / "gyro_cal" / "a_1234.json").write_text(json.dumps({"/m/a.mp4": {"M": [[1]], "offset": 0}}))
    assert batch.job_cals(earlier) == {os.path.realpath("/m/a.mp4"): str(earlier / "gyro_cal" / "a_1234.json")}
    shots = tmp_path / "shots.json"
    shots.write_text(json.dumps([{"name": "x", "src": "/m/a.mp4", "in": 0, "out": 10},
                                 {"name": "y", "src": "/m/b.mp4", "in": 0, "out": 10}]))
    calibrated, cmds = [], []
    monkeypatch.setattr(batch, "calibrate_job", lambda s, *a: calibrated.extend(x["name"] for x in s) or {})

    class Done:
        returncode = 1
    monkeypatch.setattr(batch.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or Done())
    batch.run_batch(shots, tmp_path / "v2", Options(), jobs=1, gyro_cal_from=earlier)
    assert calibrated == ["y"]                                   # only the file without a calibration
    x = next(t for t in (json.loads(c[-1]) for c in cmds) if t["src"] == "/m/a.mp4")
    kept = tmp_path / "v2" / "gyro_cal" / "a_1234.json"          # copied, so v2 can be the source for v3
    assert x["options"]["gyro_cal"] == str(kept)
    assert batch.job_cals(tmp_path / "v2") == {os.path.realpath("/m/a.mp4"): str(kept)}
    (earlier / "gyro_cal" / "a_9999.json").write_text(json.dumps({"/m/a.mp4": {"M": [[2]], "offset": 0}}))
    with pytest.raises(SystemExit, match="two calibrations"):
        batch.job_cals(earlier)
    (earlier / "outputs").mkdir()                                 # the outputs' reports say which one is current
    (earlier / "gyro_cal" / "a_0000.json").write_text(json.dumps({"/m/a.mp4": {"M": [[3]], "offset": 0}}))
    for name in ("a_9999.json", "a_1234.json"):
        (earlier / "outputs" / "x.json").write_text(json.dumps({"options": {"gyro_cal": f"/old/gyro_cal/{name}"}}))
        assert batch.job_cals(earlier) == {os.path.realpath("/m/a.mp4"): str(earlier / "gyro_cal" / name)}


@pytest.mark.parametrize("opt", [{"gyro_cal": "/x.json"}, {"gyro": "off"}, {"mode": "lock"}])
def test_gyro_cal_from_with_an_option_that_ignores_it_is_refused(tmp_path, opt):
    (tmp_path / "shots.json").write_text('[{"name": "x", "src": "/m/a.mp4", "in": 0, "out": 10}]')
    with pytest.raises(SystemExit, match="no effect"):
        run_batch(tmp_path / "shots.json", tmp_path / "job", Options(**opt), gyro_cal_from=tmp_path)
    assert not (tmp_path / "job").exists()                        # refused before anything is written


def test_the_jobs_shots_keep_what_the_list_said(tmp_path):
    from gigsteady.batch import load_shots, with_source_rows
    f = tmp_path / "shots.json"
    f.write_text('[{"name": "x", "src": "/m/a.mp4", "in": 0, "out": 10, "zoom_x": 1.5, "record_start": 7}]')
    x, = with_source_rows(load_shots(f), f)
    assert x["zoom_x"] == 1.5 and x["record_start"] == 7 and (x["in"], x["out"], x["handles"]) == (0, 10, None)


@pytest.mark.parametrize("rows, says", [
    ('[{"name": "y", "src": "/m/a.mp4", "in": 5}]', "has no out"),
    ('[{"name": "y", "src": "a", "in": 0, "out": 1}, {"name": "y", "src": "a", "in": 1, "out": 2}]', "two shots named y")])
def test_a_shot_list_that_cannot_run_says_why(tmp_path, rows, says):
    from gigsteady.batch import load_shots
    (tmp_path / "s.json").write_text(rows)
    with pytest.raises(SystemExit, match=says):
        load_shots(tmp_path / "s.json")


def test_a_resume_with_more_shots_updates_the_jobs_list(tmp_path, monkeypatch):
    import json
    from gigsteady import batch
    monkeypatch.setattr(batch, "calibrate_job", lambda *a: {})

    class Done:
        returncode = 1
    monkeypatch.setattr(batch.subprocess, "run", lambda cmd, **kw: Done())
    f, shot = tmp_path / "s.json", {"src": "/m/a.mp4", "in": 0, "out": 10}
    for rows in ([{"name": "a", **shot}, {"name": "b", **shot}], [{"name": "a", "zoom_x": 1.5, **shot}, {"name": "c", **shot}]):
        f.write_text(json.dumps(rows))
        batch.run_batch(f, tmp_path / "job", Options(), jobs=1)
    got = {s["name"]: s.get("zoom_x") for s in json.loads((tmp_path / "job" / "shots.json").read_text())}
    assert got == {"a": 1.5, "b": None, "c": None}
