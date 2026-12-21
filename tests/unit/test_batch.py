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
    x = next(c for c in cmds if "/m/a.mp4" in c)
    kept = tmp_path / "v2" / "gyro_cal" / "a_1234.json"          # copied, so v2 can be the source for v3
    assert x[x.index("--gyro-cal") + 1] == str(kept)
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
    f.write_text('[{"name": "x", "src": "/m/a.mp4", "in": 0, "out": 10, "zoom_x": 1.5, "record_start": 7}, '
                 '{"name": "y", "src": "/m/a.mp4", "start": 5, "n": 10}]')
    x, y = with_source_rows(load_shots(f), f)
    assert x["zoom_x"] == 1.5 and x["record_start"] == 7 and (y["in"], y["out"], y["handles"]) == (5, 15, 0)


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


def test_fits_and_shots_made_without_the_focal_length_are_redone_once_it_can_be_read(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import numpy as np
    from gigsteady import batch, io, probe, track
    from gigsteady.gyro import calib, fuse
    rng, known, fitted = np.random.default_rng(0), {}, []
    monkeypatch.setattr(probe, "probe", lambda s: SimpleNamespace(has_rtmd=True, frames=1000, fps=25))
    monkeypatch.setattr(io, "decode_gray", lambda *a: None)
    monkeypatch.setattr(track, "picture_steps", lambda g: (None, None, None))
    monkeypatch.setattr(fuse, "focal_mm", lambda src, start, n, fps: known.get(start))

    def shot_fit(src, start, n, *a):
        fitted.append(start)
        A = rng.normal(0, 1, (60, 3))
        f = known.get(start)
        return {"r2": 0.9, "offset": 0.0, "steps": 60, "ibis": False, "A": A.tolist(), "Y": (A * [9, 9, 1]).tolist(),
                "focal": None if f is None else [f] * 60}
    monkeypatch.setattr(calib, "shot_fit", shot_fit)
    shots = [{"name": k, "src": "/m/a.mp4", "in": i, "out": i + 50, "handles": 0} for k, i in (("a", 100), ("b", 200))]

    def f_ref():
        path = batch.calibrate_job(shots, tmp_path, Options(), jobs=1)["/m/a.mp4"]
        return json.loads(open(path).read())["/m/a.mp4"]["f_ref"]
    assert f_ref() is None and f_ref() is None and fitted == [100, 200]        # no focal length: the cache is used
    known[100] = 50.0
    assert f_ref() is None and fitted == [100, 200, 100] and "no focal length for ['b']" in capsys.readouterr().out
    known[200] = 50.0
    assert f_ref() == 50.0 and f_ref() == 50.0 and fitted == [100, 200, 100, 200]
    rep = {"src": "/m/a.mp4", "start": 100, "frames": 50, "fps": "25/1", "focal_ratio": "unknown"}
    assert batch._focal_came(rep) and not batch._focal_came({**rep, "start": 300})
    assert not batch._focal_came({**rep, "focal_ratio": [1.0, 1.0]})
