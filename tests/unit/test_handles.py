"""gigsteady eval handles: a changed cut against a job's outputs, and the re-render list."""
import json
import os

from gigsteady.eval import handles as Hd
from gigsteady.pipeline import Options


def _job(tmp_path, outs):
    (tmp_path / "outputs").mkdir()
    for name, src, start, end in outs:
        mov = tmp_path / "outputs" / f"{name}.mov"
        mov.write_bytes(b"")
        (tmp_path / "outputs" / f"{name}.json").write_text(json.dumps(
            {"src": src, "in": start + 25, "out": end - 25, "start": start, "end": end, "output": str(mov)}))
    return tmp_path


def test_check_inside_and_past_each_handle(tmp_path):
    job = _job(tmp_path, [("A", "/m/a.mp4", 7255, 7430), ("B", "/m/a.mp4", 9000, 9200)])
    outs = Hd.outputs(job)
    rows = {r["name"]: r for r in Hd.check([
        {"name": "trim", "src": "/m/a.mp4", "in": 7280, "out": 7380},
        {"name": "ext", "src": "/m/a.mp4", "in": 7280, "out": 7456},        # 26 past the window: 51 past the cut
        {"name": "early", "src": "/m/a.mp4", "in": 8990, "out": 9100},
        {"name": "gone", "src": "/m/other.mp4", "in": 0, "out": 50},
    ], outs)}
    assert rows["trim"]["status"] == "inside" and (rows["trim"]["place_start"], rows["trim"]["place_end"]) == (25, 125)
    assert rows["ext"]["status"] == "re-render" and rows["ext"]["tail_short"] == 26 and rows["ext"]["head_short"] == 0
    assert rows["ext"]["output_name"] == "A"
    assert rows["early"]["status"] == "re-render" and rows["early"]["head_short"] == 10
    assert rows["gone"]["status"] == "no output"


def test_missing_output_file(tmp_path):
    job = _job(tmp_path, [("A", "/m/a.mp4", 0, 100)])
    (job / "outputs" / "A.mov").unlink()
    rows = Hd.check([{"name": "in", "src": "/m/a.mp4", "in": 10, "out": 90},
                     {"name": "past", "src": "/m/a.mp4", "in": 10, "out": 120}], Hd.outputs(job))
    assert [r["status"] for r in rows] == ["missing", "re-render"]


def test_an_existing_output_that_holds_the_shot_wins(tmp_path):
    job = _job(tmp_path, [("A", "/m/a.mp4", 0, 200), ("B", "/m/a.mp4", 50, 120)])
    (job / "outputs" / "A.mov").unlink()
    rows = Hd.check([{"name": "s", "src": "/m/a.mp4", "in": 60, "out": 110}], Hd.outputs(job))
    assert (rows[0]["status"], rows[0]["output_name"], rows[0]["place_start"]) == ("inside", "B", 10)


def test_same_file_by_another_path(tmp_path):
    real = tmp_path / "a.mp4"
    real.write_bytes(b"")
    link = tmp_path / "link.mp4"
    os.symlink(real, link)
    (tmp_path / "job").mkdir()
    job = _job(tmp_path / "job", [("A", str(real), 0, 100)])
    rows = Hd.check([{"name": "s", "src": str(link), "in": 10, "out": 90}], Hd.outputs(job))
    assert rows[0]["status"] == "inside"


def test_main_writes_the_rerender_list(tmp_path, capsys):
    job = _job(tmp_path, [("A", "/m/a.mp4", 7255, 7430)])
    shots = [{"name": "keep", "src": "/m/a.mp4", "in": 7280, "out": 7405},
             {"name": "ext", "src": "/m/a.mp4", "in": 7280, "out": 7456, "record_start": 1}]
    (tmp_path / "new.json").write_text(json.dumps(shots))
    dest = tmp_path / "rr.json"
    assert Hd.main([str(job), str(tmp_path / "new.json"), "--rerender", str(dest)]) == 1
    assert json.loads(dest.read_text()) == [shots[1]]
    out = capsys.readouterr().out
    assert "RE-RENDER  ext: source 7280-7456 runs 26 past its tail (A holds 7255-7430)" in out
    (tmp_path / "ok.json").write_text(json.dumps(shots[:1]))
    assert Hd.main([str(job), str(tmp_path / "ok.json"), "--rerender", str(dest)]) == 0
    assert json.loads(dest.read_text()) == []                     # the earlier list doesn't linger


def test_track_region_default_keeps_the_resume_key():
    """Adding the option must not re-render existing jobs: the default leaves the key as before."""
    import hashlib
    from dataclasses import asdict
    from gigsteady import __version__
    d = asdict(Options())
    del d["track_region"]
    old = hashlib.sha1(json.dumps({**d, "version": __version__}, sort_keys=True).encode()).hexdigest()[:12]
    assert Options().key() == old
    assert Options(track_region="edges").key() != old


def test_option_args_carry_track_region():
    from gigsteady.cli import option_args
    args = option_args(Options(track_region="edges"))
    assert args[args.index("--track-region") + 1] == "edges"


def test_a_moved_job_is_read_from_where_it_is(tmp_path):
    job = tmp_path / "old"
    job.mkdir()
    _job(job, [("A", "/m/a.mp4", 0, 100)])
    job.rename(tmp_path / "new")
    r = Hd.check([{"name": "in", "src": "/m/a.mp4", "in": 10, "out": 90}], Hd.outputs(tmp_path / "new"))[0]
    assert r["status"] == "inside" and r["output"] == str(tmp_path / "new" / "outputs" / "A.mov")
