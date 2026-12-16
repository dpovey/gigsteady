"""gigsteady.shotlist: a shot list from a live cut list, mapped through an FCPXML's multicam angle table, with the
per-angle offset checked against the FCPXML and Render in Place items taken from their files. No media is read:
frame counts and timecodes are injected."""
import json

from test_fcpxml import XML

from gigsteady import shotlist
from gigsteady.resolve.fcpxml import Project
from gigsteady.resolve.names import item_keys

ANGLES = ("Desk", "Pit")


def _project(tmp_path):
    p = tmp_path / "x.fcpxml"
    p.write_text(XML)
    return Project(str(p))


def _row(a, b, angle, mt, name=None, **kw):
    return {"record_in": a, "record_out": b, "name": name or f"MC - {angle}", "angle": angle, "multicam_frame": mt,
            "zoom_x": 1.0, "dynamic_zoom": False, "track": "V1", **kw}


def _cut(*rows):
    return {"fps": 25, "items": list(rows)}


def _rip_dir(tmp_path, name="MC - Desk Render 7.mov"):
    d = tmp_path / "renders"
    d.mkdir(exist_ok=True)
    (d / name).write_bytes(b"")
    return d


def _build(tmp_path, cut, frames=14, tc="00:53:02:08", **kw):
    return shotlist.build(cut, _project(tmp_path), ANGLES, frame_count=lambda p: frames, timecode=lambda p: tc, **kw)


def test_multicam_rip_and_changed_items(tmp_path):
    d = _rip_dir(tmp_path)
    cut = _cut(_row(79500, 79530, "Desk", 20),                      # unchanged since the export: checks Desk
               _row(79530, 79550, "Pit", 40),                       # unchanged: checks Pit
               _row(79550, 79560, "Pit", 100, zoom_x=2.0),          # changed since the export: mapped by the table
               _row(79560, 79570, "Desk Render 7.mov", 0, name="MC - Desk Render 7.mov"))
    res = _build(tmp_path, cut, rip_dirs=[d])
    assert res.problems == []
    s = {x["name"]: x for x in res.shots}
    assert set(s) == {"Desk_rec79500", "Pit_rec79530", "Pit_rec79550", "Desk_rec79560"}
    assert (s["Desk_rec79500"]["src"], s["Desk_rec79500"]["in"]) == ("/Volumes/X Y/a.MP4", (104 - 100) * 25 + 20 - 10)
    assert s["Desk_rec79500"]["angle_transform"] == {"zoom": (1.05, 1.05), "rotation": 0.7}
    assert (s["Pit_rec79550"]["in"], s["Pit_rec79550"]["out"]) == (105, 115)
    assert s["Pit_rec79550"]["item_transform"] == {"zoom": [2.0, 2.0]}
    rip = s["Desk_rec79560"]
    assert rip["kind"] == "rip" and rip["angle"] == "Desk" and rip["src"] == str(d / "MC - Desk Render 7.mov")
    assert (rip["in"], rip["out"], rip["rip_handle"]) == (2, 12, 2)    # 14 frames for 10: a 2-frame handle each side
    chk = res.report["offset_checks"]
    assert chk["Desk"]["offsets"] == {"0": 1} and chk["Pit"]["offsets"] == {"0": 1}
    assert chk["Pit"]["changed_since_export"] == [79550]


def test_an_offset_against_the_fcpxml_stops_the_run(tmp_path):
    res = _build(tmp_path, _cut(_row(79500, 79530, "Desk", 21)))   # the API's left offset one frame late
    assert len(res.problems) == 1 and "offset 1" in res.problems[0]
    out = tmp_path / "shots.json"
    shotlist.write(res, out)
    assert not out.exists() and json.loads((tmp_path / "shots.report.json").read_text())["problems"]


def test_an_angle_nothing_checks_stops_unless_allowed(tmp_path):
    cut = _cut(_row(79550, 79560, "Pit", 60))
    assert "unchecked" in _build(tmp_path, cut).problems[0]
    res = _build(tmp_path, cut, allow_unchecked=True)
    assert res.problems == [] and "unchecked" in res.report["offset_checks"]["Pit"]["warning"]


def test_rip_file_checks(tmp_path):
    d = _rip_dir(tmp_path)
    cut = _cut(_row(79500, 79530, "Desk", 20), _row(79560, 79570, "Desk Render 7.mov", 0, name="MC - Desk Render 7.mov"))
    assert "not equal handles" in _build(tmp_path, cut, frames=13, rip_dirs=[d]).problems[0]
    assert "starts at" in _build(tmp_path, cut, tc="00:53:02:09", rip_dirs=[d]).problems[0]
    assert _build(tmp_path, cut, tc=None, rip_dirs=[d]).problems == []          # no timecode in the file: not checked
    assert "not found" in _build(tmp_path, cut, rip_dirs=[tmp_path]).problems[0]
    other = tmp_path / "elsewhere.mov"
    res = _build(tmp_path, cut, rip_files={"79560": str(other)})
    assert res.problems == [] and res.shots[-1]["src"] == str(other)
    (tmp_path / "x").mkdir()
    d2 = _rip_dir(tmp_path / "x")
    assert "several" in _build(tmp_path, cut, rip_dirs=[d, d2]).problems[0]


def test_a_through_edit_across_a_changed_item_merges(tmp_path):
    res = _build(tmp_path, _cut(_row(79530, 79550, "Pit", 40), _row(79550, 79560, "Pit", 60)))
    assert [s["name"] for s in res.shots] == ["Pit_rec79530_te"] and res.decisions[0]["action"] == "merged"


def test_one_file_must_cover_the_item(tmp_path):
    res = _build(tmp_path, _cut(_row(79530, 79550, "Pit", 40), _row(79550, 79570, "Pit", 190)))
    assert any("no single file covers" in p for p in res.problems)


def test_other_angles_are_items_not_shots_and_dz_is_marked(tmp_path):
    cut = _cut(_row(79500, 79530, "Desk", 20, dynamic_zoom=True), _row(79530, 79550, "Pit", 40))
    res = shotlist.build(cut, _project(tmp_path), ("Desk",), frame_count=None, timecode=None)
    assert [s["name"] for s in res.shots] == ["Desk_rec79500"] and res.shots[0]["dynamic_zoom"]
    assert len(res.items) == 2


def test_cli_writes_the_files_and_never_overwrites(tmp_path, monkeypatch):
    (tmp_path / "x.fcpxml").write_text(XML)
    (tmp_path / "cut.json").write_text(json.dumps(_cut(_row(79500, 79530, "Desk", 20), _row(79530, 79550, "Pit", 40))))
    from gigsteady.cli import main
    args = ["shots", str(tmp_path / "cut.json"), str(tmp_path / "x.fcpxml"), str(tmp_path / "shots.json"),
            "--angles", "Desk", "Pit"]
    assert main(args) == 0
    assert len(json.loads((tmp_path / "shots.json").read_text())) == 2
    assert (tmp_path / "shots.items.json").exists() and (tmp_path / "shots.through_edits.json").exists()
    try:
        main(args)
        raise AssertionError("overwrote")
    except SystemExit as e:
        assert "exists" in str(e)


def test_an_unselected_angle_that_cannot_be_mapped_does_not_stop_the_run(tmp_path):
    cut = _cut(_row(79500, 79530, "Desk", 20), _row(79530, 79550, "Pit", 190))   # Pit runs past its file
    res = shotlist.build(cut, _project(tmp_path), ("Desk",), frame_count=None, timecode=None)
    assert res.problems == [] and len(res.report["unmapped_other_angles"]) == 1 and len(res.items) == 2


def test_drop_frame_timecode_is_refused():
    import pytest
    with pytest.raises(ValueError, match="drop-frame"):
        shotlist.tc_frames("01:00:00;02", 30)


def test_a_clipped_item_is_a_shot_of_the_whole_item(tmp_path):
    """A cut list clipped to the song's In/Out: the shot takes item_start/item_end, and the multicam frame (given at
    record_in) moves back to item_start."""
    cut = _cut(_row(79530, 79550, "Pit", 40),
               _row(79552, 79556, "Pit", 102, item_start=79550, item_end=79560))   # clipped at both ends
    res = _build(tmp_path, cut)
    assert res.problems == []
    s = res.shots[-1]
    assert (s["name"], s["record_start"], s["record_end"], s["in"], s["out"]) == ("Pit_rec79550", 79550, 79560, 105, 115)
    unclipped = _build(tmp_path, _cut(_row(79530, 79550, "Pit", 40), _row(79550, 79560, "Pit", 100))).shots[-1]
    assert (unclipped["in"], unclipped["out"]) == (s["in"], s["out"])


def test_an_item_no_single_file_covers_past_the_out_stops_at_the_out(tmp_path):
    cut = _cut(_row(79530, 79550, "Pit", 40), _row(79550, 79560, "Pit", 100, item_start=79550, item_end=179560))
    res = _build(tmp_path, cut)
    s = res.shots[-1]
    assert res.problems == [] and (s["record_start"], s["record_end"], s["in"], s["out"]) == (79550, 79560, 105, 115)
    assert s["item_end"] == 179560 and item_keys([s])[1] == {(79550, 179560): s["name"]}
