"""gigsteady.resolve.place against a fake Resolve (tests/unit/fake_resolve.py): the grade (SetCDL from GetCDL, CopyGrades only for LUT and node state),
the existing-track mode (place, refusals, undo) and the duplicate mode."""
import json

import pytest

from fake_resolve import IDENTITY, World
from gigsteady.resolve import place
from gigsteady.resolve.place import Mismatch

GRADED = {"Slope": "1.050000 1.000000 0.980000", "Offset": "0.010000 0.000000 -0.005000",
          "Power": "1.000000 1.000000 1.000000", "Saturation": 1.05}


def _row(name, start, end, out):
    return {"name": name, "status": "ok", "angle": "CAM A", "record_start": start, "record_end": end,
            "place_start": 25, "place_end": 25 + end - start, "output": f"/media/job/outputs/{out}.mov",
            "stab_zoom": 1.1, "angle_transform": {}}


def scene(tmp_path, crop_match=True, **kw):
    """A current timeline: V1 multicam cuts (one graded on two nodes, one with a second node that has no CDL), V2
    named "gigsteady" holding an unrelated item outside the overlay spans, V3 titles; a manifest of two overlays and a
    crop match for the cut after the first overlay."""
    w = World(**kw)
    tl = w.timeline("Main", video_tracks=3)
    tl.tracks["video"][1]["name"] = "gigsteady"
    tl.tracks["video"][2]["name"] = "titles"
    tl.SetMarkInOut(900, 2500)
    tl.playhead = "01:02:03:04"
    plain = w.item(tl, 1, 1000, 1100, "Multicam CAM A", nodes=[{"lut": "", "cdl": dict(IDENTITY)},
                                                             {"lut": "", "cdl": None}])
    nxt = w.item(tl, 1, 1100, 1200, "Multicam CAM A")
    graded = w.item(tl, 1, 2000, 2100, "Multicam CAM A",
                    nodes=[{"lut": "/luts/a.cube", "cdl": dict(GRADED)}, {"lut": "", "cdl": dict(GRADED, Saturation=0.9)}])
    other = w.item(tl, 2, 3000, 3100, "someone else's overlay")
    w.item(tl, 3, 0, 5000, "title")
    job = tmp_path / "job"
    job.mkdir()
    rows = [_row("A_1000", 1000, 1100, "A_1000"), _row("A_2000", 2000, 2100, "A_2000")]
    if crop_match:
        (job / "crop_matches.json").write_text(json.dumps([{
            "record_start": 1100, "record_end": 1200, "angle": "CAM A", "overlay": "A_1000",
            "overlay_record_start": 1000, "overlay_record_end": 1100}]))
    return w, tl, job, rows, {"plain": plain, "next": nxt, "graded": graded, "other": other}


def run_track(w, tl, job, rows, log=None):
    logs = []
    tp = place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId(), log=lambda *a: logs.append(" ".join(map(str, a))))
    return tp, tp.run(rows), logs


# ---- the grade (copy_grade): SetCDL from GetCDL is the primary path ------------------------------------------------

def _pair(w, tl, orig_nodes, new_nodes=None):
    o = w.item(tl, 1, 0, 10, "o", nodes=orig_nodes)
    n = w.item(tl, 2, 0, 10, "n", nodes=[] if new_nodes is None else new_nodes)
    return o, n


def _fresh():
    return [{"lut": "", "cdl": dict(IDENTITY)}]          # a new timeline item: one corrector node


def test_a_cdl_only_original_still_goes_through_copygrades_then_setcdl():
    """Dean, 2026-12-06: no route skips CopyGrades (Primaries hold more than the CDL), and the CDL is always set:
    CopyGrades dropped it on 9 of 9 graded overlays on Immigrant Song."""
    w = World(copy_cdl=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries"]}], _fresh())
    calls = []
    real = o.CopyGrades
    o.CopyGrades = lambda t: calls.append(t) or real(t)
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "SetCDL")
    assert len(calls) == 1
    assert [c["NodeIndex"] for c in w.setcdl_calls] == ["1"] and w.setcdl_calls[0]["Saturation"] == "1.05"
    assert n.GetCDL(1)["Slope"] == GRADED["Slope"]


def test_setcdl_returning_false_stops():
    w = World(setcdl_works=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED)}], _fresh())
    with pytest.raises(Mismatch, match="SetCDL on node 1 returned False"):
        place.copy_grade(o, n, "s", log=lambda *a: None)


@pytest.mark.parametrize("orig_nodes", [
    [{"lut": "/luts/a.cube", "cdl": dict(GRADED)}],                                   # a LUT
    [{"lut": "", "cdl": dict(GRADED)}, {"lut": "", "cdl": None}],                     # a second node
    [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries", "Qualifier"]}],          # another tool
])
def test_every_grade_uses_copygrades_then_sets_the_cdl(orig_nodes):
    w = World(copy_cdl=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, orig_nodes)
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "SetCDL")
    assert n.GetNodeGraph().GetNumNodes() == len(orig_nodes)
    assert n.GetCDL(1)["Slope"] == GRADED["Slope"] and [c["NodeIndex"] for c in w.setcdl_calls] == ["1"]


def test_cdl_is_set_even_when_copygrades_carried_it():
    """The same order as bottb's place_main.py: SetCDL on every node with a CDL, whatever CopyGrades did."""
    w = World(copy_cdl=True)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "x", "cdl": dict(GRADED)}, {"lut": "", "cdl": None},
                         {"lut": "", "cdl": dict(IDENTITY)}])
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "SetCDL")
    assert [c["NodeIndex"] for c in w.setcdl_calls] == ["1"]       # the no-CDL and identity nodes are left alone
    assert n.GetCDL(2) is None


def test_identity_cdl_on_an_ungraded_original_is_not_set():
    """Uptown Funk, 2026-12-06: GetCDL on an empty node returns a truthy identity dict; setting it added a "Saturation,
    Hue & Lum Mix" tool the original lacks, and check_tools stopped the run on all five overlays over ungraded cuts."""
    w = World(copy_cdl=True, setcdl_adds_tool=True)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(IDENTITY), "tools": []}], _fresh())
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "none")
    assert w.setcdl_calls == [] and n.GetNodeGraph().GetToolsInNode(1) == []


def test_identity_on_one_side_and_none_on_the_other_compare_equal():
    w = World(copy_cdl=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(IDENTITY)}], [{"lut": "", "cdl": None}])
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "none")


def test_a_real_cdl_still_set_when_setcdl_adds_the_tool_on_both():
    w = World(copy_cdl=False, setcdl_adds_tool=True)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Saturation, Hue & Lum Mix"]}], _fresh())
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "SetCDL")
    assert n.GetCDL(1)["Slope"] == GRADED["Slope"]


def test_overlay_with_extra_nodes_takes_the_original_structure():
    w = World(copy_cdl=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED)}], _fresh() + _fresh())
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "SetCDL")
    assert n.GetNodeGraph().GetNumNodes() == 1


def test_no_cdl_on_the_original_is_read_back_only():
    w = World()
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "x", "cdl": None}])
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "none")
    assert w.setcdl_calls == []


def test_setcdl_that_does_not_take_stops():
    w = World(copy_cdl=False, setcdl_works=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "x", "cdl": dict(GRADED)}])
    with pytest.raises(Mismatch, match="SetCDL on node 1 returned False"):
        place.copy_grade(o, n, "s", log=lambda *a: None)


def test_setcdl_that_reports_success_but_reads_back_different_stops():
    w = World(copy_cdl=False, setcdl_works=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "x", "cdl": dict(GRADED)}])
    n.SetCDL = lambda a: True
    with pytest.raises(Mismatch, match="CDL read-back differs on nodes \\[1\\]"):
        place.copy_grade(o, n, "s", log=lambda *a: None)


def test_no_getcdl_api_compares_luts_only():
    w = World(copy_cdl=False, with_cdl_api=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "x", "cdl": dict(GRADED)}])
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "unchecked (no GetCDL)")
    n.nodes[0]["lut"] = "other"
    o.CopyGrades = lambda t: True        # a CopyGrades that carried nothing: the LUT fallback still sets it
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("SetLUT fallback", "unchecked (no GetCDL)")
    assert n.GetNodeGraph().GetLUT(1) == "x"


def test_cdl_compare_ignores_number_formatting():
    a = {"Slope": "1 1 1", "Offset": "0 0 0", "Power": "1 1 1", "Saturation": 1.0}
    assert place._cdl_key(a) == place._cdl_key(IDENTITY)
    assert place._cdl_key(None) is None and place._cdl_key({}) is None
    assert place._cdl_key(GRADED) != place._cdl_key(IDENTITY)


# ---- existing-track mode -----------------------------------------------------------------------------------------

def test_track_mode_places_records_and_diffs(tmp_path):
    w, tl, job, rows, its = scene(tmp_path, copy_cdl=False)
    tl_id = tl.GetUniqueId()
    tp, st, logs = run_track(w, tl, job, rows)
    assert tl.GetUniqueId() == tl_id and w.project.timelines == [tl]          # no duplicate: same timeline, same id
    v2 = tl.GetItemListInTrack("video", 2)
    assert [(i.GetStart(), i.GetEnd(), i.GetLeftOffset()) for i in v2] == [(1000, 1100, 25), (2000, 2100, 25), (3000, 3100, 0)]
    assert st["created"]["items"] == [v2[0].GetUniqueId(), v2[1].GetUniqueId()]
    # CDLs: every grade goes through CopyGrades, then SetCDL from GetCDL
    assert [p["cdl_how"] for p in st["placed"]] == ["none", "SetCDL"]     # the plain cut's identity CDL isn't set
    assert st["cdl_set"] == 1 and "cdl_set=1" in tp.summary()          # only the graded cut
    assert v2[1].GetCDL(2)["Saturation"] == 0.9 and v2[0].GetCDL(2) is None
    assert v2[0].GetColorGroup().GetName() == "CAM A"
    # crop match on V1 took the overlay's crop, and the diff called it expected
    assert its["next"].GetProperty("ZoomX") == pytest.approx(1.1)
    assert st["unexpected_changes"] == []
    d = json.loads((job / "place_track_diff.json").read_text())
    assert set(d["diff"]) == {"video 1", "video 2"} and len(d["diff"]["video 2"]["added"]) == 2
    assert d["diff"]["video 2"]["count"] == [1, 3]
    # view restored after AppendToTimeline moved it
    assert tl.GetCurrentTimecode() == "01:02:03:04" and tl.GetMarkInOut()["video"] == {"in": 900, "out": 2500}
    saved = json.loads((job / "place_track_state.json").read_text())
    assert saved["placed"][1]["cdl_how"] == "SetCDL" and saved["track"] == 2


@pytest.mark.parametrize("setup, msg", [
    (lambda w, tl, its: setattr(w.project, "current", w.timeline("Other")), "not the expected"),
    (lambda w, tl, its: tl.SetTrackName("video", 2, "V2"), "not found"),
    (lambda w, tl, its: tl.SetTrackName("video", 3, "gigsteady"), "2 tracks have that name"),
    (lambda w, tl, its: tl.tracks["video"][1].update(locked=True), "is locked"),
    (lambda w, tl, its: w.item(tl, 2, 2050, 2300, "in the way"), "already has items in overlay spans"),
    (lambda w, tl, its: setattr(w.project, "rendering", True), "render"),
])
def test_track_mode_refuses(tmp_path, setup, msg):
    w, tl, job, rows, its = scene(tmp_path)
    setup(w, tl, its)
    before = {t: [i.GetUniqueId() for i in tl.GetItemListInTrack("video", t)] for t in (1, 2, 3)}
    with pytest.raises(Mismatch, match=msg):
        place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId(), log=lambda *a: None).run(rows)
    assert {t: [i.GetUniqueId() for i in tl.GetItemListInTrack("video", t)] for t in (1, 2, 3)} == before
    assert w.imports == []


def test_track_mode_refuses_track_one(tmp_path):
    w, tl, job, rows, its = scene(tmp_path)
    tl.SetTrackName("video", 1, "gigsteady")
    tl.SetTrackName("video", 2, "V2")
    with pytest.raises(Mismatch, match="video 1"):
        place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId(), log=lambda *a: None).run(rows)


def test_track_mode_stops_on_a_change_outside_the_track(tmp_path, monkeypatch):
    w, tl, job, rows, its = scene(tmp_path, crop_match=False)
    real = place.Placement.crop_match

    def meddle(self, v1, out=None):                # something other than the run's own steps moves a V3 item
        real(self, v1)
        tl.tracks["video"][2]["items"][0].start = 10
    monkeypatch.setattr(place.Placement, "crop_match", meddle)
    with pytest.raises(Mismatch, match="outside the target track.*video 3"):
        place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId(), log=lambda *a: None).run(rows)
    assert json.loads((job / "place_track_diff.json").read_text())["unexpected"]


def test_track_undo_removes_only_its_items_and_puts_zooms_back(tmp_path):
    w, tl, job, rows, its = scene(tmp_path)
    run_track(w, tl, job, rows)
    # after placing, the editor adds an item of their own on the same track, and moves the playhead
    theirs = w.item(tl, 2, 5000, 5100, "editor's item")
    tl.playhead = "01:09:00:00"
    with pytest.raises(Mismatch, match="state file is for timeline"):
        place.undo_track(w, job, "tl-wrong")
    w.project.current = w.timeline("Other")
    with pytest.raises(Mismatch, match="not the expected"):
        place.undo_track(w, job, tl.GetUniqueId())
    w.project.current = tl
    st = place.undo_track(w, job, tl.GetUniqueId(), log=lambda *a: None)
    assert [i.GetUniqueId() for i in tl.GetItemListInTrack("video", 2)] == [its["other"].GetUniqueId(), theirs.GetUniqueId()]
    assert len(tl.GetItemListInTrack("video", 1)) == 3 and len(tl.GetItemListInTrack("video", 3)) == 1
    assert its["next"].GetProperty("ZoomX") == 1.0 and st["undo_zoom_reverted"] == [1100]
    assert tl.GetCurrentTimecode() == "01:09:00:00"           # the view as it was when undo started
    assert st["undo_deleted"] == 2 and "undone" in st
    assert json.loads((job / "place_track_undo_diff.json").read_text())["unexpected"] == []
    with pytest.raises(Mismatch, match="already undone"):
        place.undo_track(w, job, tl.GetUniqueId())
    # and a new placement is allowed once undone; the old state is kept beside it
    run_track(w, tl, job, rows)
    assert len(list(job.glob("place_track_state.undone-*.json"))) == 1


def test_track_undo_leaves_a_zoom_the_editor_changed(tmp_path):
    w, tl, job, rows, its = scene(tmp_path)
    run_track(w, tl, job, rows)
    its["next"].SetProperty("ZoomX", 1.3)
    its["next"].SetProperty("ZoomY", 1.3)
    logs = []
    st = place.undo_track(w, job, tl.GetUniqueId(), log=lambda *a: logs.append(" ".join(map(str, a))))
    assert its["next"].GetProperty("ZoomX") == 1.3 and st["undo_zoom_reverted"] == []
    assert any("left as it is" in x for x in logs)


def test_track_mode_refuses_to_place_twice(tmp_path):
    w, tl, job, rows, its = scene(tmp_path)
    run_track(w, tl, job, rows)
    with pytest.raises(Mismatch, match="hasn't been undone"):
        place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId())


def test_diff_and_unexpected():
    b = {"video": {"1": {"name": "V1", "items": [[0, 10, "a", "i1", 1.0, 1.0]]}, "2": {"name": "g", "items": []}},
         "audio": {"1": {"items": [[0, 10, "x"]]}}}
    a = {"video": {"1": {"name": "V1", "items": [[0, 10, "a", "i1", 1.1, 1.1]]},
                   "2": {"name": "g", "items": [[0, 10, "o", "i2", 1.0, 1.0]]}},
         "audio": {"1": {"items": []}}}
    d = place.diff_snapshots(b, a)
    assert set(d) == {"video 1", "video 2", "audio 1"}
    bad = place.unexpected_changes(d, 2, {(0, 10, "o")}, set(), {"i1": (1.1, 1.1)})
    assert len(bad) == 1 and bad[0].startswith("audio 1")
    del a["audio"]["1"]["items"]
    a["audio"]["1"]["items"] = [[0, 10, "x"]]
    assert place.unexpected_changes(place.diff_snapshots(b, a), 2, {(0, 10, "o")}, set(), {"i1": (1.1, 1.1)}) == []
    assert place.unexpected_changes(place.diff_snapshots(b, a), 2, {(0, 10, "o")}, set(), {})   # zoom not expected


# ---- duplicate mode still works ----------------------------------------------------------------------------------

def test_duplicate_mode_places_on_a_new_v2_and_undo_deletes_it(tmp_path):
    w, tl, job, rows, its = scene(tmp_path, copy_cdl=False)
    pl = place.Placer(w, job, "Main", "Main gigsteady", log=lambda *a: None)
    st = pl.run(rows)
    dup = place.find_timeline(w.project, "Main gigsteady")
    assert dup is not None and w.project.current is tl and tl.GetTrackCount("video") == 3
    assert dup.GetTrackCount("video") == 4 and dup.GetTrackName("video", 2) == "gigsteady"
    assert [(i.GetStart(), i.GetEnd()) for i in dup.GetItemListInTrack("video", 2)] == [(1000, 1100), (2000, 2100)]
    assert [p["cdl_how"] for p in st["placed"]] == ["none", "SetCDL"]     # the plain cut's identity CDL isn't set
    assert st["crop_matched"][0]["result"] == "matched"
    assert its["next"].GetProperty("ZoomX") == 1.0                  # the master's item is untouched
    assert tl.GetCurrentTimecode() == "01:02:03:04"
    place.undo(w, job, log=lambda *a: None)
    assert place.find_timeline(w.project, "Main gigsteady") is None
    assert w.project.mp.root.GetSubFolderList() == []


# ---- LUT fallback (2026-12-04: CopyGrades dropped the LUT on 6 of 6 overlays on one delivery) ------------------

def test_copygrades_drops_the_lut_then_setlut_fallback_fixes_it():
    w = World(copy_lut=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "Show/a_c001.cube", "cdl": dict(IDENTITY)}, {"lut": "", "cdl": None}])
    logs = []
    assert place.copy_grade(o, n, "s", log=logs.append) == ("SetLUT fallback", "none")      # identity CDL: not set
    assert w.setlut_calls == [(1, "Show/a_c001.cube")]               # only the node that differed
    assert n.GetNodeGraph().GetLUT(1) == "Show/a_c001.cube" and "nodes [1]" in logs[0]


def test_setlut_that_does_not_take_stops():
    w = World(copy_lut=False, setlut_works=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "Show/a_c001.cube", "cdl": dict(IDENTITY)}])
    with pytest.raises(Mismatch, match="after the SetLUT fallback"):
        place.copy_grade(o, n, "s", log=lambda *a: None)


def test_both_dropped_both_fall_back_and_the_run_counts_them(tmp_path):
    w, tl, job, rows, its = scene(tmp_path, crop_match=False, copy_lut=False, copy_cdl=False)
    tp, st, logs = run_track(w, tl, job, rows)
    graded = next(x for x in st["placed"] if x["record_start"] == 2000)
    assert (graded["lut_how"], graded["cdl_how"]) == ("SetLUT fallback", "SetCDL")
    assert st["lut_fallbacks"] == 1 and "lut_fallback=1" in tp.summary()


# ---- review fixes (2026-12-03) ---------------------------------------------------------------------------------

def test_track_mode_uses_its_own_bin_and_duplicate_undo_waits_for_it(tmp_path):
    """Duplicate-mode undo deletes the clips in its bin; track-mode overlays must never play from that bin."""
    w, tl, job, rows, its = scene(tmp_path, copy_cdl=False)
    place.Placer(w, job, "Main", "Main gigsteady", log=lambda *a: None).run(rows)
    w.project.current = tl
    run_track(w, tl, job, rows)
    bins = [f.GetName() for f in w.project.GetMediaPool().GetRootFolder().GetSubFolderList()]
    assert f"gigsteady {job.name}" in bins and f"gigsteady {job.name} (track)" in bins
    with pytest.raises(Mismatch, match="place_track_state.json is live"):
        place.undo(w, job, log=lambda *a: None)


def test_every_item_an_append_returns_is_recorded_before_the_count_check(tmp_path, monkeypatch):
    w, tl, job, rows, its = scene(tmp_path, crop_match=False)
    mp = w.project.GetMediaPool()
    real = type(mp).AppendToTimeline

    def twice(self, infos):                 # e.g. linked audio comes back as a second item
        return real(self, infos) + real(self, infos)
    monkeypatch.setattr(type(mp), "AppendToTimeline", twice)
    with pytest.raises(Mismatch, match="append returned 2"):
        place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId(), log=lambda *a: None).run(rows)
    st = json.loads((job / place.TrackPlacer.STATE).read_text())
    assert len(st["created"]["items"]) == 2
    monkeypatch.setattr(type(mp), "AppendToTimeline", real)
    place.undo_track(w, job, tl.GetUniqueId(), log=lambda *a: None)
    assert [i.GetUniqueId() for i in tl.GetItemListInTrack("video", 2)] == [its["other"].GetUniqueId()]


def test_undo_puts_back_a_half_set_zoom(tmp_path):
    """A run stopped between ZoomX and ZoomY: undo reverts the axis it set and leaves the other."""
    w, tl, job, rows, its = scene(tmp_path)
    run_track(w, tl, job, rows)
    its["next"].SetProperty("ZoomY", 1.0)        # as if the stop came before ZoomY was set
    st = place.undo_track(w, job, tl.GetUniqueId(), log=lambda *a: None)
    assert (its["next"].GetProperty("ZoomX"), its["next"].GetProperty("ZoomY")) == (1.0, 1.0)
    assert st["undo_zoom_reverted"] == [1100]


def test_the_snapshot_diff_sees_pan_enable_and_track_lock(tmp_path):
    w, tl, job, rows, its = scene(tmp_path)
    b = place.timeline_snapshot(tl)
    its["graded"].SetProperty("Pan", 40.0)
    tl.tracks["video"][2]["locked"] = True
    d = place.diff_snapshots(b, place.timeline_snapshot(tl))
    bad = place.unexpected_changes(d, 2, set(), set(), {})
    assert any(x.startswith("video 1") for x in bad) and any(x.startswith("video 3") for x in bad)
    assert d["video 1"]["other_changed"] and d["video 3"]["track_state"]["now"][1] is True


def test_track_mode_fails_when_one_of_its_own_items_moved(tmp_path, monkeypatch):
    w, tl, job, rows, its = scene(tmp_path, crop_match=False)
    real = place.Placement.crop_match

    def move_own(self, v1, out=None):
        real(self, v1)
        mine = [i for i in tl.GetItemListInTrack("video", 2) if i.GetUniqueId() in self.state["created"]["items"]]
        mine[0].start, mine[0].end = mine[0].start + 5, mine[0].end + 5
    monkeypatch.setattr(place.Placement, "crop_match", move_own)
    with pytest.raises(Mismatch, match="placed at"):
        place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId(), log=lambda *a: None).run(rows)



def test_copygrades_that_reports_failure_stops():
    w = World(copygrades_returns=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries"]}], _fresh())
    with pytest.raises(Mismatch, match="CopyGrades returned False"):
        place.copy_grade(o, n, "s", log=lambda *a: None)


def test_copygrades_that_leaves_the_primaries_behind_stops():
    """Why CopyGrades runs on a CDL-only grade at all: the Primaries' contrast and temperature. Nothing else reads
    them back, so the node tools are compared."""
    w = World(copy_tools=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries"]}], _fresh())
    with pytest.raises(Mismatch, match="node tools differ from the original's on nodes \\[1\\]"):
        place.copy_grade(o, n, "s", log=lambda *a: None)


def test_state_drops_counts_an_earlier_placer_wrote(tmp_path):
    w, tl, job, rows, its = scene(tmp_path, copy_cdl=False)
    tp = place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId(), log=lambda *a: None)
    tp.state.update(copygrades=2, cdl_fallbacks=1)        # as a state file from the earlier placer would carry
    tp.save()
    saved = json.loads(tp.state_p.read_text())
    assert "copygrades" not in saved and "cdl_fallbacks" not in saved


def _cdl_tool_copy(o):
    """Resolve as the bottb thread saw it: a CDL CopyGrades dropped is also missing from GetToolsInNode, and comes
    back when SetCDL sets it."""
    real_copy = o.CopyGrades

    def copy(targets):
        real_copy(targets)
        for t in targets:
            for nd in t.nodes:
                nd["tools"] = [x for x in nd.get("tools", []) if x != "Primaries"]
            real_set = t.SetCDL

            def set_cdl(a, t=t, real_set=real_set):
                r = real_set(a)
                nd = t.nodes[int(a["NodeIndex"]) - 1]
                nd["tools"] = nd.get("tools", []) + ["Primaries"]
                return r
            t.SetCDL = set_cdl
        return True
    o.CopyGrades = copy


def test_tools_are_compared_after_setcdl():
    w = World(copy_cdl=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries", "Curves"]}], _fresh())
    _cdl_tool_copy(o)
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "SetCDL")
    assert sorted(n.GetNodeGraph().GetToolsInNode(1)) == ["Curves", "Primaries"]


def test_tools_order_is_not_compared():
    w = World()
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries", "Curves"]}], _fresh())
    real = o.CopyGrades

    def copy_reversed(targets):
        real(targets)
        for t in targets:
            t.nodes[0]["tools"] = list(reversed(t.nodes[0]["tools"]))
        return True
    o.CopyGrades = copy_reversed
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "SetCDL")
    assert n.GetNodeGraph().GetToolsInNode(1) == ["Curves", "Primaries"]


@pytest.mark.parametrize("ret", [None, True])
def test_setcdl_is_accepted_unless_it_returns_false(ret):
    """Some builds return None from SetCDL; only False stops (the read-back is the real check)."""
    w = World(copy_cdl=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED)}], _fresh())
    real = n.SetCDL
    n.SetCDL = lambda a: (real(a), ret)[1]
    assert place.copy_grade(o, n, "s", log=lambda *a: None) == ("CopyGrades", "SetCDL")
    assert n.GetCDL(1)["Slope"] == GRADED["Slope"]


def test_tools_still_differing_after_setcdl_stop():
    w = World(copy_cdl=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries", "Curves"]}], _fresh())
    real = o.CopyGrades

    def copy_without_curves(targets):
        real(targets)
        for t in targets:
            t.nodes[0]["tools"] = ["Primaries"]
        return True
    o.CopyGrades = copy_without_curves
    with pytest.raises(Mismatch, match="after CopyGrades and SetCDL"):
        place.copy_grade(o, n, "s", log=lambda *a: None)


def test_tools_are_checked_without_getcdl_too():
    w = World(with_cdl_api=False, copy_tools=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries", "Curves"]}], _fresh())
    with pytest.raises(Mismatch, match="nodes \\[1\\] after CopyGrades: "):
        place.copy_grade(o, n, "s", log=lambda *a: None)


def test_node1_route_skips_the_tools_check():
    w = World(copy_tools=False)
    tl = w.timeline("T")
    o, n = _pair(w, tl, [{"lut": "", "cdl": dict(GRADED), "tools": ["Primaries"]},
                         {"lut": "", "cdl": None, "tools": ["Dehaze"], "enabled": False}], _fresh())
    assert place.copy_grade(o, n, "s", log=lambda *a: None, only_node1=True) == ("CopyGrades", "SetCDL")


def test_tool_dicts_compare_their_names():
    class G:
        def __init__(self, t):
            self.t = t

        def GetToolsInNode(self, i):
            return self.t
    assert place.tools_diff(G({1: "Primaries", 2: "Curves"}), G({1: "Curves", 2: "Primaries"}), 1) == []
    assert place.tools_diff(G({1: "Primaries", 2: "Curves"}), G({1: "Primaries", 2: "HDR"}), 1) == [1]


def test_a_last_overlay_clipped_to_the_out_is_placed_on_the_item_that_runs_past_it(tmp_path):
    """The song's Out is 2501 (Mark Out 2500, inclusive). The last V1 cut runs 2400-2600; its overlay row was clipped
    to 2400-2501. The placer matches the item by start and places the overlay to the Out."""
    w, tl, job, rows, its = scene(tmp_path, crop_match=False)
    last = w.item(tl, 1, 2400, 2600, "Multicam CAM A")
    rows = rows + [_row("A_2400", 2400, 2501, "A_2400")]
    tp, st, logs = run_track(w, tl, job, rows)
    v2 = [(i.GetStart(), i.GetEnd()) for i in tl.GetItemListInTrack("video", 2)]
    assert (2400, 2501) in v2
    rec = st["placed"][-1]
    assert rec["original"] == last.GetUniqueId() and rec["original_end"] == 2600
    assert any("runs past the Out (2501)" in x for x in logs)


@pytest.mark.parametrize("end", [2450, 2500])
def test_an_overlay_short_of_its_item_and_of_the_out_is_still_refused(tmp_path, end):
    w, tl, job, rows, its = scene(tmp_path, crop_match=False)
    w.item(tl, 1, 2400, 2600, "Multicam CAM A")
    with pytest.raises(Mismatch, match="original not found"):
        run_track(w, tl, job, rows + [_row("A_2400", 2400, end, "A_2400")])


def test_song_out_and_find_original():
    view = {"inout": {"video": {"in": 10, "out": 99}}}
    assert place.song_out(view, 1000) == 1100 and place.song_out({"inout": {}}, 0) is None
    a, b = object(), object()
    v1 = {(0, 50): a, (50, 120): b}
    assert place.find_original(v1, {"record_start": 0, "record_end": 50}, 100) == (a, None)
    assert place.find_original(v1, {"record_start": 50, "record_end": 100}, 100)[0] is b
    assert place.find_original(v1, {"record_start": 50, "record_end": 100}, None) == (None, None)   # no Out marked


def test_song_out_ignores_a_view_of_another_timeline():
    view = {"timeline_id": "other", "inout": {"video": {"in": 0, "out": 99}}}
    assert place.song_out(view, 0, "master") is None and place.song_out(view, 0, "other") == 100


def test_a_crop_match_clipped_to_the_out_finds_the_item_that_runs_past_it(tmp_path):
    w, tl, job, rows, its = scene(tmp_path)
    last = w.item(tl, 1, 2400, 2600, "Multicam CAM A")
    (job / "crop_matches.json").write_text(json.dumps([{
        "record_start": 2400, "record_end": 2501, "angle": "CAM A", "overlay": "A_1000",
        "overlay_record_start": 1000, "overlay_record_end": 1100}]))
    tp, st, logs = run_track(w, tl, job, rows)
    assert st["crop_matched"][-1]["item"] == last.GetUniqueId() and st["crop_matched"][-1]["result"] == "matched"
