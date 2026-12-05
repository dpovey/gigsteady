"""The placer's grade routes for multicam originals with extra nodes (node 1 only, DRX) and the DI route for overlays
from Render in Place files, against the fake Resolve. Nothing here talks to a real Resolve."""
import json

import pytest
from fake_resolve import IDENTITY, World

from gigsteady.resolve import place, rip_di
from gigsteady.resolve.drt import di_path
from gigsteady.resolve.place import Mismatch

LUT = "/luts/x.cube"


def _row(name, start, end, **kw):
    return {"name": name, "status": "ok", "angle": "CAM A", "record_start": start, "record_end": end,
            "place_start": 25, "place_end": 25 + end - start, "output": f"/media/job/outputs/{name}.mov",
            "stab_zoom": 1.1, "angle_transform": {}, **kw}


def _scene(tmp_path, title=False, **kw):
    w = World(multicam_copies_nothing=True, **kw)
    tl = w.timeline("Main", video_tracks=3)
    tl.tracks["video"][1]["name"] = "gigsteady"
    if title:
        w.item(tl, 3, 0, 5000, "title")
    job = tmp_path / "job"
    job.mkdir()
    return w, tl, job


def _mc(w, tl, start, end, nodes, name="Show Multicam - CAM A"):
    return w.item(tl, 1, start, end, name, nodes=nodes, media_type="Multicam")


def _placer(w, tl, job):
    tp = place.TrackPlacer(w, job, "gigsteady", tl.GetUniqueId(), log=lambda *a: None)
    slept = []
    tp.sleep = slept.append
    return tp, slept


def _placed(tl, start):
    return next(it for it in tl.GetItemListInTrack("video", 2) if it.GetStart() == start)


def test_grade_route():
    w = World()
    tl = w.timeline("T")
    one = _mc(w, tl, 0, 10, [{"lut": LUT, "cdl": dict(IDENTITY)}])
    off = _mc(w, tl, 10, 20, [{"lut": LUT, "cdl": dict(IDENTITY)}, {"lut": "", "cdl": None, "enabled": False}])
    on = _mc(w, tl, 20, 30, [{"lut": LUT, "cdl": dict(IDENTITY)}, {"lut": "", "cdl": None, "tools": ["Dehaze"]}])
    plain = w.item(tl, 1, 30, 40, "clip Render 3.mov", nodes=[{"lut": LUT, "cdl": None}, {"lut": "", "cdl": None}])
    assert [place.grade_route(x) for x in (one, off, on, plain)] == ["copy", "node1", "drx", "copy"]


def test_multicam_routes_place_every_grade(tmp_path):
    w, tl, job = _scene(tmp_path, grab_fails=1)
    tl.playhead = "00:00:01:00"
    _mc(w, tl, 1000, 1100, [{"lut": LUT, "cdl": dict(IDENTITY)}])
    _mc(w, tl, 1100, 1200, [{"lut": LUT, "cdl": dict(IDENTITY)}, {"lut": "", "cdl": dict(IDENTITY), "enabled": False},
                            {"lut": "", "cdl": None, "enabled": False}])
    graded = [{"lut": LUT, "cdl": dict(IDENTITY), "enabled": True, "tools": []},
              {"lut": "", "cdl": {**IDENTITY, "Saturation": 0.9}, "enabled": True, "tools": ["Dehaze"]}]
    _mc(w, tl, 1200, 1300, [dict(n) for n in graded])
    tp, slept = _placer(w, tl, job)
    st = tp.run([_row("A_1000", 1000, 1100), _row("A_1100", 1100, 1200), _row("A_1200", 1200, 1300)])
    by = {x["name"]: x for x in st["placed"]}
    assert by["A_1000"]["grade_route"] == "copy" and by["A_1000"]["lut_how"] == "SetLUT fallback"
    assert by["A_1100"]["grade_route"] == "node1" and _placed(tl, 1100).nodes[0]["lut"] == LUT
    assert by["A_1200"]["grade_route"] == "drx" and by["A_1200"]["lut_how"] == "ApplyGradeFromDRX"
    assert _placed(tl, 1200).nodes == graded
    assert w.grabs == [("color", "00:00:48:10")] * 2 and len(slept) == 2      # one GrabStill None, then a still
    assert w.page == "edit" and tl.playhead == "00:00:01:00" and w.deleted_stills == 1
    assert by["A_1200"]["drx"].startswith(str(job / "drx" / "A_1200"))


def test_drx_grab_refuses_when_another_item_is_on_top(tmp_path):
    w, tl, job = _scene(tmp_path, title=True)
    _mc(w, tl, 1200, 1300, [{"lut": LUT, "cdl": dict(IDENTITY)}, {"lut": "", "cdl": None, "tools": ["Dehaze"]}])
    tp, _ = _placer(w, tl, job)
    with pytest.raises(Mismatch, match="not the original"):
        tp.run([_row("A_1200", 1200, 1300)])
    assert tp.state["created"]["items"] == [] and w.page == "edit"


def test_drx_that_does_not_take_stops(tmp_path):
    w, tl, job = _scene(tmp_path, drx_works=False)
    _mc(w, tl, 1200, 1300, [{"lut": LUT, "cdl": dict(IDENTITY)}, {"lut": "", "cdl": None, "tools": ["Dehaze"]}])
    tp, _ = _placer(w, tl, job)
    with pytest.raises(Mismatch, match="DRX read-back differs"):
        tp.run([_row("A_1200", 1200, 1300)])


def test_a_write_refuses_after_the_timeline_changed(tmp_path):
    w, tl, job = _scene(tmp_path)
    tp, _ = _placer(w, tl, job)
    tp.guard_write(tl)
    w.project.current = w.timeline("Other", current=False)
    with pytest.raises(Mismatch, match="current timeline"):
        tp.guard_write(tl)


# ---- RiP rows: the _DI clips ------------------------------------------------------------------------------------

DWG = {"Input Color Space": "DaVinci WG", "Input Gamma": "DaVinci Intermediate"}


def _rip_scene(tmp_path, di_props=DWG, with_di=True):
    w, tl, job = _scene(tmp_path)
    w.item(tl, 1, 2000, 2100, "Show Multicam - CAM A Render 12.mov", nodes=[{"lut": LUT, "cdl": dict(IDENTITY)}])
    src = "/renders/Show Multicam - CAM A Render 12.mov"
    m = _row("A_2000", 2000, 2100, kind="rip", src=src, place_start=0, place_end=100)
    root = w.project.mp.root
    from fake_resolve import MediaPoolItem
    root.clips.append(MediaPoolItem(src, DWG))
    if with_di:
        root.clips.append(MediaPoolItem(str(di_path(m["output"])), di_props))
    return w, tl, job, m


def test_rip_rows_place_their_di_clip(tmp_path):
    w, tl, job, m = _rip_scene(tmp_path)
    tp, _ = _placer(w, tl, job)
    st = tp.run([m])
    assert w.appended[0].path == "/media/job/outputs/A_2000_DI.mov" and w.imports == []
    assert st["placed"][0]["kind"] == "rip" and st["placed"][0]["grade_route"] == "copy"


@pytest.mark.parametrize("kw,msg", [({"with_di": False}, "run the DI route"),
                                    ({"di_props": {"Input Color Space": "DaVinci WG", "Input Gamma": "Rec.709"}},
                                     "reads")])
def test_rip_rows_refuse_a_missing_or_misread_di_clip(tmp_path, kw, msg):
    w, tl, job, m = _rip_scene(tmp_path, **kw)
    tp, _ = _placer(w, tl, job)
    with pytest.raises(Mismatch, match=msg):
        tp.run([m])
    assert w.appended == []


# ---- the DI route's Resolve steps ---------------------------------------------------------------------------------

def test_route_export_import_and_delete_scratch(tmp_path):
    w, tl, job, m = _rip_scene(tmp_path, with_di=False)
    r = rip_di.Route(w, job, tl.GetUniqueId(), project="Show", log=lambda *a: None)
    drt = tmp_path / "scratch.drt"
    r.export_scratch([m], drt)
    assert json.loads(drt.read_text())["clips"] == [m["output"], m["src"]]       # the overlay was imported first
    assert w.project.current is tl and len(r.state["scratch"]) == 1 and r.state["media"]
    assert r.state["exported"]["pairs"] == [["Show Multicam - CAM A Render 12.mov", "A_2000.mov"]]
    patched = tmp_path / "patched.drt"
    patched.write_text(json.dumps({"di": [{"path": str(di_path(m["output"])), "props": DWG}]}))
    r.import_patched([m], patched)
    assert w.project.current is tl and len(r.state["scratch"]) == 2
    assert rip_di.di_clips(w.project.mp, [m])[m["output"]].GetClipProperty("Input Gamma") == "DaVinci Intermediate"
    n = w.project.GetTimelineCount()
    r.delete_scratch()
    assert w.project.GetTimelineCount() == n - 2 and w.project.current is tl
    assert all(s.get("deleted") for s in json.loads((job / rip_di.STATE).read_text())["scratch"])


def test_route_guards(tmp_path):
    w, tl, job, m = _rip_scene(tmp_path)
    with pytest.raises(Mismatch, match="project"):
        rip_di.Route(w, job, tl.GetUniqueId(), project="Another show")
    r = rip_di.Route(w, job, tl.GetUniqueId(), log=lambda *a: None)
    w.project.current = w.timeline("Other", current=False)
    with pytest.raises(Mismatch, match="current timeline"):
        r.export_scratch([m], tmp_path / "x.drt")
    w.project.current = tl
    r.export_scratch([m], tmp_path / "x.drt")
    sc = place.find_timeline_by_id(w.project, r.state["scratch"][0]["id"])
    sc.name = "renamed by someone"
    with pytest.raises(Mismatch, match="renamed"):
        r.delete_scratch()


# ---- review fixes ---------------------------------------------------------------------------------------------

def test_drx_grab_waits_for_the_playhead_and_reruns_in_the_same_job(tmp_path):
    w, tl, job = _scene(tmp_path, unsettled=1)
    orig = _mc(w, tl, 1200, 1300, [{"lut": LUT, "cdl": dict(IDENTITY)}, {"lut": "", "cdl": None, "tools": ["Dehaze"]}])
    a = place.grab_drx(w, w.project, tl, orig, job / "drx", "A_1200", sleep=lambda s: None)
    b = place.grab_drx(w, w.project, tl, orig, job / "drx", "A_1200", sleep=lambda s: None)
    assert a != b and a.exists() and b.exists() and len(w.grabs) == 2      # first try saw no item, second grabbed


def test_node1_route_refuses_an_enabled_later_node_on_the_overlay(tmp_path):
    w, tl, job = _scene(tmp_path)
    w.multicam_copies_nothing = False      # this build carries the nodes, and turns node 2 on
    orig = _mc(w, tl, 1100, 1200, [{"lut": LUT, "cdl": dict(IDENTITY)}, {"lut": "", "cdl": None, "enabled": False}])
    new = w.item(tl, 2, 1100, 1200, "ov", nodes=[])
    real = orig.CopyGrades

    def copy_on(targets):
        real(targets)
        for t in targets:
            t.nodes[1]["enabled"] = True
    orig.CopyGrades = copy_on
    with pytest.raises(Mismatch, match="nodes \\[2\\] enabled"):
        place.copy_grade(orig, new, "ov", only_node1=True)


def test_empty_interpretations_prove_nothing(tmp_path):
    empty = {"Input Color Space": "", "Input Gamma": ""}
    w, tl, job, m = _rip_scene(tmp_path, di_props=empty)
    next(c for c in w.project.mp.root.clips if c.path == m["src"]).props.update(empty)
    tp, _ = _placer(w, tl, job)
    with pytest.raises(Mismatch, match="reads"):
        tp.run([m])
