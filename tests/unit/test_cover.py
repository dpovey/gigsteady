"""gigsteady resolve cover: how much tighter than framed each cut will be, from the items' properties, before a render."""
import json

import pytest

from gigsteady.cli import main
from gigsteady.eval import cover as C
from gigsteady.resolve.names import item_keys


def _props(**kw):
    return {"ZoomX": 1.0, "ZoomY": 1.0, "RotationAngle": 0.0, "Pan": 0.0, "Tilt": 0.0, "DynamicZoomEnabled": False, **kw}


def _shot(name, start, **kw):
    return {"name": name, "record_start": start, "record_end": start + 50, "item_id": f"id{start}",
            "angle_transform": {}, **kw}


def _row(props, shot=None, stab=1.10):
    return C.row(C.placements([shot or _shot("A", 100)])[0], props, stab, (3840, 2160))


def test_a_tilt_that_needs_more_than_the_editors_zoom_over_the_crop():
    r = _row(_props(ZoomX=1.5, ZoomY=1.5, Tilt=-543.0))
    assert r["cover_zoom"] == pytest.approx(1.5028, abs=1e-4) and r["placed_zoom"] == r["cover_zoom"]
    assert r["tighter_pct"] == pytest.approx(10.2, abs=0.05)
    r = _row(_props(ZoomX=1.3, ZoomY=1.3, Pan=579.0, Tilt=-323.0))
    assert r["cover_zoom"] == pytest.approx(1.3016, abs=1e-4)
    assert _row(_props(ZoomX=1.5, ZoomY=1.5, Tilt=-543.0), stab=1.02)["tighter_pct"] == pytest.approx(2.2, abs=0.05)


def test_a_zoomed_cut_with_room_keeps_the_editors_framing():
    assert _row(_props(ZoomX=1.5, ZoomY=1.5))["tighter_pct"] == 0.0
    assert _row(_props()) is None                                    # no transform: the stabiliser's crop alone


def test_the_angles_own_transform_counts():
    r = _row(_props(), _shot("A", 100, angle_transform={"zoom": [1.05, 1.05], "rotation": 0.7}))
    assert r["editor_zoom"] == 1.05 and r["rotation"] == 0.7 and r["tighter_pct"] > 0


def test_what_was_not_read_is_unknown_not_zero():
    assert _row(None)["status"] == "unknown: item not read"
    p = _props(ZoomX=1.5, ZoomY=1.5)
    del p["Tilt"]
    assert _row(p)["status"] == "unknown: no Tilt"
    assert _row(_props(ZoomX=1.5, DynamicZoomEnabled=True))["status"].startswith("Dynamic Zoom")


def _merged():
    return _shot("T_te", 300, parts=[
        {"record_start": 300, "record_end": 320, "offset": 0, "item_id": "p1"},
        {"record_start": 320, "record_end": 340, "offset": 20, "item_id": "p2", "place": "editor", "why": "Dynamic Zoom"},
        {"record_start": 340, "record_end": 350, "offset": 40, "item_id": None, "place": "editor", "why": "not selected"}])


def test_parts_of_a_merged_shot_share_the_property_readers_keys():
    by_id, by_range = item_keys([_shot("A", 100), _merged()])
    assert by_id == {"id100": "A", "p1": "T_te@300", "p2": "T_te@320"} and by_range[(340, 350)] == "T_te@340"
    assert [p["key"] for p in C.placements([_shot("A", 100), _merged()])] == ["A", "T_te@300", "T_te@320"]


def test_through_the_cli(tmp_path, capsys):
    sj, pj = tmp_path / "shots.json", tmp_path / "props.json"
    sj.write_text(json.dumps([_shot("A", 100), _shot("B", 200), _merged()]))
    props = {"A": _props(ZoomX=1.5, ZoomY=1.5, Tilt=-543.0), "B": _props(), "T_te@300": _props(ZoomX=1.2, ZoomY=1.2)}
    pj.write_text(json.dumps(props))
    assert main(["resolve", "cover", str(sj), str(pj)]) == 0
    out = capsys.readouterr().out
    assert out.count("editor to choose") == 1 and "10.2%" in out and "1 other cuts" in out
    d = json.loads((tmp_path / "shots.cover.json").read_text())
    assert [c["name"] for c in d["cuts"]] == ["A", "T_te@300", "T_te@320"]
    pj.write_text(json.dumps({"A": props["A"]}))
    assert main(["resolve", "cover", str(sj), str(pj)]) == 1
