"""gigsteady eval shake: the metrics on a known path, the rule, the calls, and the label file."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from gigsteady.eval import shake as S

IMMIGRANT = "Immigrant Song (Brisbane 2026)"
SYNTH = Path(__file__).resolve().parents[1] / "synthetic" / "shake_labels.json"
LABELS = S.default_db()             # the recorded label file (a record: in the records checkout after the cutover)
needs_labels = pytest.mark.skipif(not LABELS.is_file(), reason=f"recorded label file not found at {LABELS}")


def _path(n, buzz_px=0.0, sway_px=0.0, pan_px_per_frame=0.0, k=4.0):
    """A camera path in analysis px (k = 4K width / analysis width): alternating-frame buzz, a slow sway, a pan."""
    t = np.arange(n, dtype=float)
    x = pan_px_per_frame * t / k + (buzz_px / k) * np.where(t % 2, 1, -1) + (sway_px / k) * np.sin(2 * np.pi * t / 50)
    return np.column_stack([x, np.zeros(n), np.zeros(n), np.zeros(n)])


def test_buzz_shows_as_jitter_not_sway_or_pan():
    n, k = 200, 4.0
    m = S.metrics(_path(n, buzz_px=5.0, k=k), np.zeros((n, 4)), np.ones(n, bool), k, 25.0, 25, 175, 1.0)
    assert m["jitter_rms"] == pytest.approx(5.0, rel=0.15) and m["sway_rms"] < 1.0 and m["pan_fw_s_p90"] < 0.01
    assert m["frames"] == 150 and m["matched"] == 1.0


def test_sway_and_pan_land_in_their_own_bands_and_zoom_scales():
    n, k = 300, 4.0
    m = S.metrics(_path(n, sway_px=60.0, k=k), np.zeros((n, 4)), np.ones(n, bool), k, 25.0, 25, 275, 1.0)
    assert m["sway_rms"] > 20 and m["jitter_rms"] < 0.1 * m["sway_rms"]       # a 2 s sway leaves little buzz
    z = S.metrics(_path(n, sway_px=60.0, k=k), np.zeros((n, 4)), np.ones(n, bool), k, 25.0, 25, 275, 1.5)
    assert z["sway_rms"] == pytest.approx(1.5 * m["sway_rms"], rel=1e-3)
    pan = S.metrics(_path(n, pan_px_per_frame=40.0, k=k), np.zeros((n, 4)), np.ones(n, bool), k, 25.0, 25, 275, 1.0)
    assert pan["pan_fw_s_p90"] == pytest.approx(40 * 25 / 3840, rel=0.05) and pan["jitter_rms"] < 0.5
    assert pan["travel_fw"] == pytest.approx(40 * 249 / 3840, rel=0.05)


def test_rule_call():
    assert S.rule_call({"jitter_rms": 3.0, "sway_rms": 10})[0] == "stabilise"
    assert S.rule_call({"jitter_rms": 2.99, "sway_rms": 99.9})[0] == "leave"
    # no wobble line (Dean, 2026-12-06): Immigrant Song's 21774 at 109 px sway was left alone
    call, why = S.rule_call({"jitter_rms": 0.96, "sway_rms": 108.98})
    assert call == "leave" and "sway" not in why
    call, why = S.rule_call({"jitter_rms": 1, "sway_rms": 108.98}, sway_min=100.0)     # a line tried by hand
    assert call == "stabilise" and "sway 109.0 >= 100.0" in why


def test_shot_zoom():
    assert S.shot_zoom({"zoom": 1.5}) == 1.5
    assert S.shot_zoom({"item_transform": {"ZoomX": 1.5}, "angle_transform": {"zoom": [1.05, 1.05]}}) == \
        pytest.approx(1.575)
    assert S.shot_zoom({}) == 1.0
    # what `gigsteady shots` and the FCPXML reader write
    assert S.shot_zoom({"zoom_x": 1.5, "item_transform": {"zoom": [1.5, 1.5]}}) == 1.5
    assert S.shot_zoom({"zoom_x": 1.5, "item_transform": {}}) == 1.5
    assert S.shot_zoom({"parts": [{"item_transform": {"zoom": [1.5, 1.5]}}]}) == 1.5


def test_read_labels(tmp_path):
    p = tmp_path / "sel.json"
    p.write_text(json.dumps([{"name": "a", "selected": True}, {"name": "b", "selected": False}, {"name": "c"}]))
    assert S.read_labels(p) == {"a": "stabilise", "b": "leave"}
    p.write_text(json.dumps({"a": "leave"}))
    assert S.read_labels(p) == {"a": "leave"}
    p.write_text(json.dumps({"a": "maybe"}))
    with pytest.raises(SystemExit):
        S.read_labels(p)


def test_summary_on_synthetic_labels_the_rule_agrees_with_every_call():
    """The rule against a made-up song's calls: jitter alone separates them (2.4 left, 3.2 stabilised), the uncalled
    cut is left out, and a 100 px wobble line disagrees only on the big-wobble cut that was left alone."""
    db = S.load_db(SYNTH)
    g = S.summary(db)
    assert g["labelled"] == 6 and g["unlabelled"] == [] and g["rule"] == {"jitter_min": 3.0, "sway_min": None}
    assert g["disagree"] == [] and g["gap"]["jitter_rms"]["separates"] and not g["gap"]["sway_rms"]["separates"]
    assert g["gap"]["jitter_rms"]["leave_max"] == 2.4 and g["gap"]["jitter_rms"]["stabilise_min"] == 3.2
    s = S.summary(db, sway_min=100.0)
    assert [d["name"].split(": ")[-1] for d in s["disagree"]] == ["S_rec1100"]
    assert (db["rule"]["jitter_min"], db["rule"]["sway_min"]) == (S.JITTER_MIN, S.SWAY_MIN)


@pytest.mark.records
@needs_labels
def test_immigrant_song_labels_are_recorded_beside_the_numbers():
    db = S.load_db(LABELS)
    song = next(s for s in db["songs"] if s["song"] == IMMIGRANT)
    calls = [r["call"] for r in song["rows"]]
    assert len(calls) == 15 and calls.count("stabilise") == 11 and calls.count("leave") == 4
    leave = sorted(r["name"] for r in song["rows"] if r["call"] == "leave")
    assert leave == ["A_rec21599", "A_rec21774", "A_rec24259", "A_rec24713"]
    assert all({"jitter_rms", "sway_rms", "zoom"} <= set(r) for r in song["rows"])


@pytest.mark.records
@needs_labels
def test_summary_the_rule_agrees_with_every_call():
    """On Immigrant Song, jitter alone separates the calls (1.97 left, 3.55 stabilised). A 100 px wobble line, tried
    by hand, disagrees on 21774, which Dean left alone: why the ruling dropped it."""
    g = S.summary(S.load_db(LABELS))
    assert g["labelled"] >= 15 and g["rule"]["sway_min"] is None
    assert g["disagree"] == [] and g["gap"]["jitter_rms"]["separates"]
    s = S.summary(S.load_db(LABELS), sway_min=100.0)
    assert [d["name"].split(": ")[-1] for d in s["disagree"]] == ["A_rec21774"]
    db = S.load_db(LABELS)
    assert db["rule"]["sway_min"] is None and "2026-12-06" in db["rule"]["ruling"]
    # the ruling recorded with the labels and the code's defaults must agree
    assert (db["rule"]["jitter_min"], db["rule"]["sway_min"]) == (S.JITTER_MIN, S.SWAY_MIN)
    assert g["gap"]["jitter_rms"]["leave_max"] == 1.97 and g["gap"]["jitter_rms"]["stabilise_min"] == 3.55


def test_cli_from_csv_with_labels_and_record(tmp_path, capsys):
    from gigsteady.cli import main
    shots = [{"name": "a", "src": "x.mp4", "in": 0, "out": 50, "zoom": 1.0},
             {"name": "b", "src": "x.mp4", "in": 60, "out": 120, "zoom": 1.0}]
    (tmp_path / "shots.json").write_text(json.dumps(shots))
    with open(tmp_path / "m.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(S.COLUMNS))
        w.writeheader()
        for name, j, s in (("a", 5.0, 10.0), ("b", 1.0, 20.0)):
            w.writerow({"name": name, "in": 0, "out": 50, "frames": 50, "zoom": 1.0, "jitter_rms": j, "jitter_p95": j,
                        "sway_rms": s, "pan_fw_s_p90": 0, "travel_fw": 0, "l1_corr_max": 0, "matched": 1, "gyro": "used",
                        "r2": ""})
    (tmp_path / "sel.json").write_text(json.dumps([{"name": "a", "selected": True}, {"name": "b", "selected": True}]))
    db = tmp_path / "db.json"
    rc = main(["eval", "shake", str(tmp_path / "shots.json"), "--from-csv", str(tmp_path / "m.csv"), "--labels",
               str(tmp_path / "sel.json"), "--out", str(tmp_path / "o.csv"), "--record", "Song X", "--db", str(db)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "1 of 2 agree" in out and "DISAGREE b: called stabilise, rule says leave" in out
    saved = json.loads(db.read_text())
    assert saved["songs"][0]["song"] == "Song X" and [r["call"] for r in saved["songs"][0]["rows"]] == ["stabilise"] * 2
    assert saved["songs"][0]["rows"][0]["in"] == 0 and isinstance(saved["songs"][0]["rows"][0]["in"], int)
    assert json.loads((tmp_path / "o.json").read_text())["rows"][1]["rule"] == "leave"
    assert main(["eval", "shake", "--summary", "--db", str(db)]) == 0
    with pytest.raises(SystemExit):
        main(["eval", "shake", str(tmp_path / "shots.json"), "--record", "Song X", "--db", str(db)])   # no labels
