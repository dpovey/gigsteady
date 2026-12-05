"""Place a finished job on a Resolve timeline (see gigsteady.resolve.place), or undo it.

Duplicate mode: places on a duplicate of a timeline, with a new V2; the original is never changed.
  /usr/bin/python3 scripts/resolve_place.py <job_dir> "<master timeline>" "<duplicate name>"
  /usr/bin/python3 scripts/resolve_place.py <job_dir> --undo
  /usr/bin/python3 scripts/resolve_place.py <job_dir> --replace <new outputs dir>   (re-rendered media, same names)

Existing-track mode: places on an existing, unlocked video track of the CURRENT timeline, found by name; the timeline
keeps its unique id. Pass that id (resolve_items.py prints it as timeline_id); the run refuses on any other timeline, a missing or
locked track, or a track with anything in an overlay's span. Writes <job>/place_track_state.json and a before/after
snapshot diff (<job>/place_track_diff.json), and stops if anything outside the track changed (crop matches' V1 zooms
are expected).
  /usr/bin/python3 scripts/resolve_place.py <job_dir> --track "<track name>" --timeline-id <unique id>
  /usr/bin/python3 scripts/resolve_place.py <job_dir> --track "<track name>" --timeline-id <unique id> --undo
The undo deletes only the items the run created on that track (by unique id) and puts back the crop-matched zooms.

The job needs manifest.json (scripts/manifest.py) and shots.json (angle transforms)."""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gigsteady.resolve.bridge import connect, guard  # noqa: E402
from gigsteady.resolve import place  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("job", type=Path)
ap.add_argument("names", nargs="*", help="duplicate mode: <master timeline> <duplicate name>")
ap.add_argument("--undo", action="store_true")
ap.add_argument("--replace", type=Path, help="duplicate mode: directory of re-rendered outputs (same names)")
ap.add_argument("--track", help="existing-track mode: the video track's name on the current timeline")
ap.add_argument("--timeline-id", help="existing-track mode: the current timeline's unique id (required)")
a = ap.parse_intermixed_args()
if a.track and not a.timeline_id:
    sys.exit("--track needs --timeline-id <the current timeline's unique id>")
if a.track and (a.names or a.replace):
    sys.exit("--track places on the current timeline: give no timeline names and no --replace")
if not a.track and not a.undo and not a.replace and len(a.names) != 2:
    sys.exit('duplicate mode needs "<master timeline>" "<duplicate name>" (or use --track)')

log = lambda *x: print(*x, flush=True)  # noqa: E731
guard()
job = a.job
r = connect()
if a.undo:
    if a.track:
        st = place.undo_track(r, job, a.timeline_id, log=log)
        print(f"UNDO DONE deleted={st['undo_deleted']} zooms_restored={len(st['undo_zoom_reverted'])}")
    else:
        place.undo(r, job, log=log)
        print("UNDO DONE")
    sys.exit(0)
if a.replace:
    place.replace_media(r, job, a.replace, log=log)
    print("REPLACE DONE")
    sys.exit(0)
shots = {s["name"]: s for s in json.loads((job / "shots.json").read_text())}
rows = json.loads((job / "manifest.json").read_text())
problem = place.manifest_problem(rows)
if problem:
    sys.exit(f"{job / 'manifest.json'}: {problem}")
manifest = [dict(shots[m["name"]], **m) for m in rows]
if a.track:
    pl = place.TrackPlacer(r, job, a.track, a.timeline_id, log=log)
else:
    pl = place.Placer(r, job, a.names[0], a.names[1], log=log)
try:
    pl.run(manifest)
    print("PLACE DONE", pl.summary())
    for x in pl.state["placed"]:
        if x.get("lut_how") == "no CopyGrades (CDL-only grade)":       # placed before the 6 Dec 2026 change
            print(f"  {x['name']}: placed by the earlier CDL-only route (no CopyGrades); re-place it to carry its primaries")
        elif x.get("lut_how") != "CopyGrades" or x["cdl_how"] not in ("SetCDL", "none"):
            print(f"  {x['name']}: LUT by {x.get('lut_how')}, CDL by {x['cdl_how']}")
except Exception as e:
    traceback.print_exc()
    print("PLACE STOPPED:", e, f"({pl.summary()} before the stop; state in {pl.state_p})", flush=True)
    try:
        pl.restore()
    except Exception as e2:
        print("restore failed:", e2)
    sys.exit(1)
