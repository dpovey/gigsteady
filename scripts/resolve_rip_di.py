"""The DI-interpretation route for a job's overlays from Render in Place files (shots of "kind": "rip"), before
resolve_place.py places them. See gigsteady.resolve.rip_di for the steps and gigsteady.resolve.drt for why.

  /usr/bin/python3 scripts/resolve_rip_di.py export  <job> --timeline-id <id> <scratch.drt>   (Resolve: scratch timeline -> .drt)
  python3 scripts/resolve_rip_di.py         patch   <job> <scratch.drt> <patched.drt>         (offline; makes the _DI.mov copies)
  /usr/bin/python3 scripts/resolve_rip_di.py import  <job> --timeline-id <id> <patched.drt>   (Resolve: import, read back)
  /usr/bin/python3 scripts/resolve_rip_di.py cleanup <job> --timeline-id <id>                 (Resolve: delete the scratch timelines)

The Resolve steps run only while the timeline with that unique id is current, and make it current again after each
scratch step. State: <job>/rip_di_state.json. The job needs manifest.json (scripts/manifest.py) and shots.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gigsteady.resolve import drt, place  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("step", choices=["export", "patch", "import", "cleanup"])
ap.add_argument("job", type=Path)
ap.add_argument("files", nargs="*", type=Path)
ap.add_argument("--timeline-id", help="the unique id of the timeline the overlays go on (Resolve steps)")
ap.add_argument("--project", help="refuse unless this project is open")
a = ap.parse_args()

shots = {s["name"]: s for s in json.loads((a.job / "shots.json").read_text())}
manifest = json.loads((a.job / "manifest.json").read_text())
problem = place.manifest_problem(manifest)
if problem:
    sys.exit(f"{a.job / 'manifest.json'}: {problem}")
rows = [dict(shots[m["name"]], **m) for m in manifest if m["status"] == "ok"]
rows = [m for m in rows if m.get("kind") == "rip"]
if not rows:
    sys.exit("no rows of kind 'rip' in this job")
want = {"export": 1, "patch": 2, "import": 1, "cleanup": 0}[a.step]
if len(a.files) != want:
    sys.exit(f"{a.step} takes {want} file argument(s)")

if a.step == "patch":
    from gigsteady.resolve.rip_di import pairs  # noqa: E402
    for d in drt.patch_archive(a.files[0], a.files[1], pairs(rows)):
        print(f"{d['overlay']}: interpretation of {d['rip']}; file {d['di_file']}")
    print("PATCH DONE", a.files[1])
    sys.exit(0)

if not a.timeline_id:
    sys.exit(f"{a.step} needs --timeline-id <the unique id of the timeline the overlays go on>")
from gigsteady.resolve.bridge import connect, guard  # noqa: E402
from gigsteady.resolve.rip_di import Route  # noqa: E402

guard()
log = lambda *x: print(*x, flush=True)  # noqa: E731
route = Route(connect(), a.job, a.timeline_id, project=a.project, log=log)
if a.step == "export":
    route.export_scratch(rows, a.files[0])
elif a.step == "import":
    route.import_patched(rows, a.files[0])
else:
    route.delete_scratch()
print(a.step.upper(), "DONE")
