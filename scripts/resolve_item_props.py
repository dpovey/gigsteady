"""Read-only: transform/crop/stabiliser properties of the given shots' items on the current timeline, by unique id, else
by record range (a cut list may carry no ids). Keyed by shot name; a shot merged across a through-edit gives one entry
per part, "<name>@<record_start>". `gigsteady resolve cover` reads the output.
Usage: /usr/bin/python3 scripts/resolve_item_props.py <shots.json> > props.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gigsteady.resolve.bridge import connect, guard  # noqa: E402
from gigsteady.resolve.names import item_keys  # noqa: E402

KEYS = ("ZoomX", "ZoomY", "Pan", "Tilt", "RotationAngle", "CropLeft", "CropRight", "CropTop", "CropBottom",
        "FlipX", "FlipY", "DynamicZoomEase", "DynamicZoomEnabled", "CompositeMode", "Opacity", "RetimeProcess", "Scaling")
guard()
p = connect().GetProjectManager().GetCurrentProject()
if p.IsRenderingInProgress():
    sys.exit("render in progress")
tl = p.GetCurrentTimeline()
by_id, by_range = item_keys(json.loads(Path(sys.argv[1]).read_text()))
out = {}
for it in tl.GetItemListInTrack("video", 1) or []:
    key = by_id.get(it.GetUniqueId()) or by_range.get((it.GetStart(), it.GetEnd()))
    if key:
        pr = it.GetProperty() or {}
        out[key] = {k: pr.get(k) for k in KEYS if k in pr}
        out[key].setdefault("DynamicZoomEnabled", it.GetProperty("DynamicZoomEnabled"))
        out[key]["stab"] = {k: v for k, v in pr.items() if "stab" in k.lower()}
print(json.dumps(out, indent=1))
missing = sorted((set(by_id.values()) | set(by_range.values())) - set(out))
if missing:
    print(f"not on V1 of the current timeline: {', '.join(missing)}", file=sys.stderr)
