"""How much tighter than the editor's framing each zoomed, panned, tilted or rotated cut will be once stabilised, before
anything is rendered.

A stabilised output has no picture outside its crop, so an overlay's zoom can't fall under what covers the frame at the
cut's rotation, pan and tilt (gigsteady.edits.cover_zoom). At zoom 1.5 and Tilt -543 px the editor's zoom over the
stabiliser's 1.10 is 1.364, but covering the frame takes 1.503: the viewer sees a picture 10% tighter than the editor
framed. The placer logs the cover's share of this, but only after the render. This lists the whole of it at handover.

The placed zoom is the placer's own (resolve.place.compose). "Tighter" is placed zoom x stabiliser zoom over the
editor's zoom. The stabiliser's zoom isn't known before the render: STAB_ZOOM is track mode's usual crop; a shot that
locks is nearer 1.02 (``--stab-zoom 1.02``). A Dynamic Zoom cut is left to the editor and isn't worked out, and neither
is a cut whose zoom, rotation, pan or tilt wasn't read: both are listed as such.

usage: /usr/bin/python3 scripts/resolve_item_props.py <shots.json> > <props.json>     (reads the current timeline)
       gigsteady resolve cover <shots.json> <props.json> [--stab-zoom 1.10] [--ask 5] [--timeline 3840x2160]
       prints a Markdown table for the handover and writes <shots stem>.cover.json; exit 1 when a cut wasn't worked out
       because its properties weren't read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..edits import cover_zoom
from ..resolve.place import TRANSFORM_KEYS, compose

STAB_ZOOM = 1.10             # track mode's usual output zoom (1.095-1.105 on delivered jobs)
ASK_PCT = 5.0                # over this, put the cut to the editor: a starting point, not a measured threshold


def placements(shots: list[dict]) -> list[dict]:
    """One row per timeline item the job will cover: a shot, or each part of a shot merged across a through-edit.
    ``key`` is the item's name in resolve_item_props.py's output."""
    out = []
    for s in shots:
        angle = s.get("angle_transform") or {}
        if not s.get("parts"):
            out.append({"key": s["name"], "record_start": s.get("record_start"), "record_end": s.get("record_end"),
                        "item_id": s.get("item_id"), "angle": angle, "dynamic_zoom": bool(s.get("dynamic_zoom"))})
            continue
        for p in s["parts"]:
            if p.get("place") == "editor" and p.get("why") != "Dynamic Zoom":
                continue                      # not selected: no overlay goes there
            out.append({"key": f"{s['name']}@{p['record_start']}", "record_start": p["record_start"],
                        "record_end": p["record_end"], "item_id": p.get("item_id"), "angle": angle,
                        "dynamic_zoom": p.get("place") == "editor"})
    return out


def row(p: dict, props: dict | None, stab_zoom: float, frame: tuple[int, int]) -> dict | None:
    """The cut's row, or None for a cut with no zoom, pan, tilt or rotation (it carries the stabiliser's crop alone)."""
    r = {"name": p["key"], "record_start": p["record_start"]}
    if p["dynamic_zoom"] or (props or {}).get("DynamicZoomEnabled"):
        return dict(r, status="Dynamic Zoom: left to the editor")
    missing = [k for k in TRANSFORM_KEYS if (props or {}).get(k) is None]
    if missing:
        return dict(r, status="unknown: " + ("item not read" if props is None else f"no {', '.join(missing)}"))
    item = {k: float(props[k]) for k in TRANSFORM_KEYS}
    az = float((p["angle"].get("zoom") or (1.0, 1.0))[0])
    tr = compose(p["angle"], item, stab_zoom, frame)
    zx, zy = item["ZoomX"] * az, item["ZoomY"] * az
    if all(abs(a - b) < 1e-4 for a, b in ((zx, 1), (zy, 1), (tr["RotationAngle"], 0), (tr["Pan"], 0), (tr["Tilt"], 0))):
        return None
    tighter = max(tr["ZoomX"] / zx, tr["ZoomY"] / zy) * stab_zoom
    return dict(r, status="ok", editor_zoom=round(zx, 4), editor_zoom_y=round(zy, 4), pan=tr["Pan"], tilt=tr["Tilt"],
                rotation=tr["RotationAngle"],
                cover_zoom=round(cover_zoom(tr["Pan"], tr["Tilt"], *frame, rotation=tr["RotationAngle"]), 4),
                placed_zoom=round(tr["ZoomX"], 4), tighter_pct=round(100 * (tighter - 1), 1))


def table(rows: list[dict], plain: int, stab_zoom: float, ask: float) -> str:
    out = [f"Framing after stabilising, at an expected stabiliser zoom of {stab_zoom:g}:", "",
           "| cut | record | editor zoom | pan | tilt | rotation | cover zoom | placed zoom | tighter than framed | |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "ok":
            out.append(f"| {r['name']} | {r['record_start']} | | | | | | | | {r['status']} |")
            continue
        z = f"{r['editor_zoom']:.3f}" + (f" x {r['editor_zoom_y']:.3f}" if r["editor_zoom_y"] != r["editor_zoom"] else "")
        out.append(f"| {r['name']} | {r['record_start']} | {z} | {r['pan']:g} | {r['tilt']:g} | {r['rotation']:g} | "
                   f"{r['cover_zoom']:.3f} | {r['placed_zoom']:.3f} | {r['tighter_pct']:.1f}% | "
                   f"{'editor to choose' if r['tighter_pct'] > ask else ''} |")
    out += ["", f"{plain} other cuts have no zoom, pan, tilt or rotation: they carry the stabiliser's crop alone "
                f"({100 * (stab_zoom - 1):.0f}%)."]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="gigsteady resolve cover", description=__doc__.split("\n\n")[0])
    ap.add_argument("shots", type=Path)
    ap.add_argument("props", type=Path, help="scripts/resolve_item_props.py output for these shots")
    ap.add_argument("--stab-zoom", type=float, default=STAB_ZOOM)
    ap.add_argument("--ask", type=float, default=ASK_PCT, help="percent tighter above which the editor chooses")
    ap.add_argument("--timeline", default="3840x2160", help="timeline resolution pan and tilt are in")
    a = ap.parse_args(argv)
    props = json.loads(a.props.read_text())
    frame = tuple(int(x) for x in a.timeline.lower().split("x"))
    cuts = placements(json.loads(a.shots.read_text()))
    every = [row(p, props.get(p["key"]), a.stab_zoom, frame) for p in cuts]
    rows = [r for r in every if r]
    print(table(rows, len(every) - len(rows), a.stab_zoom, a.ask))
    out = Path(f"{a.shots.with_suffix('')}.cover.json")
    out.write_text(json.dumps({"stab_zoom": a.stab_zoom, "ask_pct": a.ask, "timeline": frame, "cuts": rows}, indent=1))
    unknown = [r["name"] for r in rows if r["status"].startswith("unknown")]
    over = [r["name"] for r in rows if r["status"] == "ok" and r["tighter_pct"] > a.ask]
    print(f"COVER {len(every)} cuts, {len(over)} over {a.ask:g}%, {len(unknown)} unknown; {out}", file=sys.stderr)
    return 1 if unknown else 0
