"""Shot list for `gigsteady batch` from a live cut list, with the multicam angle table from an FCPXML export.

`scripts/shots_from_fcpxml.py` needs a current FCPXML of the cut. After the editor has worked on the timeline, the
current cut comes from a cut list read through the API (one row per main-track item: record_in, record_out exclusive,
name, angle, multicam_frame, zoom_x, dynamic_zoom), and the FCPXML may be older. This joins the two:

- **Multicam items**: the source file and frame come from the multicam clip's angle table in the FCPXML, at the
  item's multicam frame (the API's left offset, counted from the multicam clip's start). The table is the same in any
  export of the timeline, so an older one maps a changed cut correctly. As a check, every item the FCPXML still
  shows unchanged (same record range and angle) must give the same multicam frame both ways: the per-angle offset
  between the cut list and the FCPXML is reported and must be 0. An angle with no such item is unchecked, and stops
  the run unless allowed.
- **Render in Place items** (named "... Render NN.mov"): the item plays the RiP file, not the multicam, so the source
  is that file: frames [handle, handle + item length), where handle = (file frames - item frames) / 2. The file is
  found by its item name in the given folders, or from an explicit {record_in: path} map. Its frame count must allow
  equal handles, and a start timecode in the file must be the item's record_in less the handle. The shot is "kind":
  "rip"; the placer then takes the DI-interpretation route for it.

Through-edits follow rule (a) in gigsteady.edits, as in shots_from_fcpxml.py.

Item range: a cut list clipped to the song's In/Out gives the first and last items a clipped record_in/record_out
and carries the whole item as item_start/item_end. A shot covers the whole item (its record range and source frames),
so the last overlay reaches the end of its V1 item and the placer finds that item; the multicam frame, given at
record_in, is moved back to item_start. When no single source file covers an item past the song's Out, the shot stops at
the Out, and the placer matches the item by its start.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .edits import Item, apply_through_edits
from .resolve.fcpxml import Project
from .resolve.names import angle_of, is_rip, tag

DEFAULT_ANGLES = ("Static Desk", "Photo Pit")


def ffprobe_frames(path: str) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0])


def ffprobe_timecode(path: str) -> str | None:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=timecode:stream_tags=timecode",
                          "-of", "json", path], capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    for s in d.get("streams", []) + [d.get("format", {})]:
        tc = (s.get("tags") or {}).get("timecode")
        if tc:
            return tc
    return None


def tc_frames(tc: str, fps: int) -> int:
    if ";" in tc:
        raise ValueError(f"drop-frame timecode {tc}: not handled")
    h, m, s, f = (int(x) for x in tc.split(":"))
    return ((h * 60 + m) * 60 + s) * fps + f


@dataclass
class Result:
    shots: list[dict]
    items: list[Item]
    decisions: list[dict]
    report: dict
    problems: list[str] = field(default_factory=list)


def _multicam(P: Project, item_name: str) -> tuple[str, dict]:
    """The multicam clip an item plays: by the name before " - ", else the only one in the export."""
    clip = item_name.rsplit(" - ", 1)[0] if " - " in item_name else None
    hits = [(k, m) for k, m in P.multicams.items() if m["name"] == clip]
    if not hits and len(P.multicams) == 1:
        hits = list(P.multicams.items())
    if len(hits) != 1:
        raise ValueError(f"{item_name!r}: {len(hits)} multicam clips in the FCPXML match (by name {clip!r})")
    return hits[0]


def angle_source(P: Project, mc: dict, angle: str, mt: int, n: int) -> tuple[str, int, dict]:
    """(file, source frame, angle transform) of frames [mt, mt + n) of an angle, in multicam frames. One segment must
    cover the whole range."""
    angs = [a for a in mc["angles"].values() if a["name"] == angle]
    if len(angs) != 1:
        raise ValueError(f"angle {angle!r}: {len(angs)} angles of that name in multicam {mc['name']!r}")
    for s in angs[0]["segments"]:
        o, d = P.frames(s["offset"]), P.frames(s["duration"])
        if o <= mt < o + d:
            if mt + n > o + d:
                raise ValueError(f"{angle} multicam {mt}+{n}: the segment ends at {o + d}; no single file covers it")
            return s["asset"]["path"], P.frames(s["start"] - s["asset"]["start"]) + mt - o, s["transform"]
    raise ValueError(f"{angle} multicam frame {mt}: a gap in the angle")


def _covered(P: Project, name: str, ang: str, r: dict, a: int, b: int) -> bool:
    """Does one source file cover an item's whole range [a, b)?"""
    try:
        angle_source(P, _multicam(P, name)[1], ang, int(r["multicam_frame"]) - (int(r["record_in"]) - a), b - a)
    except (KeyError, ValueError):
        return False
    return True


def fcpxml_multicam_frame(P: Project, record_in: int, record_out: int) -> tuple[str, int] | None:
    """(angle, multicam frame) of the FCPXML's main-lane item with exactly this record range, or None."""
    for it in P.items:
        if it["lane"] != 0:
            continue
        a = P.frames(it["offset"])
        if (a, a + P.frames(it["duration"])) != (record_in, record_out):
            continue
        mc = P.multicams[it["ref"]]
        return mc["angles"][it["angle"]]["name"], P.frames(it["start"] - mc["tc_start"])
    return None


def find_rip_file(name: str, dirs: list[Path]) -> Path:
    fname = name if Path(name).suffix else f"{name}.mov"
    hits = [d / fname for d in dirs if (d / fname).is_file()]
    if len(hits) != 1:
        raise ValueError(f"RiP file {fname!r}: {'not found' if not hits else 'in several folders'} "
                         f"({', '.join(map(str, hits or dirs))})")
    return hits[0]


def build(cut_list: dict, P: Project, angles=DEFAULT_ANGLES, rip_dirs=(), rip_files: dict | None = None,
          policy: str = "neither", allow_unchecked: bool = False, frame_count=ffprobe_frames,
          timecode=ffprobe_timecode) -> Result:
    """The shot list. Problems (offset mismatches, unchecked angles, RiP files that don't fit) are collected, not
    raised, so the report names all of them; the caller refuses to write shots when there are any."""
    fps = round(float(cut_list.get("fps") or P.fps))     # nominal rate; drop-frame timecodes are refused
    rip_dirs = [Path(d) for d in rip_dirs]
    rip_files = {int(k): v for k, v in (rip_files or {}).items()}
    shots, every, problems, unmapped = [], [], [], []
    checks: dict[str, dict] = {}
    rows = [r for r in cut_list["items"] if str(r.get("track", "V1")) in ("V1", "1")]
    for r in sorted(rows, key=lambda r: r["record_in"]):
        name = r.get("name") or ""
        rip = is_rip(name) or is_rip(r.get("angle") or "")
        ang = angle_of(r.get("angle") or name) if r.get("angle") else angle_of(name)
        a, b = int(r.get("item_start", r["record_in"])), int(r.get("item_end", r["record_out"]))
        full_b = b
        if b > int(r["record_out"]) and not rip and not _covered(P, name, ang, r, a, b):
            b = int(r["record_out"])
        n = b - a
        zoom = float(r.get("zoom_x") or 1.0)
        base = {"name": f"{tag(ang)}_rec{a}", "record_start": a, "record_end": b, "track": 1,
                "item_id": r.get("id"), "angle": ang, "zoom_x": zoom,
                "item_transform": {"zoom": [zoom, zoom]} if zoom != 1.0 else {}}
        if b != full_b:
            base["item_end"] = full_b       # the timeline item runs on past the shot
        src = src_in = None
        selected = ang in angles
        try:
            if rip:
                ri = int(r["record_in"])          # --rip-files is keyed by record_in (clipped or not)
                f = Path(rip_files[ri]) if ri in rip_files else Path(rip_files[a]) if a in rip_files else \
                    find_rip_file(name, rip_dirs)
                got = frame_count(str(f))
                extra = got - n
                if extra < 0 or extra % 2:
                    raise ValueError(f"RiP file {f.name} has {got} frames for a {n}-frame item: not equal handles")
                h = extra // 2
                tc = timecode(str(f))
                if tc is not None and tc_frames(tc, fps) != a - h:
                    raise ValueError(f"RiP file {f.name} starts at {tc}, the item at {a} less a {h}-frame handle")
                src, src_in = str(f), h
                shot = {**base, "src": src, "in": h, "out": h + n, "kind": "rip", "rip_name": name,
                        "rip_handle": h, "angle_transform": {}}
            else:
                _, mc = _multicam(P, name)
                mt = int(r["multicam_frame"]) - (int(r["record_in"]) - a)   # given at record_in
                src, src_in, tr = angle_source(P, mc, ang, mt, n)
                shot = {**base, "src": src, "in": src_in, "out": src_in + n, "kind": "multicam",
                        "angle_transform": tr}
                c = checks.setdefault(ang, {"checked": 0, "offsets": {}, "changed_since_export": []})
                fx = fcpxml_multicam_frame(P, a, full_b)
                if not selected:
                    pass        # seen for through-edits only; its offset doesn't gate the run
                elif fx and fx[0] == ang:
                    c["checked"] += 1
                    off = mt - fx[1]
                    c["offsets"][str(off)] = c["offsets"].get(str(off), 0) + 1
                    if off:
                        problems.append(f"{ang} at {a}: cut-list multicam frame {mt}, FCPXML {fx[1]} (offset {off})")
                else:
                    c["changed_since_export"].append(a)
        except (KeyError, ValueError) as e:
            if selected:
                problems.append(f"item at {a} ({name}): {e}")
                continue
            # an angle not stabilised: only needed for through-edit detection, so an unmapped one is noted
            unmapped.append(f"{a} ({name}): {e}")
            src = src_in = None
        every.append(Item(record_start=a, record_end=b, angle=ang, src=src, src_in=src_in,
                          dynamic_zoom=bool(r.get("dynamic_zoom")), name=name))
        if selected:
            if r.get("dynamic_zoom"):
                shot["dynamic_zoom"] = True
            shots.append(shot)
    for ang in sorted({s["angle"] for s in shots if s["kind"] == "multicam"}):
        if not checks.get(ang, {}).get("checked"):
            msg = f"{ang}: no item the FCPXML still shows unchanged, so its multicam offset is unchecked"
            (problems.append(msg) if not allow_unchecked else checks.setdefault(ang, {}).update(warning=msg))
    shots, decisions = apply_through_edits(shots, every, policy)
    report = {"items": len(rows), "shots": len(shots), "rip_shots": sum(s.get("kind") == "rip" for s in shots),
              "angles": list(angles), "offset_checks": checks, "unmapped_other_angles": unmapped,
              "problems": problems}
    return Result(shots, every, decisions, report, problems)


def write(res: Result, out: Path) -> None:
    """shots.json, plus <stem>.items.json (every main-track item, for scripts/manifest.py --items),
    <stem>.through_edits.json and <stem>.report.json, as shots_from_fcpxml.py writes."""
    stem = out.with_suffix("")
    Path(f"{stem}.report.json").write_text(json.dumps(res.report, indent=1))
    if res.problems:
        return
    out.write_text(json.dumps(res.shots, indent=1))
    Path(f"{stem}.items.json").write_text(json.dumps([{"record_start": i.record_start, "record_end": i.record_end,
                                                       "angle": i.angle, "src": i.src, "in": i.src_in,
                                                       "dynamic_zoom": i.dynamic_zoom, "name": i.name}
                                                      for i in res.items], indent=1))
    Path(f"{stem}.through_edits.json").write_text(json.dumps(res.decisions, indent=1))


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="gigsteady shots", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cut_list", type=Path, help="live cut list JSON (items with record_in/out, name, multicam_frame)")
    ap.add_argument("fcpxml", type=Path, help="an FCPXML export of the same timeline (any date): the angle table")
    ap.add_argument("out", type=Path, help="shots.json to write")
    ap.add_argument("--angles", nargs="+", default=list(DEFAULT_ANGLES))
    ap.add_argument("--rip-dir", type=Path, action="append", default=[], help="folder holding Render in Place files")
    ap.add_argument("--rip-files", type=Path, help="JSON {record_in: path} for RiP files named otherwise")
    ap.add_argument("--through-edits", choices=["neither", "render-all"], default="neither")
    ap.add_argument("--allow-unchecked", action="store_true",
                    help="map an angle no unchanged FCPXML item can check (report it instead of stopping)")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite a shot list")
    res = build(json.loads(a.cut_list.read_text()), Project(str(a.fcpxml)), a.angles, a.rip_dir,
                json.loads(a.rip_files.read_text()) if a.rip_files else None, a.through_edits, a.allow_unchecked)
    write(res, a.out)
    offs = {k: v.get("offsets") for k, v in res.report["offset_checks"].items()}
    if res.problems:
        print(f"STOPPED: {len(res.problems)} problem(s); nothing written but {a.out.with_suffix('')}.report.json")
        for p in res.problems:
            print("  ", p)
        return 1
    print(f"{len(res.shots)} shots ({res.report['rip_shots']} from RiP files) -> {a.out}; multicam offsets vs FCPXML "
          f"{offs}; through-edits: " + (", ".join(f"{d['chain'][0][0]} {d['action']}" for d in res.decisions) or "none"))
    return 0
