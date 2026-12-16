"""Place a finished job's outputs on a Resolve timeline, in one of two modes, and undo it.

- **Duplicate** (Placer): on a DUPLICATE of a cut timeline, with a new V2 for the overlays; the original timeline is
  never changed. undo() deletes the duplicate and the bin, so it can never remove anyone else's media.
- **Existing track** (TrackPlacer): on an existing, unlocked video track of the CURRENT timeline, found by name, with
  no duplicate, so the timeline's unique id (which other work may guard on) stays. The caller names the timeline's
  unique id and the run refuses on any other; it refuses a missing or locked track, track 1, and a track with
  anything already in an overlay's span. undo_track() deletes exactly the items it created (by unique id) from that
  track and puts back the zooms its crop matches changed. A before/after snapshot of the whole timeline is diffed and
  written to the job; any change outside the target track, other than the crop matches' V1 zooms, stops the run.

Both modes run the same per-shot steps (Placement.place_shot, Placement.crop_match): append with an exclusive
endFrame, colour group, the grade (copy_grade: CopyGrades, then SetCDL from the original's GetCDL on every node,
every node read back), the composed
transform, then the crop matches. Each step is one change, read back before the next; the first mismatch stops the
run (raise Mismatch). Everything created is recorded in the job's state file as it is made.

Resolve 21.1 facts relied on: AddTrack only adds at the top; AppendToTimeline's endFrame is exclusive and it places
on the current timeline; AddTrack/ImportMedia/AppendToTimeline can clear In/Out and move the playhead (saved and
restored); GetIsTrackEnabled/GetIsTrackLocked read False on a timeline that isn't the current one (read them while it
is); CopyGrades returns without carrying a node's CDL (9 of 9 graded overlays on Immigrant Song, the third release in
a row), so the CDL is always set with TimelineItem.SetCDL from the original's GetCDL and read back.

Two kinds of original need more than CopyGrades (grade_route):
- **A multicam original with more than one node.** CopyGrades from a multicam item carried nothing on Resolve 21.2.1
  (0 of 16). When its nodes after the first are all disabled, the picture is node 1, so node 1's LUT and CDL are set
  and compared ("node1"). When one of them is enabled (an OFX or a second corrector), its grade comes over as a DRX:
  a gallery still grabbed on the Color page with the playhead inside the original (before the overlay covers it),
  exported as .drx, applied with NodeGraph.ApplyGradeFromDRX, and read back node by node (LUT, tools, enable, CDL).
  GrabStill returned None until the playhead had settled, so each try waits `settle` seconds first.
- **A Render in Place original** (shot "kind": "rip"): the overlay must be interpreted like the RiP file, which the API
  can't set, so the placer places the <stem>_DI.mov clip the DI route made (gigsteady.resolve.rip_di), after reading
  its interpretation back against the RiP clip's.
"""
from __future__ import annotations

import datetime as dt
import json
import tempfile
import time
from pathlib import Path

from ..edits import matched_zoom, overlay_zoom
from .names import shows_angle

TRANSFORM_KEYS = ("ZoomX", "ZoomY", "RotationAngle", "Pan", "Tilt")


class Mismatch(RuntimeError):
    pass


def check(cond: bool, what: str) -> None:
    if not cond:
        raise Mismatch(what)


def find_timeline(project, name: str):
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t.GetName() == name:
            return t
    return None


def find_timeline_by_id(project, uid: str):
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t.GetUniqueId() == uid:
            return t
    return None


def snapshot(tl) -> dict:
    """Every video item's (track, start, end, name) for comparing a duplicate with its master."""
    return {t: [(it.GetStart(), it.GetEnd(), it.GetName()) for it in (tl.GetItemListInTrack("video", t) or [])]
            for t in range(1, tl.GetTrackCount("video") + 1)}


def compose(angle: dict, item: dict, stab_zoom: float = 1.0, frame: tuple[int, int] = (3840, 2160)) -> dict:
    """Angle transform (inside the multicam) then the item's own: zoom multiplies, rotation adds, pan/tilt are the
    item's (applied last, in timeline pixels). The stabiliser's crop is already baked into the output, so the
    overlay's zoom is the editor's over the stab zoom, and never under what covers the frame at the item's pan/tilt
    (gigsteady.edits.overlay_zoom; on one song the editor's zoom alone made the six zoomed overlays ~10% tighter, and
    editor/stab alone left black bands on four overlays with large pans)."""
    az = (angle.get("zoom") or (1.0, 1.0))[0]
    pan, tilt = item.get("Pan", 0.0), item.get("Tilt", 0.0)
    rot = item.get("RotationAngle", 0.0) + angle.get("rotation", 0.0)
    zx, zy = (overlay_zoom(item.get(k, 1.0) * az, stab_zoom, pan, tilt, *frame, rotation=rot) for k in ("ZoomX", "ZoomY"))
    return {"ZoomX": round(zx, 6), "ZoomY": round(zy, 6), "RotationAngle": round(rot, 6), "Pan": pan, "Tilt": tilt}


def manifest_problem(rows) -> str | None:
    """Why a manifest.json can't be placed, or None. scripts/manifest.py writes a list of rows with a status; rows to
    place ("ok", "editor") carry place_start. A "missing" row (no output yet) stops the run by name."""
    if not isinstance(rows, list) or any(not isinstance(m, dict) or "status" not in m for m in rows):
        return "not scripts/manifest.py output (a list of rows with a status); run scripts/manifest.py <job> first"
    bad = [m.get("name") for m in rows if m["status"] in ("ok", "editor") and "place_start" not in m]
    if bad:
        return f"rows without place_start: {bad}; run scripts/manifest.py <job> again"
    missing = [m.get("name") for m in rows if m["status"] == "missing"]
    if missing:
        return f"outputs missing for {missing}: render them, or drop them from shots.json, then rerun scripts/manifest.py"
    return None


def cover_extra(placed_zoom: float, editor_zoom: float, stab_zoom: float) -> float:
    """How much tighter than the editor's framing an overlay ends up because its zoom had to cover the pan/tilt
    (1.0 = none). The stabilised output has no picture outside its crop, so a large pan costs framing."""
    return placed_zoom / max(editor_zoom / stab_zoom, 1.0)


def group_for(original_group: str | None, angle: str, groups: list[str]) -> tuple[str | None, str]:
    """The colour group an overlay joins: its original's, else (multicam items report none) the group named after
    its angle. Returns (name or None, how it was chosen)."""
    if original_group:
        return original_group, "original"
    if angle in groups:
        return angle, "angle name"
    return None, "none"


def _cdl_key(c) -> tuple | None:
    """A node's CDL as numbers, so "1 1 1" and "1.000000 1.000000 1.000000" compare equal. None for a node with no
    CDL (GetCDL returning None or {})."""
    if not c:
        return None
    out = []
    for k in ("Slope", "Offset", "Power", "Saturation"):
        v = c.get(k)
        if v is None:
            out.append(None)
            continue
        try:
            out.append(tuple(round(float(x), 6) for x in str(v).split()))
        except ValueError:
            out.append(str(v))
    return tuple(out)


_IDENTITY_KEY = ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0,))


def has_cdl(c) -> bool:
    """A node CDL worth setting: present and not identity. GetCDL on an empty node returns a truthy identity dict, and
    SetCDL of that identity adds a "Saturation, Hue & Lum Mix" tool the original doesn't have, so check_tools then
    stops the run (Uptown Funk, 2026-12-06: all five overlays over ungraded V1 cuts)."""
    return _cdl_key(c) not in (None, _IDENTITY_KEY)


def cdl_diff(orig, new, nodes: int) -> list[int]:
    """Nodes (1-based) whose CDL differs between orig and new."""
    key = lambda c: _cdl_key(c) if has_cdl(c) else None     # noqa: E731  identity and no CDL compare equal
    return [i for i in range(1, nodes + 1) if key(orig.GetCDL(i)) != key(new.GetCDL(i))]


def cdl_matches(orig, new, nodes: int) -> bool:
    """CopyGrades read-back for CDL grades (LUT paths alone don't show a CDL): every node's GetCDL equal. True when
    the API has no GetCDL (older Resolve)."""
    if not callable(getattr(orig, "GetCDL", None)):
        return True
    return not cdl_diff(orig, new, nodes)


def cdl_args(node: int, c: dict) -> dict:
    """SetCDL's argument from a GetCDL result: every value a string, NodeIndex included."""
    return {"NodeIndex": str(node), "Slope": str(c["Slope"]), "Offset": str(c["Offset"]), "Power": str(c["Power"]),
            "Saturation": str(c["Saturation"])}


def lut_diff(og, ng, n: int) -> list[int]:
    """Nodes 1..n whose LUT path differs (None and "" are the same: no LUT)."""
    return [i for i in range(1, n + 1) if (og.GetLUT(i) or "") != (ng.GetLUT(i) or "")]


def tools_diff(og, ng, n: int) -> list[int]:
    """Nodes 1..n whose tools differ, ignoring order, where both graphs can say (NodeGraph.GetToolsInNode, Resolve
    21.2+). Same comparison as bottb's place_main.py grade()."""
    a, b = getattr(og, "GetToolsInNode", None), getattr(ng, "GetToolsInNode", None)
    if not (callable(a) and callable(b)):
        return []
    names = lambda t: sorted(map(str, t.values() if isinstance(t, dict) else (t or [])))   # a dict: its tool names
    return [i for i in range(1, n + 1) if names(a(i)) != names(b(i))]


def copy_grade(orig, new, name: str, log=print, only_node1: bool = False) -> tuple[str, str]:
    """The original's grade onto the overlay: CopyGrades for the node structure, LUTs and everything a CDL doesn't
    hold, then SetCDL from the original's GetCDL on every node that has one, whatever CopyGrades did, then every
    compared node's CDL read back. CopyGrades dropped the CDL on 9 of 9 graded overlays on Immigrant Song, after
    6 of 6 on Drops of Jupiter and Dumb Things, so the CDL is always set rather than repaired after a failure.
    There is no CDL-only route that skips CopyGrades (Dean, 2026-12-06): a node's Primaries hold more than its CDL
    (contrast, temperature, ...), which only CopyGrades carries. Same rule and order as bottb's place_main.py grade().

    CopyGrades returning False stops the run, except on the node1 route; SetCDL is accepted unless it returns False.
    Node count and LUTs are read back after CopyGrades, CDLs after SetCDL, and last (where readable) each node's tools,
    ignoring order; a LUT that didn't come over is set from the original's GetLUT
    (NodeGraph.SetLUT) and read back. The run stops (Mismatch) on any read-back that still differs. Returns (lut_how,
    cdl_how): lut_how "CopyGrades" or "SetLUT fallback"; cdl_how "SetCDL" (set and read back), "none" (the original
    has no CDL; read-back only) or "unchecked (no GetCDL)".

    ``only_node1``: the original's later nodes are all disabled, so only node 1 shows; the node count isn't compared
    and only node 1's LUT and CDL are (grade_route "node1").
    """
    has_cdl_api = callable(getattr(orig, "GetCDL", None))
    ok = orig.CopyGrades([new])
    og, ng = orig.GetNodeGraph(), new.GetNodeGraph()
    if ok is False:
        # the node1 route already expects CopyGrades from a multicam original to carry nothing, and sets node 1 itself
        check(only_node1, f"{name}: CopyGrades returned False")
        log(f"{name}: CopyGrades returned False (multicam original); node 1 is set and read back below")
    if only_node1:
        n = 1
        check(ng.GetNumNodes() >= 1, f"{name}: the overlay has no node to set")
        if callable(getattr(ng, "GetNodeEnabled", None)):     # later nodes, if CopyGrades brought any, must be off
            on = [i for i in range(2, ng.GetNumNodes() + 1) if ng.GetNodeEnabled(i)]
            check(not on, f"{name}: the original shows node 1 only, the overlay has nodes {on} enabled")
    else:
        n = og.GetNumNodes()
        check(n == ng.GetNumNodes(), f"{name}: grade read-back: {ng.GetNumNodes()} nodes, the original has {n}")
    lut_how = "CopyGrades"
    bad = lut_diff(og, ng, n)
    if bad:
        check(callable(getattr(ng, "SetLUT", None)),
              f"{name}: CopyGrades left the LUT different on nodes {bad} and this Resolve has no NodeGraph.SetLUT")
        log(f"{name}: CopyGrades didn't carry the LUT on nodes {bad}; setting it from the original")
        for i in bad:
            ng.SetLUT(i, og.GetLUT(i) or "")
        ng = new.GetNodeGraph()
        still = lut_diff(og, ng, n)
        check(not still, f"{name}: LUT read-back after the SetLUT fallback differs on nodes {still}: "
                         f"{[og.GetLUT(i) for i in still]} vs {[ng.GetLUT(i) for i in still]}")
        lut_how = "SetLUT fallback"
    if not has_cdl_api:
        check_tools(og, new, n, name, only_node1, "after CopyGrades")
        return lut_how, "unchecked (no GetCDL)"
    cdls = {i: orig.GetCDL(i) for i in range(1, n + 1)}
    if any(has_cdl(c) for c in cdls.values()):
        check(callable(getattr(new, "SetCDL", None)), f"{name}: this Resolve has GetCDL but no SetCDL on the overlay")
    for i, c in cdls.items():
        if has_cdl(c):     # no CDL, or identity, on the original: nothing to set (a CDL on the new one is a mismatch)
            check(new.SetCDL(cdl_args(i, c)) is not False, f"{name}: SetCDL on node {i} returned False")
    still = cdl_diff(orig, new, n)
    check(not still, f"{name}: CDL read-back differs on nodes {still}: "
                     f"{[orig.GetCDL(i) for i in still]} vs {[new.GetCDL(i) for i in still]}")
    check_tools(og, new, n, name, only_node1, "after CopyGrades and SetCDL")
    return lut_how, "SetCDL" if any(has_cdl(c) for c in cdls.values()) else "none"


def check_tools(og, new, n: int, name: str, only_node1: bool, when: str) -> None:
    """What CopyGrades is there for: the tools a CDL doesn't hold (Primaries' contrast, temperature, ...). Compared
    after SetCDL, because a CDL CopyGrades dropped (the 9-of-9 case SetCDL repairs) can also be missing from
    GetToolsInNode until it is set again; order isn't compared. Skipped on the node1 route, where only node 1 shows."""
    if only_node1:
        return
    ng = new.GetNodeGraph()
    bad = tools_diff(og, ng, n)
    check(not bad, f"{name}: the node tools differ from the original's on nodes {bad} {when}: "
                   f"{[og.GetToolsInNode(i) for i in bad]} vs {[ng.GetToolsInNode(i) for i in bad]}")


def is_multicam(item) -> bool:
    f = getattr(item, "GetMediaPoolItem", None)
    mpi = f() if callable(f) else None
    return bool(mpi) and mpi.GetClipProperty("Type") == "Multicam"


def grade_route(orig) -> str:
    """How an overlay gets its original's grade: "copy" (CopyGrades with read-back and fallbacks), "node1" (a
    multicam original whose later nodes are all disabled) or "drx" (a multicam original with a later node enabled).
    Without NodeGraph.GetNodeEnabled (before 21.2) node enables can't be read, so it stays "copy"."""
    og = orig.GetNodeGraph()
    n = og.GetNumNodes() if og else 0
    if n <= 1 or not is_multicam(orig) or not callable(getattr(og, "GetNodeEnabled", None)):
        return "copy"
    return "drx" if any(og.GetNodeEnabled(i) for i in range(2, n + 1)) else "node1"


def node_signature(g) -> list:
    """Per node: LUT, tools, enable (what a DRX must carry)."""
    tools = getattr(g, "GetToolsInNode", None)
    return [(g.GetLUT(i) or "", tools(i) if callable(tools) else None, g.GetNodeEnabled(i))
            for i in range(1, g.GetNumNodes() + 1)]


def frames_tc(frame: int, fps: int) -> str:
    return f"{frame // (3600 * fps):02}:{frame // (60 * fps) % 60:02}:{frame // fps % 60:02}:{frame % fps:02}"


def timeline_fps(tl) -> int:
    v = float(tl.GetSetting("timelineFrameRate") or 0)
    check(v > 0 and v == int(v), f"timeline frame rate {v}: only whole-number rates are handled")
    return int(v)


def grab_drx(resolve, project, tl, orig, out_dir: Path, prefix: str, settle: float = 1.5, sleep=time.sleep,
             tries: int = 3) -> Path:
    """The original's grade as a .drx: Color page, playhead inside the original, a gallery still, exported, the still
    deleted, page and playhead put back. The playhead's current video item must be the original (nothing above it),
    or the still would carry another item's grade."""
    n = orig.GetEnd() - orig.GetStart()
    rec = orig.GetStart() + min(10, n // 2)
    page0, tc0 = resolve.GetCurrentPage(), tl.GetCurrentTimecode()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_dir = Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=out_dir))   # its own folder: a rerun can't collide
    still = album = cur = None
    try:
        check(resolve.OpenPage("color"), "could not open the Color page")
        tl.SetCurrentTimecode(frames_tc(rec, timeline_fps(tl)))
        for _ in range(tries):      # until the playhead has settled on the original and a still comes back
            sleep(settle)
            cur = tl.GetCurrentVideoItem()
            if cur is None or cur.GetUniqueId() != orig.GetUniqueId():
                continue
            still = tl.GrabStill()
            if still:
                break
        check(cur is not None and cur.GetUniqueId() == orig.GetUniqueId(),
              f"{prefix}: after {tries} tries the item under the playhead at {rec} is {cur and cur.GetName()!r}, "
              "not the original (an item on a track above it?)")
        check(still is not None, f"{prefix}: GrabStill returned None {tries} times")
        album = project.GetGallery().GetCurrentStillAlbum()
        ok = album.ExportStills([still], str(out_dir), prefix, "drx")
        new = sorted(out_dir.glob("*.drx"))
        check(len(new) == 1, f"{prefix}: ExportStills returned {ok}, wrote {len(new)} .drx files")
        return new[0]
    finally:
        if still is not None:
            (album or project.GetGallery().GetCurrentStillAlbum()).DeleteStills([still])
        resolve.OpenPage(page0)
        tl.SetCurrentTimecode(tc0)


def apply_drx(orig, new, path: Path, name: str) -> str:
    """ApplyGradeFromDRX on the overlay, then read back every node (LUT, tools, enable) and CDL against the original."""
    ok = new.GetNodeGraph().ApplyGradeFromDRX(str(path), 0)
    og, ng = orig.GetNodeGraph(), new.GetNodeGraph()
    a, b = node_signature(og), node_signature(ng)
    check(a == b, f"{name}: DRX read-back differs (ApplyGradeFromDRX returned {ok}): original {a}, overlay {b}")
    if callable(getattr(orig, "GetCDL", None)):
        bad = cdl_diff(orig, new, og.GetNumNodes())
        check(not bad, f"{name}: DRX read-back: CDL differs on nodes {bad}")
    return "ApplyGradeFromDRX"


def song_out(view: dict | None, start_frame: int, timeline_id: str | None = None) -> int | None:
    """The song's Out as an exclusive record frame, from a saved view's video Mark Out (frames counted from the
    timeline's start, inclusive), or None when no Out is marked. Read from the view saved before placing, because
    AppendToTimeline clears In/Out. timeline_id: use the view only when it was saved from that timeline (in duplicate
    mode the view is of whatever timeline was current, which may not be the master)."""
    if timeline_id is not None and (view or {}).get("timeline_id") != timeline_id:
        return None
    io = ((view or {}).get("inout") or {}).get("video") or {}
    return start_frame + int(io["out"]) + 1 if "out" in io else None


def find_original(v1: dict, m: dict, out: int | None):
    """(V1 item under an overlay row, note). The item with the row's record range; else, for a row that ends at or
    past the song's Out, the one item that starts with it and runs on past the row's end: a last cut whose range was
    clipped to the Out. The overlay then covers the item up to the row's end, and nothing after the Out is delivered.
    (None, None) when neither."""
    rs, re_ = m["record_start"], m["record_end"]
    it = v1.get((rs, re_))
    if it is not None:
        return it, None
    if out is not None and re_ >= out:
        hits = [(e, x) for (s, e), x in v1.items() if s == rs and e > re_]
        if len(hits) == 1:
            e, x = hits[0]
            return x, f"V1 item {rs}-{e} runs past the Out ({out}); overlay {rs}-{re_} covers it to {re_}"
    return None, None


def save_view(tl) -> dict:
    return {"timeline": tl.GetName(), "timeline_id": tl.GetUniqueId(), "playhead": tl.GetCurrentTimecode(),
            "inout": tl.GetMarkInOut()}


def restore_view(tl, view: dict, log=print) -> None:
    """Put back a timeline's In/Out and playhead (the caller makes tl current first)."""
    io = view["inout"].get("video", {})
    if "in" in io and "out" in io:
        tl.SetMarkInOut(io["in"], io["out"])
    elif tl.GetMarkInOut().get("video") and callable(getattr(tl, "ClearMarkInOut", None)):
        tl.ClearMarkInOut()
    tl.SetCurrentTimecode(view["playhead"])
    check(tl.GetCurrentTimecode() == view["playhead"], f"restore: playhead {tl.GetCurrentTimecode()}")
    check(tl.GetMarkInOut().get("video", {}) == io, f"restore: In/Out {tl.GetMarkInOut()}")
    log("restored", view["timeline"], view["playhead"], io)


class Placement:
    """What both modes share: the state file, and the per-shot steps."""
    STATE = "place_state.json"

    def __init__(self, resolve, job: Path, log=print):
        self.r, self.job, self.log = resolve, Path(job), log
        self.settle, self.sleep = 1.5, time.sleep       # GrabStill's wait for the playhead (DRX route)
        self.out_timeline = None    # unique id of the timeline whose Mark Out is the song's Out (set by run)
        self.p = resolve.GetProjectManager().GetCurrentProject()
        self.mp = self.p.GetMediaPool()
        self.state_p = self.job / self.STATE
        if self.state_p.exists():
            old = json.loads(self.state_p.read_text())
            check("undone" in old, f"{self.state_p} records a placement that hasn't been undone; refusing to place again")
            self.state_p.rename(self.state_p.with_name(
                f"{self.state_p.stem}.undone-{old['undone'][:19].replace(':', '')}.json"))
        self.state = {"project": self.p.GetName(), "created": {"items": []}, "placed": [], "skipped": [],
                      "crop_matched": [], "started": dt.datetime.now().isoformat()}

    def save(self) -> None:
        for k in ("copygrades", "cdl_fallbacks"):      # counts an earlier placer wrote, no longer kept up to date
            self.state.pop(k, None)
        self.state_p.write_text(json.dumps(self.state, indent=1))

    def guard(self) -> None:
        check(not self.p.IsRenderingInProgress(), "a render is in progress")

    def guard_write(self, tl) -> None:
        """Before a write: the same project, no render, `tl` still the current timeline (by unique id)."""
        p = self.r.GetProjectManager().GetCurrentProject()
        check(p is not None and p.GetName() == self.state["project"], f"project is {p and p.GetName()!r}, "
                                                                       f"placing in {self.state['project']!r}")
        check(not p.IsRenderingInProgress(), "a render is in progress")
        cur = p.GetCurrentTimeline()
        check(cur is not None and cur.GetUniqueId() == tl.GetUniqueId(),
              f"current timeline is {cur and cur.GetName()!r}, not {tl.GetName()!r}")

    def media(self, rows: list[dict]) -> tuple[list[str], dict]:
        """(outputs to import, {output: pool clip} already decided). Rows of kind "rip" place their _DI clip from
        the DI route (gigsteady.resolve.rip_di), read back against the RiP clip; they are never imported here."""
        from .rip_di import di_clips
        di = di_clips(self.mp, rows) if any(m.get("kind") == "rip" for m in rows) else {}
        return list(dict.fromkeys(m["output"] for m in rows if m["output"] not in di)), di

    def skip_editor_rows(self, manifest: list[dict]) -> list[dict]:
        """Record the through-edit parts left to the editor; return the rows to place (status ok)."""
        for m in manifest:
            if m["status"] == "editor":   # a through-edit part that can't be placed by script: the editor places it
                self.state["skipped"].append({"name": m["name"], "record_start": m["record_start"],
                                              "reason": f"through-edit part ({m.get('editor_why') or 'editor'}): place by hand"})
        return [m for m in manifest if m["status"] == "ok"]

    def place_shot(self, tl, track: int, m: dict, v1: dict, by_path: dict, frame: tuple[int, int],
                   skip_dynamic_zoom: bool = True) -> dict | None:
        """One overlay: append on `track` of the current timeline tl, colour group, grade (copy_grade), transform.
        Returns its placed record (also appended to the state), or None when skipped for Dynamic Zoom."""
        out = song_out(self.state.get("saved_view"), tl.GetStartFrame(), self.out_timeline or "")
        orig, at_out = find_original(v1, m, out)
        check(orig is not None and shows_angle(orig.GetName(), m["angle"]), f"{m['name']}: original not found on V1")
        if at_out:
            self.log(f"{m['name']}: {at_out}")
        props = orig.GetProperty() or {}
        # a merged through-edit assumed no part had Dynamic Zoom; one that has it now would leave a crop jump
        check(not (m.get("part_of") and props.get("DynamicZoomEnabled")),
              f"{m['name']}: through-edit part at {m['record_start']} has Dynamic Zoom; rebuild the shot list")
        if skip_dynamic_zoom and props.get("DynamicZoomEnabled"):
            self.state["skipped"].append({"name": m["name"], "reason": "dynamic zoom on the original"})
            self.save()
            self.log(m["name"], "skipped (dynamic zoom)")
            return None
        route = grade_route(orig)
        drx = None
        if route == "drx":      # grabbed before the overlay covers the original
            self.guard_write(tl)
            drx = grab_drx(self.r, self.p, tl, orig, self.job / "drx", m["name"], self.settle, self.sleep)
            self.log(f"{m['name']}: multicam original with an enabled node after node 1; grade grabbed as {drx.name}")
        self.guard_write(tl)
        new = self.mp.AppendToTimeline([{"mediaPoolItem": by_path[m["output"]], "startFrame": m["place_start"],
                                         "endFrame": m["place_end"], "recordFrame": m["record_start"],
                                         "trackIndex": track, "mediaType": 1}]) or []
        # every returned item is recorded before anything can stop the run, so an undo can always remove it
        self.state["created"]["items"].extend(x.GetUniqueId() for x in new)
        self.save()
        check(len(new) == 1, f"{m['name']}: append returned {len(new)} items")
        it = new[0]
        check((it.GetStart(), it.GetEnd(), it.GetLeftOffset()) == (m["record_start"], m["record_end"], m["place_start"]),
              f"{m['name']}: placed at {(it.GetStart(), it.GetEnd(), it.GetLeftOffset())}")
        og0 = orig.GetColorGroup()
        groups = {x.GetName(): x for x in (self.p.GetColorGroupsList() or [])}
        gname, how = group_for(og0.GetName() if og0 else None, m["angle"], list(groups))
        g = og0 or groups.get(gname)
        if how == "angle name":
            self.log(f"{m['name']}: original reports no colour group; joined group {gname!r} by angle name")
        if g is not None:
            it.AssignToColorGroup(g)
            check(it.GetColorGroup() is not None and it.GetColorGroup().GetName() == g.GetName(),
                  f"{m['name']}: colour group")
        if route == "drx":
            lut_how = cdl_how = apply_drx(orig, it, drx, m["name"])
        else:
            lut_how, cdl_how = copy_grade(orig, it, m["name"], self.log, only_node1=route == "node1")
        if cdl_how.startswith("unchecked") and not self.state.get("cdl_check_skipped"):
            self.state["cdl_check_skipped"] = True
            self.log("this Resolve has no TimelineItem.GetCDL: grade read-back compares LUTs only")
        ng = it.GetNodeGraph()
        angle = m.get("angle_transform") or {}
        stab = float(m.get("stab_zoom") or 1.0)
        tr = compose(angle, {k: props.get(k) for k in TRANSFORM_KEYS if props.get(k) is not None}, stab, frame)
        for k, v in tr.items():
            if abs((it.GetProperty(k) or 0) - v) > 1e-4:
                it.SetProperty(k, v)
                check(abs(it.GetProperty(k) - v) < 1e-3, f"{m['name']}: {k} read back {it.GetProperty(k)} != {v}")
        angle_zoom = (angle.get("zoom") or (1.0, 1.0))[0]
        extra = cover_extra(tr["ZoomX"], (props.get("ZoomX") or 1.0) * angle_zoom, stab)
        if extra > 1.001:
            self.log(f"{m['name']}: {100 * (extra - 1):.1f}% tighter from covering its rotation, pan and tilt "
                     "(on top of the stabiliser's crop)")
        rec = {"name": m["name"], "record_start": m["record_start"], "record_end": m["record_end"],
               "item": it.GetUniqueId(), "cover_extra": round(extra, 4), "group_by": how, "lut_how": lut_how, "cdl_how": cdl_how,
               "editor_zoom": props.get("ZoomX", 1.0), "stab_zoom": m.get("stab_zoom"), "angle_zoom": angle_zoom,
               "original": orig.GetUniqueId(), "original_end": orig.GetEnd(), "nodes": ng.GetNumNodes(), "grade_route": route,
               "drx": str(drx) if drx else None, "kind": m.get("kind", "multicam"),
               "lut": ng.GetLUT(1) if ng.GetNumNodes() else None, "group": g.GetName() if g else None, "transform": tr,
               "cdl": it.GetCDL(1) if callable(getattr(it, "GetCDL", None)) and ng.GetNumNodes() else None}
        self.state["placed"].append(rec)
        self.state["cdl_set"] = sum(x["cdl_how"] == "SetCDL" for x in self.state["placed"])
        self.state["lut_fallbacks"] = sum(x.get("lut_how") == "SetLUT fallback" for x in self.state["placed"])
        self.save()
        self.log(m["name"], "placed", tr, f"LUT by {lut_how}, CDL by {cdl_how}")
        return rec

    def crop_match(self, v1: dict, out: int | None = None) -> None:
        """Rule (b): an unstabilised item showing the same picture across a through-edit takes the overlay's crop,
        only beside an overlay placed in this run, never on a Dynamic Zoom item (logged for the editor). out: the song's
        Out (song_out), for a last item whose range was clipped to it."""
        cm_p = self.job / "crop_matches.json"
        placed = {(x["record_start"], x["record_end"]): x for x in self.state["placed"]}
        for c in json.loads(cm_p.read_text()) if cm_p.exists() else []:
            ov = placed.get((c["overlay_record_start"], c["overlay_record_end"]))
            rec = {**c}
            if ov is None:
                rec["result"] = "skipped: overlay not placed"
            elif c.get("dynamic_zoom"):
                rec["result"] = "editor: Dynamic Zoom item, match its crop by hand"
            else:
                it, _ = find_original(v1, c, out)
                check(it is not None and shows_angle(it.GetName(), c["angle"]), f"crop match {c['record_start']}: item not found")
                check(not it.GetProperty("DynamicZoomEnabled"), f"crop match {c['record_start']}: has Dynamic Zoom")
                was = {k: it.GetProperty(k) or 1.0 for k in ("ZoomX", "ZoomY")}
                want = matched_zoom(was["ZoomX"], ov["editor_zoom"] or 1.0, ov["transform"]["ZoomX"],
                                    float(ov["stab_zoom"] or 1.0), ov["angle_zoom"] or 1.0)
                if want is None:
                    rec["result"] = "unchanged: editor zooms differ, or already matching"
                else:
                    rec.update(result="matching", was=was, zoom=round(want, 6), item=it.GetUniqueId())
                    self.state["crop_matched"].append(rec)
                    self.save()      # recorded before the change, so an undo after a stop can put it back
                    for k in ("ZoomX", "ZoomY"):
                        it.SetProperty(k, round(want, 6))
                        check(abs(it.GetProperty(k) - want) < 1e-3, f"crop match {c['record_start']}: {k} {it.GetProperty(k)} != {want}")
                    rec["result"] = "matched"
                    self.save()
                    self.log(f"crop match {c['record_start']} beside {c['overlay']}: matched")
                    continue
            self.state["crop_matched"].append(rec)
            self.save()
            self.log(f"crop match {c['record_start']} beside {c['overlay']}: {rec['result']}")

    def summary(self) -> str:
        return (f"placed={len(self.state['placed'])} skipped={len(self.state['skipped'])} "
                f"cdl_set={self.state.get('cdl_set', 0)} "
                f"lut_fallback={self.state.get('lut_fallbacks', 0)}")


def frame_of(tl) -> tuple[int, int]:
    return int(tl.GetSetting("timelineResolutionWidth") or 3840), int(tl.GetSetting("timelineResolutionHeight") or 2160)


class Placer(Placement):
    """Duplicate mode: see the module docstring."""

    def __init__(self, resolve, job: Path, master_name: str, dup_name: str, log=print):
        super().__init__(resolve, job, log)
        self.master_name, self.dup_name = master_name, dup_name
        self.state.update(master=master_name, duplicate=dup_name)

    def run(self, manifest: list[dict], skip_dynamic_zoom: bool = True) -> dict:
        self.guard()
        master = find_timeline(self.p, self.master_name)
        check(master is not None, f"no timeline {self.master_name}")
        check(find_timeline(self.p, self.dup_name) is None, f"timeline {self.dup_name} already exists")
        cur = self.p.GetCurrentTimeline()
        self.state["saved_view"] = save_view(cur)
        self.out_timeline = master.GetUniqueId()   # the duplicate is a copy of it, so its Out holds
        before = snapshot(master)

        # 1. duplicate (make master current first so the duplicate is of it, as shown)
        if cur.GetName() != self.master_name:
            self.p.SetCurrentTimeline(master)
            check(self.p.GetCurrentTimeline().GetName() == self.master_name, "could not open master")
        # Track enable/lock states read as False on a timeline that isn't current (21.1), so read them now
        tracks = {t: {"enabled": master.GetIsTrackEnabled("video", t), "locked": master.GetIsTrackLocked("video", t),
                      "name": master.GetTrackName("video", t)} for t in range(1, master.GetTrackCount("video") + 1)}
        self.state["master_tracks"] = tracks
        master.DuplicateTimeline(self.dup_name)
        dup = find_timeline(self.p, self.dup_name)
        check(dup is not None, "duplicate not created")
        self.state["created"]["timeline"] = dup.GetUniqueId()
        self.save()
        check(snapshot(dup) == before, "duplicate's video items differ from master")
        self.log("duplicated ->", self.dup_name)

        # 2. make the duplicate current (AppendToTimeline works on the current timeline)
        self.p.SetCurrentTimeline(dup)
        check(self.p.GetCurrentTimeline().GetUniqueId() == dup.GetUniqueId(), "could not open the duplicate")

        # 3. new top track, then shift tracks 2..n up one so track 2 is free (titles first, from the top down)
        n = dup.GetTrackCount("video")
        dup.AddTrack("video")
        check(dup.GetTrackCount("video") == n + 1, "AddTrack did not add a video track")
        self.state["created"]["track_added"] = n + 1
        self.save()
        for t in range(n, 1, -1):
            items = dup.GetItemListInTrack("video", t) or []
            want = [(it.GetStart(), it.GetEnd(), it.GetName()) for it in items]
            check(not tracks[t]["locked"], f"track {t} is locked")
            if items:
                dup.MoveItems(items, {"trackIndex": t + 1}, False)
            got = [(it.GetStart(), it.GetEnd(), it.GetName()) for it in (dup.GetItemListInTrack("video", t + 1) or [])]
            check(got == want and not (dup.GetItemListInTrack("video", t) or []), f"moving track {t} -> {t + 1}")
            dup.SetTrackEnable("video", t + 1, tracks[t]["enabled"])
            check(dup.GetIsTrackEnabled("video", t + 1) == tracks[t]["enabled"], f"track {t + 1} enable")
            dup.SetTrackName("video", t + 1, tracks[t]["name"])
            check(dup.GetTrackName("video", t + 1) == tracks[t]["name"], f"track name {t + 1}")
            self.log(f"moved track {t} ({len(items)} items) -> {t + 1}")
        dup.SetTrackEnable("video", 2, True)
        check(dup.GetIsTrackEnabled("video", 2), "track 2 enable")
        dup.SetTrackName("video", 2, "gigsteady")
        check(dup.GetTrackName("video", 2) == "gigsteady", "track 2 name")
        exp = {1: before[1], 2: []}
        exp.update({t + 1: before[t] for t in range(2, n + 1)})
        check(snapshot(dup) == exp, "duplicate's tracks after the shift")
        want_en = {1: tracks[1]["enabled"], 2: True, **{t + 1: tracks[t]["enabled"] for t in range(2, n + 1)}}
        got_en = {t: dup.GetIsTrackEnabled("video", t) for t in want_en}
        check(got_en == want_en, f"duplicate's track enables {got_en} != {want_en}")

        # 4. bin + import
        root = self.mp.GetRootFolder()
        name = f"gigsteady {self.job.name}"
        check(not any(f.GetName() == name for f in root.GetSubFolderList()), f"bin {name} already exists")
        folder = self.mp.AddSubFolder(root, name)
        check(folder is not None and folder.GetName() == name, "bin not created")
        self.state["created"]["bin"] = folder.GetUniqueId()
        self.save()
        self.mp.SetCurrentFolder(folder)
        rows = self.skip_editor_rows(manifest)
        paths, di = self.media(rows)   # one output can serve several parts; rip rows use their _DI clips
        mpis = (self.mp.ImportMedia(paths) or []) if paths else []
        self.state["created"]["media"] = [x.GetUniqueId() for x in mpis]
        self.save()
        by_path = {x.GetClipProperty("File Path"): x for x in mpis}
        check(len(mpis) == len(paths) and all(p in by_path for p in paths), "import count/paths")
        by_path.update(di)
        self.log(f"imported {len(mpis)} clips into bin {name}")

        # 5. place, grade, transform: one clip at a time; 6. crop matches
        v1 = {(it.GetStart(), it.GetEnd()): it for it in dup.GetItemListInTrack("video", 1)}
        frame = frame_of(dup)
        for m in rows:
            self.place_shot(dup, 2, m, v1, by_path, frame, skip_dynamic_zoom)
        self.crop_match(v1, song_out(self.state.get("saved_view"), dup.GetStartFrame(), self.out_timeline or ""))

        # 7. master untouched; restore the view
        check(snapshot(master) == before, "master changed")
        self.restore()
        self.state["finished"] = dt.datetime.now().isoformat()
        self.save()
        return self.state

    def restore(self) -> None:
        s = self.state.get("saved_view")
        if not s:
            return
        tl = find_timeline(self.p, s["timeline"])
        self.p.SetCurrentTimeline(tl)
        check(self.p.GetCurrentTimeline().GetName() == s["timeline"], "restore: timeline")
        restore_view(tl, s, self.log)


def undo(resolve, job: Path, log=print) -> None:
    """Remove exactly what place created: the duplicate timeline (with its items) and the bin's imported clips."""
    st_p = Path(job) / "place_state.json"
    st = json.loads(st_p.read_text())
    tr_p = Path(job) / TrackPlacer.STATE
    if tr_p.exists():
        check("undone" in json.loads(tr_p.read_text()),
              f"refusing: {tr_p.name} is live (overlays of this job placed on an existing track); undo that first")
    check("adopted" not in st, f"refusing: the duplicate was adopted as the main timeline ({st.get('adopted')}); "
                               "undo would delete it and the media it plays")
    p = resolve.GetProjectManager().GetCurrentProject()
    check(p.GetName() == st["project"], "different project open")
    check(not p.IsRenderingInProgress(), "a render is in progress")
    mp = p.GetMediaPool()
    tl = find_timeline_by_id(p, st["created"].get("timeline", ""))
    check(tl is not None, "the duplicate timeline gigsteady created is gone; refusing to delete its media "
                          "(another timeline may be playing it)")
    check(tl.GetName() == st["duplicate"], f"the duplicate was renamed to {tl.GetName()!r}; refusing (it may be in "
                                           "use). Rename it back to undo.")
    if p.GetCurrentTimeline().GetUniqueId() == tl.GetUniqueId():
        p.SetCurrentTimeline(find_timeline(p, st["master"]))
    mp.DeleteTimelines([tl])
    check(find_timeline_by_id(p, st["created"]["timeline"]) is None, "duplicate still there")
    log("deleted timeline", st["duplicate"])
    root = mp.GetRootFolder()
    for f in root.GetSubFolderList():
        if f.GetUniqueId() == st["created"].get("bin"):
            ids = set(st["created"].get("media", []))
            clips = [c for c in f.GetClipList() if c.GetUniqueId() in ids]
            check(len(clips) == len(f.GetClipList()), "bin holds clips gigsteady didn't import; leaving it")
            mp.DeleteClips(clips)
            mp.DeleteFolders([f])
            log("deleted bin", f.GetName(), "and", len(clips), "clips")
    st["undone"] = dt.datetime.now().isoformat()
    st_p.write_text(json.dumps(st, indent=1))


# ---- existing-track mode ---------------------------------------------------------------------------------------

def timeline_snapshot(tl) -> dict:
    """The whole timeline for a before/after diff: per video track its name and items (start, end, name, unique id,
    zoom), per audio track its items (start, end, name). JSON-ready (track numbers are string keys)."""
    def vid(it):     # [start, end, name, id, ZoomX, ZoomY, RotationAngle, Pan, Tilt, enabled]
        return [it.GetStart(), it.GetEnd(), it.GetName(), it.GetUniqueId(),
                *(it.GetProperty(k) for k in TRANSFORM_KEYS), it.GetClipEnabled()]
    return {"video": {str(t): {"name": tl.GetTrackName("video", t),
                               "enabled": tl.GetIsTrackEnabled("video", t), "locked": tl.GetIsTrackLocked("video", t),
                               "items": [vid(it) for it in (tl.GetItemListInTrack("video", t) or [])]}
                      for t in range(1, tl.GetTrackCount("video") + 1)},
            "audio": {str(t): {"items": [[it.GetStart(), it.GetEnd(), it.GetName()]
                                         for it in (tl.GetItemListInTrack("audio", t) or [])]}
                      for t in range(1, tl.GetTrackCount("audio") + 1)}}


def diff_snapshots(before: dict, after: dict) -> dict:
    """Per track that changed: item count before/after, items added and removed (start, end, name), and items whose
    zoom changed. Tracks added or removed show with a count of None on the missing side.
    Items whose rotation, pan, tilt or enable changed are `other_changed`; a track renamed, enabled/disabled or
    locked/unlocked shows as `renamed`/`track_state`; a changed item count alone is reported too."""
    out = {}
    for kind in ("video", "audio"):
        for t in sorted(set(before[kind]) | set(after[kind]), key=int):
            b, a = before[kind].get(t), after[kind].get(t)
            bi, ai = (b or {}).get("items", []), (a or {}).get("items", [])
            bk, ak = {tuple(x[:3]) for x in bi}, {tuple(x[:3]) for x in ai}
            d = {"count": [len(bi) if b is not None else None, len(ai) if a is not None else None],
                 "added": sorted(ak - bk), "removed": sorted(bk - ak), "zoom_changed": [], "other_changed": []}
            if kind == "video":
                bz = {x[3]: x for x in bi}
                for x in ai:
                    y = bz.get(x[3])
                    if y is None or tuple(y[:3]) != tuple(x[:3]):
                        continue
                    if (y[4], y[5]) != (x[4], x[5]):
                        d["zoom_changed"].append({"item": x[3], "start": x[0], "name": x[2], "was": y[4:6], "now": x[4:6]})
                    if list(y[6:]) != list(x[6:]):
                        d["other_changed"].append({"item": x[3], "start": x[0], "name": x[2], "was": y[6:], "now": x[6:]})
                if b is not None and a is not None:
                    if b.get("name") != a.get("name"):
                        d["renamed"] = [b.get("name"), a.get("name")]
                    if (b.get("enabled"), b.get("locked")) != (a.get("enabled"), a.get("locked")):
                        d["track_state"] = {"was": [b.get("enabled"), b.get("locked")], "now": [a.get("enabled"), a.get("locked")]}
            if (b is None or a is None or d["added"] or d["removed"] or d["zoom_changed"] or d["other_changed"]
                    or d.get("renamed") or d.get("track_state") or d["count"][0] != d["count"][1]):
                out[f"{kind} {t}"] = d
    return out


def unexpected_changes(diff: dict, track: int, added: set, removed: set, zooms: dict) -> list[str]:
    """What in a snapshot diff the run didn't intend. Intended: on video `track`, exactly the items `added` appear and
    `removed` go; on video 1, the items in `zooms` (unique id -> expected (ZoomX, ZoomY)) change zoom to that.
    Everything else is a problem, named."""
    bad = []
    seen_zoom = set()
    for key, d in diff.items():
        if key == f"video {track}":
            if set(map(tuple, d["added"])) != added or set(map(tuple, d["removed"])) != removed:
                bad.append(f"{key}: added {d['added']} removed {d['removed']}, expected added {sorted(added)} "
                           f"removed {sorted(removed)}")
            if d["zoom_changed"] or d["other_changed"] or d.get("renamed") or d.get("track_state"):
                bad.append(f"{key}: items or track changed {d['zoom_changed']} {d['other_changed']} "
                           f"{d.get('renamed')} {d.get('track_state')}")
            continue
        if (key == "video 1" and not d["added"] and not d["removed"] and not d["other_changed"]
                and not d.get("renamed") and not d.get("track_state") and None not in d["count"]
                and d["count"][0] == d["count"][1]):
            for z in d["zoom_changed"]:
                want = zooms.get(z["item"])
                if want is not None and all(abs((n or 0) - w) < 1e-3 for n, w in zip(z["now"], want)):
                    seen_zoom.add(z["item"])
                else:
                    bad.append(f"{key}: zoom of {z['name']} at {z['start']} changed {z['was']} -> {z['now']}")
            continue
        bad.append(f"{key} changed: {d}")
    if (added or removed) and f"video {track}" not in diff:
        bad.append(f"video {track}: expected added {sorted(added)} removed {sorted(removed)}, nothing changed")
    missing = set(zooms) - seen_zoom
    if missing:
        bad.append(f"video 1: crop-matched items {sorted(missing)} didn't change zoom as expected")
    return bad


def find_track(tl, name: str) -> int:
    """The video track index named `name`; Mismatch if none or several."""
    hits = [t for t in range(1, tl.GetTrackCount("video") + 1) if tl.GetTrackName("video", t) == name]
    check(len(hits) == 1, f"video track {name!r}: {'not found' if not hits else f'{len(hits)} tracks have that name'}")
    return hits[0]


def occupied(tl, track: int, spans: list[tuple[int, int]]) -> list[tuple[int, int, str]]:
    """Items already on `track` that overlap any [start, end) span."""
    return [(it.GetStart(), it.GetEnd(), it.GetName()) for it in (tl.GetItemListInTrack("video", track) or [])
            if any(it.GetStart() < e and it.GetEnd() > s for s, e in spans)]


def _write_diff(job: Path, name: str, before: dict, after: dict, diff: dict, bad: list[str]) -> Path:
    out = Path(job) / name
    out.write_text(json.dumps({"at": dt.datetime.now().isoformat(), "diff": diff, "unexpected": bad,
                               "before": before, "after": after}, indent=1))
    return out


def _restore_quietly(tl, view: dict, log) -> None:
    """restore_view inside a `finally`: a failure is logged, not raised, so it can't replace the error that stopped
    the run (the state file is already saved)."""
    try:
        restore_view(tl, view, log)
    except Exception as e:      # noqa: BLE001 - logged; the original error, if any, propagates
        log(f"WARNING: could not restore In/Out and playhead: {e}")


def _guard_current(p, timeline_id: str):
    check(not p.IsRenderingInProgress(), "a render is in progress")
    tl = p.GetCurrentTimeline()
    check(tl is not None and tl.GetUniqueId() == timeline_id,
          f"the current timeline is {tl.GetName() if tl else None!r} ({tl.GetUniqueId() if tl else None}), "
          f"not the expected {timeline_id}; open the right timeline")
    return tl


class TrackPlacer(Placement):
    """Existing-track mode: see the module docstring. State in <job>/place_track_state.json; the snapshot diff in
    <job>/place_track_diff.json."""
    STATE = "place_track_state.json"

    def __init__(self, resolve, job: Path, track_name: str, timeline_id: str, log=print):
        super().__init__(resolve, job, log)
        self.track_name, self.timeline_id = track_name, timeline_id
        self.tl = None
        self.state.update(mode="track", timeline=timeline_id, track_name=track_name)

    def run(self, manifest: list[dict], skip_dynamic_zoom: bool = True) -> dict:
        self.guard()
        tl = self.tl = _guard_current(self.p, self.timeline_id)
        self.state["timeline_name"] = tl.GetName()
        track = find_track(tl, self.track_name)
        check(track > 1, f"track {self.track_name!r} is video 1, where the originals are")
        check(not tl.GetIsTrackLocked("video", track), f"track {self.track_name!r} (video {track}) is locked")
        if not tl.GetIsTrackEnabled("video", track):
            self.log(f"note: track {self.track_name!r} (video {track}) is disabled; the overlays won't show until it is enabled")
        rows = self.skip_editor_rows(manifest)
        busy = occupied(tl, track, [(m["record_start"], m["record_end"]) for m in rows])
        check(not busy, f"track {self.track_name!r} already has items in overlay spans: {busy[:5]}")
        self.state.update(track=track, saved_view=save_view(tl))
        self.out_timeline = tl.GetUniqueId()
        before = timeline_snapshot(tl)
        self.save()
        try:
            self._place(tl, track, rows, skip_dynamic_zoom)
        finally:
            after = timeline_snapshot(tl)
            mine = set(self.state["created"]["items"])     # exactly the items this run created, by unique id
            added = {tuple(x[:3]) for x in after["video"][str(track)]["items"] if x[3] in mine}
            zooms = {c["item"]: (c["zoom"], c["zoom"]) for c in self.state["crop_matched"] if c.get("item")}
            diff = diff_snapshots(before, after)
            bad = unexpected_changes(diff, track, added, set(), zooms)
            on_track = {x[3]: (x[0], x[1]) for x in after["video"][str(track)]["items"] if x[3] in mine}
            if len(on_track) != len(mine):
                bad.append(f"video {track}: {len(mine) - len(on_track)} of the {len(mine)} items this run created are gone")
            for r in self.state["placed"]:
                if on_track.get(r["item"]) not in (None, (r["record_start"], r["record_end"])):
                    bad.append(f"video {track}: {r['name']} is at {on_track[r['item']]}, placed at "
                               f"{(r['record_start'], r['record_end'])}")
            self.state["diff"] = str(_write_diff(self.job, "place_track_diff.json", before, after, diff, bad).name)
            self.state["unexpected_changes"] = bad
            self.save()
            _restore_quietly(tl, self.state["saved_view"], self.log)
        check(not bad, "the timeline changed outside the target track: " + "; ".join(bad))
        self.log(f"snapshot diff: video {track} +{len(added)} items; "
                 f"{sum(1 for c in self.state['crop_matched'] if c.get('result') == 'matched')} crop-matched zooms on V1 "
                 "(expected); nothing else changed")
        self.state["finished"] = dt.datetime.now().isoformat()
        self.save()
        return self.state

    def _place(self, tl, track: int, rows: list[dict], skip_dynamic_zoom: bool) -> None:
        root = self.mp.GetRootFolder()
        # its own bin: duplicate mode's undo deletes the clips in "gigsteady <job>", which would take media out from
        # under these overlays if they shared it
        name = f"gigsteady {self.job.name} (track)"
        folder = next((f for f in root.GetSubFolderList() if f.GetName() == name), None)
        if folder is None:
            folder = self.mp.AddSubFolder(root, name)
            check(folder is not None and folder.GetName() == name, "bin not created")
            self.state["created"]["bin"] = folder.GetUniqueId()
        self.mp.SetCurrentFolder(folder)
        paths, di = self.media(rows)
        have = {c.GetClipProperty("File Path"): c for c in folder.GetClipList() or []}
        todo = [x for x in paths if x not in have]
        new = (self.mp.ImportMedia(todo) or []) if todo else []
        self.state["created"]["media"] = [x.GetUniqueId() for x in new]
        self.save()
        by_path = {**have, **{x.GetClipProperty("File Path"): x for x in new}, **di}
        check(all(x in by_path for x in paths), "import paths")
        self.log(f"bin {name}: {len(new)} clips imported, {len(paths) - len(new)} already there")
        v1 = {(it.GetStart(), it.GetEnd()): it for it in tl.GetItemListInTrack("video", 1)}
        frame = frame_of(tl)
        for m in rows:
            self.place_shot(tl, track, m, v1, by_path, frame, skip_dynamic_zoom)
        self.crop_match(v1, song_out(self.state.get("saved_view"), tl.GetStartFrame(), self.out_timeline or ""))

    def restore(self) -> None:
        if self.tl is not None and self.state.get("saved_view"):
            restore_view(self.tl, self.state["saved_view"], self.log)


def undo_track(resolve, job: Path, timeline_id: str, log=print) -> dict:
    """Undo TrackPlacer: on the current timeline (which must be the one placed on, by unique id), delete from the
    recorded track exactly the items it created (by unique id), put back the V1 zooms its crop matches changed (only
    where the zoom is still what it set), restore In/Out and playhead, and check by snapshot diff that nothing else
    changed. The imported clips stay in the bin (other timelines may use them)."""
    st_p = Path(job) / TrackPlacer.STATE
    st = json.loads(st_p.read_text())
    check("undone" not in st, f"{st_p} is already undone ({st.get('undone')})")
    p = resolve.GetProjectManager().GetCurrentProject()
    check(p.GetName() == st["project"], "different project open")
    check(timeline_id == st["timeline"], f"the state file is for timeline {st['timeline']}, not {timeline_id}")
    tl = _guard_current(p, timeline_id)
    track = find_track(tl, st["track_name"])
    check(track == st["track"], f"track {st['track_name']!r} is now video {track}, was {st['track']}; refusing")
    check(not tl.GetIsTrackLocked("video", track), f"track {st['track_name']!r} is locked")
    view = save_view(tl)
    ids = set(st["created"]["items"])
    mine = [it for it in (tl.GetItemListInTrack("video", track) or []) if it.GetUniqueId() in ids]
    if len(mine) != len(ids):
        log(f"note: {len(ids) - len(mine)} of {len(ids)} items placed are no longer on the track (deleted by hand?)")
    v1 = {it.GetUniqueId(): it for it in (tl.GetItemListInTrack("video", 1) or [])}
    before = timeline_snapshot(tl)
    removed = {(it.GetStart(), it.GetEnd(), it.GetName()) for it in mine}
    zooms, reverted = {}, []
    try:
        if mine:
            ok = tl.DeleteClips(mine, False)
            left = [it.GetUniqueId() for it in (tl.GetItemListInTrack("video", track) or []) if it.GetUniqueId() in ids]
            check(not left, f"DeleteClips returned {ok}; {len(left)} placed items still there")
            log(f"deleted {len(mine)} placed items from {st['track_name']!r}")
        # newest first, so an item matched twice ends at its original zoom; each axis on its own, so a run stopped
        # between setting ZoomX and ZoomY is put back too
        for c in reversed(st.get("crop_matched", [])):
            it = v1.get(c.get("item")) if c.get("was") else None
            if it is None:
                continue
            got = {}
            for k in ("ZoomX", "ZoomY"):
                now = it.GetProperty(k) or 0
                if abs(now - c["zoom"]) < 1e-3:
                    it.SetProperty(k, c["was"][k])
                    check(abs(it.GetProperty(k) - c["was"][k]) < 1e-3, f"crop match {c['record_start']}: {k} not restored")
                    got[k] = c["was"][k]
                elif abs(now - c["was"][k]) >= 1e-3:
                    log(f"crop match {c['record_start']}: {k} is now {now}, neither the {c['zoom']} set nor the "
                        f"{c['was'][k]} before; left as it is")
            if got:
                zooms[c["item"]] = (it.GetProperty("ZoomX"), it.GetProperty("ZoomY"))
                reverted.append(c["record_start"])
                log(f"crop match {c['record_start']}: zoom put back to {c['was']}")
    finally:
        after = timeline_snapshot(tl)
        diff = diff_snapshots(before, after)
        bad = unexpected_changes(diff, track, set(), removed, zooms)
        _write_diff(job, "place_track_undo_diff.json", before, after, diff, bad)
        _restore_quietly(tl, view, log)
    check(not bad, "undo changed the timeline outside its own items: " + "; ".join(bad))
    st.update(undone=dt.datetime.now().isoformat(), undo_deleted=len(mine), undo_zoom_reverted=reverted)
    st_p.write_text(json.dumps(st, indent=1))
    return st


def item_state(it) -> dict:
    g = it.GetNodeGraph()
    n = g.GetNumNodes() if g else 0
    return {"start": it.GetStart(), "end": it.GetEnd(), "left": it.GetLeftOffset(), "enabled": it.GetClipEnabled(),
            "nodes": n, "luts": [g.GetLUT(i) for i in range(1, n + 1)] if g else [],
            **{k: it.GetProperty(k) for k in TRANSFORM_KEYS}}


def replace_media(resolve, job: Path, new_outputs: Path, log=print) -> dict:
    """Point the media pool clips place() imported at re-rendered files (same names in new_outputs), keeping the
    timeline items. Reads every placed item's position, grade and transform before and after, on the duplicate
    while it is current, then restores the saved view. Stops on the first mismatch. (Duplicate mode only.)"""
    st_p = Path(job) / "place_state.json"
    st = json.loads(st_p.read_text())
    p = resolve.GetProjectManager().GetCurrentProject()
    check(p.GetName() == st["project"], "different project open")
    check(not p.IsRenderingInProgress(), "a render is in progress")
    cur = p.GetCurrentTimeline()
    view = save_view(cur)
    dup = find_timeline_by_id(p, st["created"]["timeline"])  # by id: it may have been renamed (adopted)
    check(dup is not None, "duplicate not found")
    p.SetCurrentTimeline(dup)
    check(p.GetCurrentTimeline().GetUniqueId() == dup.GetUniqueId(), "could not open the duplicate")
    try:
        want = {x["item"]: x["name"] for x in st["placed"] + st.get("placed_by_editor", [])}
        items = {it.GetUniqueId(): it for it in (dup.GetItemListInTrack("video", 2) or []) if it.GetUniqueId() in want}
        check(len(items) == len(want), f"found {len(items)} of {len(want)} placed items")
        before = {i: item_state(it) for i, it in items.items()}
        folder = next(f for f in p.GetMediaPool().GetRootFolder().GetSubFolderList()
                      if f.GetUniqueId() == st["created"]["bin"])
        ids = set(st["created"]["media"])
        swapped = []
        for c in folder.GetClipList():
            if c.GetUniqueId() not in ids:
                continue
            old = c.GetClipProperty("File Path")
            new = str(Path(new_outputs) / Path(old).name)
            check(Path(new).exists(), f"missing {new}")
            if old == new:
                continue
            ok = c.ReplaceClip(new)
            check(c.GetClipProperty("File Path") == new, f"{Path(old).name}: File Path {c.GetClipProperty('File Path')}"
                  f" after ReplaceClip (returned {ok})")
            swapped.append({"clip": c.GetUniqueId(), "from": old, "to": new})
            log("replaced", Path(old).name, "->", new)
        after = {i: item_state(it) for i, it in items.items()}
        for i in items:
            check(before[i] == after[i], f"{want[i]}: item changed {before[i]} -> {after[i]}")
        st.setdefault("replaced", []).append({"at": dt.datetime.now().isoformat(), "to": str(new_outputs),
                                              "clips": swapped})
        st_p.write_text(json.dumps(st, indent=1))
        log(f"{len(swapped)} clips replaced; {len(items)} placed items unchanged (position, grade, transform)")
        return st
    finally:
        tl = find_timeline(p, view["timeline"])
        p.SetCurrentTimeline(tl)
        check(p.GetCurrentTimeline().GetName() == view["timeline"], "restore: timeline")
        restore_view(tl, view, log)
