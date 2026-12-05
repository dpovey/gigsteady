"""The DI-interpretation route for overlays rendered from Render in Place files (shots of "kind": "rip").

The steps (see gigsteady.resolve.drt for why the route exists):

1. `export_scratch` (Resolve): the overlay outputs (imported into their own bin when not in the pool) and their RiP
   source clips onto a new scratch timeline, exported as .drt; the original timeline is made current again.
2. `gigsteady.resolve.drt.patch_archive` (offline): overlay clips take the RiP clips' interpretation and point at
   <stem>_DI.mov copies.
3. `import_patched` (Resolve): import the patched .drt as a second scratch timeline (project settings untouched),
   make the original timeline current again, and read back every _DI clip's Input Color Space and Input Gamma
   against its RiP clip.
4. The placer (kind "rip" rows) places the _DI clips (`di_clips`), refusing a row whose clip is missing or reads
   back a different interpretation.
5. `delete_scratch`: delete the two scratch timelines, by the unique ids recorded here (deleting a timeline leaves
   its media; the _DI clips stay in the pool for the placed overlays).

Every Resolve call is made while the expected project and timeline (by unique id) are current, checked before each
step; everything created is recorded in <job>/rip_di_state.json as it is made.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .drt import di_path
from .place import Mismatch, check, find_timeline_by_id

STATE = "rip_di_state.json"
INPUT_KEYS = ("Input Color Space", "Input Gamma")


def rip_rows(rows: list[dict]) -> list[dict]:
    return [m for m in rows if m.get("kind") == "rip"]


def pool_by_path(mp) -> dict:
    """Every clip in the media pool, by File Path (first found wins), searching all bins."""
    out = {}

    def walk(f):
        for c in f.GetClipList() or []:
            out.setdefault(c.GetClipProperty("File Path"), c)
        for s in f.GetSubFolderList() or []:
            walk(s)
    walk(mp.GetRootFolder())
    return out


def interpretation(clip) -> tuple:
    return tuple(clip.GetClipProperty(k) for k in INPUT_KEYS)


def same_interpretation(a: tuple, b: tuple) -> bool:
    """Equal and every value present: two empty reads (an unmanaged project, a renamed property) prove nothing."""
    return a == b and all(a)


def di_clips(mp, rows: list[dict]) -> dict:
    """{overlay output path: its _DI pool clip} for the rip rows, each read back against its RiP source clip.
    Mismatch when a _DI clip or a RiP clip is missing, or the interpretations differ."""
    pool = pool_by_path(mp)
    out = {}
    for m in rip_rows(rows):
        want = str(di_path(m["output"]))
        di, src = pool.get(want), pool.get(m["src"])
        check(src is not None, f"{m['name']}: RiP source {m['src']} is not in the media pool")
        check(di is not None, f"{m['name']}: no {Path(want).name} in the media pool; run the DI route first "
                              "(scripts/resolve_rip_di.py export, patch, import)")
        check(same_interpretation(interpretation(di), interpretation(src)),
              f"{m['name']}: {Path(want).name} reads {interpretation(di)}, its RiP clip {interpretation(src)}")
        out[m["output"]] = di
    return out


class Route:
    def __init__(self, resolve, job: Path, timeline_id: str, project: str | None = None, log=print):
        self.r, self.job, self.timeline_id, self.log = resolve, Path(job), timeline_id, log
        self.p = resolve.GetProjectManager().GetCurrentProject()
        self.mp = self.p.GetMediaPool()
        self.state_p = self.job / STATE
        self.state = json.loads(self.state_p.read_text()) if self.state_p.exists() else {
            "project": self.p.GetName(), "timeline": timeline_id, "scratch": [], "bins": [], "media": []}
        check(project is None or self.p.GetName() == project, f"project {self.p.GetName()!r}, expected {project!r}")
        check(self.state["project"] == self.p.GetName(), f"{self.state_p} is for project {self.state['project']!r}")
        check(self.state["timeline"] == timeline_id, f"{self.state_p} is for timeline {self.state['timeline']}")

    def save(self) -> None:
        self.state_p.write_text(json.dumps(self.state, indent=1))

    def guard(self):
        """Before every step: the same project, no render, the expected timeline current."""
        p = self.r.GetProjectManager().GetCurrentProject()
        check(p is not None and p.GetName() == self.state["project"], f"project is {p and p.GetName()!r}")
        check(not p.IsRenderingInProgress(), "a render is in progress")
        tl = p.GetCurrentTimeline()
        check(tl is not None and tl.GetUniqueId() == self.timeline_id,
              f"current timeline {tl and tl.GetName()!r} ({tl and tl.GetUniqueId()}), expected {self.timeline_id}")
        return tl

    def _back(self, tl) -> None:
        self.p.SetCurrentTimeline(tl)
        check(self.p.GetCurrentTimeline().GetUniqueId() == self.timeline_id, "could not make the timeline current again")

    def _name(self, what: str) -> str:
        return f"zz gigsteady {self.job.name} DI {what}"

    def export_scratch(self, rows: list[dict], out_drt: Path) -> dict:
        tl = self.guard()
        rows = rip_rows(rows)
        check(rows, "no rows of kind 'rip'")
        out_drt = Path(out_drt)
        check(not out_drt.exists(), f"{out_drt} exists")
        name = self._name("source")
        check(not any(self.p.GetTimelineByIndex(i).GetName() == name for i in range(1, self.p.GetTimelineCount() + 1)),
              f"timeline {name!r} already exists")
        pool = pool_by_path(self.mp)
        missing_src = [m["src"] for m in rows if m["src"] not in pool]
        check(not missing_src, f"RiP source clips not in the media pool: {missing_src}")
        todo = [m["output"] for m in rows if m["output"] not in pool]
        if todo:
            root = self.mp.GetRootFolder()
            bname = self._name("overlays")
            folder = next((f for f in root.GetSubFolderList() if f.GetName() == bname), None)
            if folder is None:
                folder = self.mp.AddSubFolder(root, bname)
                check(folder is not None and folder.GetName() == bname, "bin not created")
                self.state["bins"].append(folder.GetUniqueId())
            self.mp.SetCurrentFolder(folder)
            new = self.mp.ImportMedia(todo) or []
            self.state["media"] += [x.GetUniqueId() for x in new]
            self.save()
            pool.update({x.GetClipProperty("File Path"): x for x in new})
            check(all(t in pool for t in todo), "import paths")
        clips = [pool[m["output"]] for m in rows] + [pool[m["src"]] for m in rows]
        try:
            scratch = self.mp.CreateTimelineFromClips(name, clips)
            if scratch is not None:     # recorded under the name it got, so delete_scratch can find it
                self.state["scratch"].append({"name": scratch.GetName(), "id": scratch.GetUniqueId()})
                self.save()
            check(scratch is not None and scratch.GetName() == name, f"scratch timeline {name!r} not created as named")
            ok = scratch.Export(str(out_drt), self.r.EXPORT_DRT)
            check(bool(ok) and out_drt.exists(), f"export returned {ok}; {out_drt} {'exists' if out_drt.exists() else 'missing'}")
        finally:
            self._back(tl)
        self.state["exported"] = {"drt": str(out_drt), "at": dt.datetime.now().isoformat(),
                                  "pairs": [list(x) for x in pairs(rows)]}
        self.save()
        self.log(f"scratch {name}: {len(clips)} clips -> {out_drt}")
        return self.state

    def import_patched(self, rows: list[dict], patched: Path) -> dict:
        tl = self.guard()
        name = self._name("import")
        check(not any(self.p.GetTimelineByIndex(i).GetName() == name for i in range(1, self.p.GetTimelineCount() + 1)),
              f"timeline {name!r} already exists")
        try:
            new = self.mp.ImportTimelineFromFile(str(patched), {"timelineName": name, "importSourceClips": True,
                                                                "setProjectSettings": False})
            check(new is not None, f"import of {patched} failed")
            self.state["scratch"].append({"name": name, "id": new.GetUniqueId()})
            self.save()
        finally:
            self._back(tl)
        clips = di_clips(self.mp, rows)      # read back: Mismatch on any difference
        self.state["imported"] = {"drt": str(patched), "at": dt.datetime.now().isoformat(),
                                  "di": {k: interpretation(v) for k, v in clips.items()}}
        self.save()
        self.log(f"imported {patched}: {len(clips)} _DI clips read back like their RiP clips")
        return self.state

    def delete_scratch(self) -> dict:
        tl = self.guard()
        gone = []
        for s in self.state["scratch"]:
            if s.get("deleted"):
                continue
            t = find_timeline_by_id(self.p, s["id"])
            if t is None:
                s["deleted"] = "already gone"
                continue
            check(t.GetUniqueId() != tl.GetUniqueId(), "refusing to delete the current timeline")
            check(t.GetName() == s["name"], f"scratch timeline {s['id']} was renamed to {t.GetName()!r}; refusing")
            self.mp.DeleteTimelines([t])
            check(find_timeline_by_id(self.p, s["id"]) is None, f"{s['name']} still there")
            s["deleted"] = dt.datetime.now().isoformat()
            gone.append(s["name"])
            self.save()
        self.log(f"deleted scratch timelines {gone}")
        return self.state


def pairs(rows: list[dict]) -> list[tuple[str, str]]:
    """(RiP pool clip name, overlay pool clip name) for drt.patch_archive: pool clips are named after their files."""
    return [(Path(m["src"]).name, Path(m["output"]).name) for m in rip_rows(rows)]


__all__ = ["Mismatch", "Route", "di_clips", "pairs", "pool_by_path", "rip_rows"]
