"""A small in-memory stand-in for the parts of the DaVinci Resolve scripting API that gigsteady.resolve.place calls.

Behaviour knobs model what Resolve was seen to do: `copy_cdl=False` makes CopyGrades leave the CDL behind,
`setcdl_works=False` makes SetCDL a no-op, `setcdl_adds_tool=True` makes SetCDL add the "Saturation, Hue & Lum Mix" tool (as Resolve 21.2 does), `copy_tools=False` makes
CopyGrades leave node tools behind, `copygrades_returns=False` makes it report failure, `with_cdl_api=False` removes GetCDL/SetCDL (older Resolve), `copy_lut=False` makes CopyGrades leave
the LUTs behind, `setlut_works=False` makes NodeGraph.SetLUT a no-op. Item and
timeline ids are counters, so tests can assert exactly which items a step touched.

For the DRX and DI routes: `multicam_copies_nothing=True` makes CopyGrades from an item whose media pool item is of
Type "Multicam" leave the target's single default node alone (Resolve 21.2.1); `grab_fails=N` makes the first N
GrabStill calls return None; a .drx written by ExportStills is JSON of the grabbed item's nodes, which
ApplyGradeFromDRX reads; a .drt written by Timeline.Export is JSON of its clips' paths, and ImportTimelineFromFile
adds the clips that file's "di" list names, with the interpretation given there."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

_ids = itertools.count(1)


def uid(prefix: str) -> str:
    return f"{prefix}-{next(_ids)}"


IDENTITY = {"Slope": "1.000000 1.000000 1.000000", "Offset": "0.000000 0.000000 0.000000",
            "Power": "1.000000 1.000000 1.000000", "Saturation": 1.0}


class ColorGroup:
    def __init__(self, name):
        self.name = name

    def GetName(self):
        return self.name


class NodeGraph:
    def __init__(self, item):
        self.item = item

    def GetNumNodes(self):
        return len(self.item.nodes)

    def GetLUT(self, i):
        return self.item.nodes[i - 1]["lut"]

    def GetNodeEnabled(self, i):
        return self.item.nodes[i - 1].get("enabled", True)

    def GetToolsInNode(self, i):
        return self.item.nodes[i - 1].get("tools", [])

    def ApplyGradeFromDRX(self, path, mode):
        self.item.w.drx_applied.append((path, mode))
        nodes = json.loads(Path(path).read_text())
        if self.item.w.drx_works:
            self.item.nodes = [dict(n) for n in nodes]
        return self.item.w.drx_works

    def SetLUT(self, i, path):
        self.item.w.setlut_calls.append((i, path))
        if self.item.w.setlut_works:
            self.item.nodes[i - 1]["lut"] = path
        return self.item.w.setlut_works


class MediaPoolItem:
    def __init__(self, path, props=None):
        self.path, self.id = path, uid("mpi")
        self.props = {"File Path": path, "Input Color Space": "Rec.709", "Input Gamma": "Rec.709", **(props or {})}

    def GetClipProperty(self, k):
        return self.props.get(k)

    def SetClipProperty(self, k, v):
        self.props[k] = v
        return True

    def GetUniqueId(self):
        return self.id


class Folder:
    def __init__(self, name):
        self.name, self.id, self.subs, self.clips = name, uid("bin"), [], []

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return self.id

    def GetSubFolderList(self):
        return list(self.subs)

    def GetClipList(self):
        return list(self.clips)


class TimelineItem:
    def __init__(self, world, start, end, name, left=0, nodes=None, group=None, props=None, cdl_api=True,
                 media_type=None):
        self.w, self.start, self.end, self.name, self.left = world, start, end, name, left
        self.mpi = MediaPoolItem(f"/media/{name}", {"Type": media_type}) if media_type else None
        self.id = uid("item")
        self.nodes = nodes if nodes is not None else [{"lut": "", "cdl": dict(IDENTITY)}]
        self.group = group
        self.props = {"ZoomX": 1.0, "ZoomY": 1.0, "RotationAngle": 0.0, "Pan": 0.0, "Tilt": 0.0,
                      "DynamicZoomEnabled": False, **(props or {})}
        if cdl_api:
            self.GetCDL = self._get_cdl
            self.SetCDL = self._set_cdl

    def clone(self):
        c = TimelineItem(self.w, self.start, self.end, self.name, self.left, [dict(n) for n in self.nodes], self.group,
                         dict(self.props), cdl_api=hasattr(self, "GetCDL"))
        c.mpi = self.mpi
        return c

    def GetMediaPoolItem(self):
        return self.mpi

    def GetStart(self):
        return self.start

    def GetEnd(self):
        return self.end

    def GetLeftOffset(self):
        return self.left

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return self.id

    def GetClipEnabled(self):
        return True

    def GetProperty(self, k=None):
        return dict(self.props) if k is None else self.props.get(k)

    def SetProperty(self, k, v):
        self.props[k] = v
        return True

    def GetColorGroup(self):
        return self.group

    def AssignToColorGroup(self, g):
        self.group = g
        return True

    def GetNodeGraph(self):
        return NodeGraph(self)

    def CopyGrades(self, targets):
        if self.w.multicam_copies_nothing and self.mpi is not None and self.mpi.GetClipProperty("Type") == "Multicam":
            return True
        for t in targets:
            t.nodes = [{"lut": n["lut"] if self.w.copy_lut else "", "cdl": dict(n["cdl"]) if (self.w.copy_cdl and n["cdl"]) else
                        (dict(IDENTITY) if n["cdl"] else n["cdl"]),
                        **({"tools": list(n["tools"])} if self.w.copy_tools and "tools" in n else {}),
                        **({"enabled": n["enabled"]} if "enabled" in n else {})} for n in self.nodes]
        return self.w.copygrades_returns

    def _get_cdl(self, i):
        c = self.nodes[i - 1]["cdl"]
        return {"NodeIndex": i, **c} if c else c

    def _set_cdl(self, a):
        self.w.setcdl_calls.append(a)
        assert all(isinstance(v, str) for v in a.values()), a     # Resolve wants strings
        if self.w.setcdl_works:
            self.nodes[int(a["NodeIndex"]) - 1]["cdl"] = {
                "Slope": a["Slope"], "Offset": a["Offset"], "Power": a["Power"], "Saturation": float(a["Saturation"])}
            if self.w.setcdl_adds_tool:      # Resolve 21.2: SetCDL adds this tool to the node, even for an identity CDL
                node = self.nodes[int(a["NodeIndex"]) - 1]
                node["tools"] = sorted(set(node.get("tools", [])) | {"Saturation, Hue & Lum Mix"})
        return self.w.setcdl_works


class Timeline:
    def __init__(self, world, name, video_tracks, audio_tracks=1):
        self.w, self.name, self.id = world, name, uid("tl")
        self.tracks = {"video": [{"name": f"Video {i + 1}", "locked": False, "enabled": True, "items": []}
                                 for i in range(video_tracks)],
                       "audio": [{"name": f"Audio {i + 1}", "locked": False, "enabled": True, "items": []}
                                 for i in range(audio_tracks)]}
        self.playhead, self.inout = "01:00:00:00", {}

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return self.id

    def GetTrackCount(self, kind):
        return len(self.tracks[kind])

    def GetTrackName(self, kind, i):
        return self.tracks[kind][i - 1]["name"]

    def SetTrackName(self, kind, i, n):
        self.tracks[kind][i - 1]["name"] = n
        return True

    def GetIsTrackLocked(self, kind, i):
        return self.tracks[kind][i - 1]["locked"]

    def GetIsTrackEnabled(self, kind, i):
        return self.tracks[kind][i - 1]["enabled"]

    def SetTrackEnable(self, kind, i, v):
        self.tracks[kind][i - 1]["enabled"] = v
        return True

    def GetItemListInTrack(self, kind, i):
        return sorted(self.tracks[kind][i - 1]["items"], key=lambda it: it.start)

    def AddTrack(self, kind):
        self.tracks[kind].append({"name": f"Video {len(self.tracks[kind]) + 1}", "locked": False, "enabled": True,
                                  "items": []})
        return True

    def DeleteClips(self, items, ripple=False):
        ids = {it.id for it in items}
        for tr in self.tracks["video"] + self.tracks["audio"]:
            tr["items"] = [it for it in tr["items"] if it.id not in ids]
        return True

    def DuplicateTimeline(self, name):
        d = Timeline(self.w, name, 0, 0)
        for kind in ("video", "audio"):
            d.tracks[kind] = [{**tr, "items": [it.clone() for it in tr["items"]]} for tr in self.tracks[kind]]
        self.w.project.timelines.append(d)
        return d

    def MoveItems(self, items, where, ripple=False):
        ids = {it.id for it in items}
        for tr in self.tracks["video"]:
            tr["items"] = [it for it in tr["items"] if it.id not in ids]
        self.tracks["video"][where["trackIndex"] - 1]["items"].extend(items)
        return True

    def GetSetting(self, k):
        return {"timelineResolutionWidth": "3840", "timelineResolutionHeight": "2160", "timelineFrameRate": "25"}.get(k)

    def GetCurrentVideoItem(self):
        if self.w.unsettled > 0:        # the playhead hasn't settled: Resolve still reports nothing
            self.w.unsettled -= 1
            return None
        h, m, s, f = (int(x) for x in self.playhead.split(":"))
        fr = ((h * 60 + m) * 60 + s) * 25 + f
        for tr in reversed(self.tracks["video"]):
            for it in tr["items"]:
                if tr["enabled"] and it.start <= fr < it.end:
                    return it
        return None

    def GrabStill(self):
        self.w.grabs.append((self.w.page, self.playhead))
        if self.w.grab_fails > 0:
            self.w.grab_fails -= 1
            return None
        return Still(self.GetCurrentVideoItem())

    def Export(self, path, kind):
        assert kind == "drt"
        with open(path, "w") as f:
            json.dump({"clips": [c.path for c in self.clips]}, f)
        return True

    def GetCurrentTimecode(self):
        return self.playhead

    def SetCurrentTimecode(self, tc):
        self.playhead = tc
        return True

    def GetStartFrame(self):
        return 0

    def GetMarkInOut(self):
        return {k: dict(v) for k, v in self.inout.items()}

    def SetMarkInOut(self, i, o, kind="all"):
        self.inout = {"video": {"in": i, "out": o}, "audio": {"in": i, "out": o}}
        return True

    def ClearMarkInOut(self, kind="all"):
        self.inout = {}
        return True


class Still:
    def __init__(self, item):
        self.item = item


class Album:
    def __init__(self, world):
        self.w, self.stills = world, []

    def ExportStills(self, stills, folder, prefix, fmt):
        assert fmt == "drx"
        for i, st in enumerate(stills, 1):
            with open(f"{folder}/{prefix}_1.{i}.1.drx", "w") as f:
                json.dump(st.item.nodes, f)
        return True

    def DeleteStills(self, stills):
        self.w.deleted_stills += len(stills)
        return True


class Gallery:
    def __init__(self, world):
        self.album = Album(world)

    def GetCurrentStillAlbum(self):
        return self.album


class MediaPool:
    def __init__(self, world):
        self.w, self.root, self.current = world, Folder("Master"), None

    def GetRootFolder(self):
        return self.root

    def AddSubFolder(self, parent, name):
        f = Folder(name)
        parent.subs.append(f)
        return f

    def SetCurrentFolder(self, f):
        self.current = f
        return True

    def ImportMedia(self, paths):
        out = [MediaPoolItem(p) for p in paths]
        (self.current or self.root).clips.extend(out)
        self.w.imports.append(list(paths))
        return out

    def DeleteTimelines(self, tls):
        self.w.project.timelines = [t for t in self.w.project.timelines if t not in tls]
        return True

    def DeleteClips(self, clips):
        for f in [self.root, *self.root.subs]:
            f.clips = [c for c in f.clips if c not in clips]
        return True

    def DeleteFolders(self, folders):
        self.root.subs = [f for f in self.root.subs if f not in folders]
        return True

    def CreateTimelineFromClips(self, name, clips):
        tl = Timeline(self.w, name, 1, 1)
        tl.clips = list(clips)
        self.w.project.timelines.append(tl)
        return tl

    def ImportTimelineFromFile(self, path, opts):
        assert opts.get("setProjectSettings") is False
        d = json.loads(Path(path).read_text())
        tl = Timeline(self.w, opts["timelineName"], 1, 1)
        self.w.project.timelines.append(tl)
        for x in d.get("di", []):
            self.root.clips.append(MediaPoolItem(x["path"], x.get("props")))
        return tl

    def AppendToTimeline(self, infos):
        tl = self.w.project.current
        out = []
        for d in infos:
            n = d["endFrame"] - d["startFrame"]           # endFrame exclusive
            self.w.appended.append(d["mediaPoolItem"])
            nodes = [{"lut": "", "cdl": dict(IDENTITY)}]     # a new item has one corrector node, as in Resolve
            it = TimelineItem(self.w, d["recordFrame"], d["recordFrame"] + n, d["mediaPoolItem"].path.rsplit("/", 1)[-1],
                              left=d["startFrame"], nodes=nodes, cdl_api=self.w.with_cdl_api)
            tl.tracks["video"][d["trackIndex"] - 1]["items"].append(it)
            out.append(it)
        tl.playhead, tl.inout = "00:00:00:00", {}           # Resolve moves the playhead and clears In/Out
        return out


class Project:
    def __init__(self, world, name):
        self.w, self.name, self.timelines, self.current = world, name, [], None
        self.mp = MediaPool(world)
        self.groups = [ColorGroup("CAM A"), ColorGroup("CAM B")]
        self.rendering = False
        self.gallery = Gallery(world)

    def GetGallery(self):
        return self.gallery

    def GetName(self):
        return self.name

    def GetMediaPool(self):
        return self.mp

    def GetCurrentTimeline(self):
        return self.current

    def SetCurrentTimeline(self, tl):
        self.current = tl
        return True

    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1]

    def IsRenderingInProgress(self):
        return self.rendering

    def GetColorGroupsList(self):
        return list(self.groups)


class World:
    """resolve.GetProjectManager().GetCurrentProject() -> project."""

    EXPORT_DRT = "drt"

    def __init__(self, copy_cdl=True, setcdl_works=True, with_cdl_api=True, copy_lut=True, setlut_works=True,
                 multicam_copies_nothing=False, grab_fails=0, drx_works=True, unsettled=0, copy_tools=True,
                 copygrades_returns=True, setcdl_adds_tool=False):
        self.copy_cdl, self.setcdl_works, self.with_cdl_api = copy_cdl, setcdl_works, with_cdl_api
        self.copy_lut, self.setlut_works = copy_lut, setlut_works
        self.multicam_copies_nothing, self.grab_fails, self.drx_works = multicam_copies_nothing, grab_fails, drx_works
        self.unsettled = unsettled
        self.copy_tools, self.copygrades_returns = copy_tools, copygrades_returns
        self.setcdl_adds_tool = setcdl_adds_tool
        self.setcdl_calls, self.setlut_calls, self.imports = [], [], []
        self.drx_applied, self.grabs, self.appended, self.deleted_stills = [], [], [], 0
        self.page = "edit"
        self.project = Project(self, "Show")

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.page = page
        return True

    def GetProjectManager(self):
        return self

    def GetCurrentProject(self):
        return self.project

    def timeline(self, name, video_tracks=3, audio_tracks=1, current=True) -> Timeline:
        tl = Timeline(self, name, video_tracks, audio_tracks)
        self.project.timelines.append(tl)
        if current:
            self.project.current = tl
        return tl

    def item(self, tl, track, start, end, name, **kw) -> TimelineItem:
        kw.setdefault("cdl_api", self.with_cdl_api)
        it = TimelineItem(self, start, end, name, **kw)
        tl.tracks["video"][track - 1]["items"].append(it)
        return it
