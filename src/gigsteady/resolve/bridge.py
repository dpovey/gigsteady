"""Connect to DaVinci Resolve: the injected `resolve` global inside Resolve, else DaVinciResolveScript.

External scripts must call guard() first: Resolve's scripting library can hang the interpreter at exit.
"""
from __future__ import annotations

import atexit
import os
import sys

MODULES = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting/Modules/"
LIB = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"


_exit_code = [0]


def guard() -> None:
    """Exit through os._exit (Resolve's library can hang a normal exit) but keep the script's exit status."""
    orig_exit, orig_hook = sys.exit, sys.excepthook

    def _exit(code=0):
        _exit_code[0] = code if isinstance(code, int) else (0 if code is None else 1)
        orig_exit(code)

    def _hook(*a):
        _exit_code[0] = 1
        orig_hook(*a)

    sys.exit, sys.excepthook = _exit, _hook
    atexit.register(lambda: (sys.stdout.flush(), sys.stderr.flush(), os._exit(_exit_code[0])))


def connect(injected=None):
    if injected is not None:
        return injected
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", LIB)
    if MODULES not in sys.path:
        sys.path.append(MODULES)
    import DaVinciResolveScript as dvr
    r = dvr.scriptapp("Resolve")
    if r is None:
        raise RuntimeError("Resolve is not reachable (is it running, with external scripting set to Local?)")
    return r


def _library(pm) -> dict:
    """Current project library. Resolve 21.2.1 deprecates GetCurrentDatabase for GetCurrentProjectLibrary.

    hasattr() is always True on Resolve's script objects (an unknown name comes back as None), so test callable.
    """
    f = getattr(pm, "GetCurrentProjectLibrary", None)
    return f() if callable(f) else pm.GetCurrentDatabase()


def state(resolve) -> dict:
    """Read-only snapshot: project, timeline, render status. Never reads clip properties while rendering."""
    pm = resolve.GetProjectManager()
    p = pm.GetCurrentProject()
    tl = p.GetCurrentTimeline() if p else None
    out = {"page": resolve.GetCurrentPage(), "project": p.GetName() if p else None,
           "rendering": bool(p and p.IsRenderingInProgress()),
           "library": _library(pm), "timeline": None}
    if tl:
        out["timeline"] = {"name": tl.GetName(), "start": tl.GetStartFrame(), "end": tl.GetEndFrame(),
                           "fps": tl.GetSetting("timelineFrameRate"), "video_tracks": tl.GetTrackCount("video"),
                           "playhead": tl.GetCurrentTimecode(), "mark_in_out": tl.GetMarkInOut()}
    return out
