"""Before placing a changed cut: which shots the job's outputs still cover, and which need a re-render.

An output holds source frames [start, end): the shot plus its handles (25 by default, clamped at the file's ends).
When the editor trims or extends a cut after the batch, the new range can be placed from the same output only while
it stays inside that window; a cut extended past a handle needs a new render (one 2026 job: a cut extended 51
frames past its 25-frame tail handle was found only when placing).

Each shot of the new list is matched to the output of the same source file whose window overlaps it most:

  inside       placeable from that output: output frames [place_start, place_end)
  re-render    runs past the output's window: `head_short` / `tail_short` frames before or after it
  missing      inside the window of an output report whose .mov is gone: render it again
  no output    no output report of that file overlaps it

Re-render shots are written to a shots list (default <job>/rerender_shots.json, written empty when there are none)
that `gigsteady batch` takes as it stands; render it into a new job directory, so no output is overwritten. A shot inside its output keeps the camera
path planned for the old range: the path is planned over the whole window, so a trim doesn't change it.

usage: gigsteady resolve handles <job> <new shots.json> [--rerender <shots.json>] [--report <json>]
       exit 1 when a shot needs a re-render or has no output.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def outputs(job: Path) -> list[dict]:
    """Every rendered output's report (outputs/<name>.json naming an output), with its name and whether the .mov is
    still there."""
    out = []
    for rp in sorted((job / "outputs").glob("*.json")):
        rep = json.loads(rp.read_text())
        if rep.get("output") and {"src", "start", "end"} <= set(rep):
            mov = rp.with_suffix(".mov")          # beside its report: the path saved at render time may have moved
            out.append({**rep, "name": rp.stem, "output": str(mov), "exists": mov.exists()})
    return out


def _same_file(a: str, b: str) -> bool:
    return a == b or os.path.realpath(a) == os.path.realpath(b)


def check(shots: list[dict], outs: list[dict]) -> list[dict]:
    """One row per shot: status, the output it maps to and, for a re-render, the frames short at each end."""
    rows = []
    for s in shots:
        cands = []
        for o in outs:
            if not _same_file(s["src"], o["src"]):
                continue
            overlap = min(s["out"], o["end"]) - max(s["in"], o["start"])
            if overlap > 0:
                cands.append((overlap, o))
        row = {"name": s["name"], "src": s["src"], "in": s["in"], "out": s["out"]}
        if not cands:
            rows.append({**row, "status": "no output"})
            continue
        # an existing output that holds the whole shot first, then the most overlap (an output whose .mov is gone
        # only when nothing else holds it)
        o = max(cands, key=lambda c: (c[1]["exists"] and c[1]["start"] <= s["in"] and s["out"] <= c[1]["end"],
                                      c[1]["exists"], c[0], -abs(c[1]["in"] - s["in"])))[1]
        head, tail = max(0, o["start"] - s["in"]), max(0, s["out"] - o["end"])
        row.update(output=o["output"], output_name=o["name"], window=[o["start"], o["end"]])
        if head or tail:
            rows.append({**row, "status": "re-render", "head_short": head, "tail_short": tail})
        elif not o["exists"]:
            rows.append({**row, "status": "missing"})
        else:
            rows.append({**row, "status": "inside", "place_start": s["in"] - o["start"],
                         "place_end": s["out"] - o["start"]})
    return rows


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="gigsteady resolve handles", description=__doc__.split("\n\n")[0])
    ap.add_argument("job", type=Path)
    ap.add_argument("shots", type=Path, help="the new shots list (gigsteady resolve shots / shots_from_fcpxml.py)")
    ap.add_argument("--rerender", type=Path, help="shots list of the re-renders (default <job>/rerender_shots.json)")
    ap.add_argument("--report", type=Path, help="JSON of every row (default: not written)")
    a = ap.parse_args(argv)
    shots = json.loads(a.shots.read_text())
    outs = outputs(a.job)
    if not outs:
        raise SystemExit(f"{a.job}: no output reports")
    rows = check(shots, outs)
    for r in rows:
        if r["status"] == "inside":
            print(f"  inside     {r['name']}: {r['output_name']} frames {r['place_start']}-{r['place_end']}")
        elif r["status"] == "re-render":
            past = " and ".join(x for x in (f"{r['head_short']} before its head" if r["head_short"] else "",
                                            f"{r['tail_short']} past its tail" if r["tail_short"] else "") if x)
            print(f"  RE-RENDER  {r['name']}: source {r['in']}-{r['out']} runs {past} "
                  f"({r['output_name']} holds {r['window'][0]}-{r['window'][1]})")
        elif r["status"] == "missing":
            print(f"  MISSING    {r['name']}: inside {r['output_name']}'s window, but {r['output']} is gone")
        else:
            print(f"  NO OUTPUT  {r['name']}: source {r['in']}-{r['out']} of {r['src']}")
    todo = [s for s, r in zip(shots, rows) if r["status"] != "inside"]
    print(f"HANDLES {len(rows)} shots: {len(rows) - len(todo)} inside an output, {len(todo)} to render")
    dest = a.rerender or a.job / "rerender_shots.json"
    dest.write_text(json.dumps(todo, indent=1) + "\n")     # always written, so an earlier list can't linger
    if todo:
        print(f"  re-render list -> {dest} (render it into a new job directory)")
    if a.report:
        a.report.write_text(json.dumps(rows, indent=1) + "\n")
    return 1 if todo else 0
