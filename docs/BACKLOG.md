# Backlog

Work agreed but not started. Sizes are relative to each other. Limits of what is there are in
[Troubleshooting](troubleshooting.md#known-limits).

| Change | Why | Where | Size |
|---|---|---|:---:|
| Tell de-blur ghosts from repair by looking for doubled edges | One contrast threshold can't separate the two: low enough to stop every ghost in haze, it also stops real repairs | `fusion.py` | L |
| Don't remove movement that a frame's own blur shows | A held subject keeps the blur of a movement that is gone | `paths.py`, `pipeline.held_blur` | M |
| Prove gyro scaling while the lens zooms | The tracker matches few steps during a zoom, so there was too little to compare | `gyro/calib.py` | M |
| `gigsteady resolve shots` without an FCPXML export | The export is only needed for the multicam angle table | `shotlist.py` | M |
