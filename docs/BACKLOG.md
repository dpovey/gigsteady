# Backlog

Tool work agreed but not started. Sizes (S, M, L) are relative to each other. Faults are in
[KNOWN-ISSUES.md](KNOWN-ISSUES.md).

| Change | Why | Where | Size |
|---|---|---|:---:|
| `gigsteady shots` accepts a live cut list without an FCPXML export | The export is needed only for the multicam angle table (which file and frame each angle plays). Without one, each job gets its own hand-written script to build the shot list. The angle table needs another source, and the offset check against the export needs a replacement. | `src/gigsteady/shotlist.py` | M |
