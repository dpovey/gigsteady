# DaVinci Resolve (experimental)

These tools were written around one editor's timelines: multicam cuts on V1, stabilised shots placed on the track above.
They work there, and may need changing for yours. Arguments and outputs may change in any release.

Everything that writes works on a duplicate timeline by default. **Save the project before you place anything.**

The `scripts/` are in the [source checkout](https://github.com/dpovey/gigsteady), not the installed package. Run them with
`/usr/bin/python3` while Resolve is open, with *Preferences > System > General > External scripting using* set to *Local*.
They were written against Resolve Studio 21.1 to 21.2.

## The steps

```mermaid
flowchart LR
    A[Timeline] -->|resolve_items.py, resolve_export_fcpxml.py| B[Cuts]
    B -->|shots_from_fcpxml.py| C[shots.json]
    C -->|gigsteady resolve cover| D[How tight each cut will be]
    C -->|gigsteady batch| E[job/]
    E -->|gigsteady check| E
    E -->|manifest.py, resolve_place.py| F[Duplicate timeline with overlays]
    F -->|gigsteady resolve boundaries, overlays| G[Checked render]
```

```
/usr/bin/python3 scripts/resolve_items.py > items.json
/usr/bin/python3 scripts/resolve_export_fcpxml.py cut.fcpxml
/usr/bin/python3 scripts/shots_from_fcpxml.py cut.fcpxml items.json shots.json "Balcony" "Photo Pit"   # your angle names
gigsteady batch shots.json job/
uv run python scripts/manifest.py job/
/usr/bin/python3 scripts/resolve_place.py job/ "My Timeline" "My Timeline stabilised"
/usr/bin/python3 scripts/resolve_place.py job/ --undo                                                  # takes it off again
```

`shots_from_fcpxml.py` writes every cut of the angles you name; take out the ones you don't want stabilised.

If the cut has changed since the export, `gigsteady resolve shots` builds the list from a live cut list and the older FCPXML.
`gigsteady resolve handles job/ new_shots.json` then says which outputs still cover the new cut, and which need a new render.

## What placing does

- **Position:** each output goes above its original, with the original's transform combined with the stabiliser's crop. It is never
  zoomed out so far that an edge shows.
- **Grade:** the original's grade is copied with `CopyGrades`, then each node's CDL is set again and read back, because
  `CopyGrades` drops it on some items. A difference in node count, LUT, CDL or tools stops the run.
- **Undo** removes only what the script made, and refuses if the duplicate was renamed.

To place on a timeline without duplicating it, pass `--track "<name>" --timeline-id <id>`. The run stops if anything
outside that track changes. Its comparison covers position, transform and enable, not markers or other items' grades.

## Things to know about the cut

- **A stabilised shot is tighter.** Next to an unstabilised part of the same take, that shows as a jump in zoom. Adjacent cuts
  of one take are therefore stabilised together or not at all (`--through-edits`).
- **Zoomed, panned and tilted cuts can end up tighter than you framed them.** See by how much before you render:
  `scripts/resolve_item_props.py shots.json > props.json`, then `gigsteady resolve cover shots.json props.json`.
- **Dynamic Zoom cuts** are left to you.

## Check the render

```
gigsteady resolve boundaries render.mov --record-in 86400 --overlays job/place_state.json
gigsteady resolve overlays job/ --state job/place_state.json
```

`boundaries` fails when the zoom steps by 2 to 30% across the edge of an overlay on the same picture. `overlays` fails on black
edges. With `--grade-render`, it also compares each overlay's grade with the original's CDL. Each command's `--help` has the
rest.
