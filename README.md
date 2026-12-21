# gigsteady

Stabiliser for live-concert footage, built for the cameras at a gig: a locked-off camera on a shaky desk or riser,
and a handheld camera in the photo pit. It works from the picture (and, on Sony bodies, the recorded gyro), copes
with stage lighting that flips between states, and repairs the motion blur that vibration leaves on fixed cameras.

Output is ProRes 422 HQ at source size, frame rate and timecode, so a stabilised shot drops back into an edit.
Developed against DaVinci Resolve 21.1 on Apple Silicon; there are scripts to find shots on a Resolve timeline and
place the results back on it.

Status: working and used on a real edit, but young. See [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md).

## What it does

- **Lock mode** (fixed cameras): registers every frame to the shot's median picture on lighting-normalised gradients,
  inside a mask of static, textured areas, with lighting states tied together. The camera ends up locked off.
- **Track mode** (moving cameras): measures frame-to-frame motion and plans a smooth camera path with an L1 planner
  (Grundmann et al. 2011) inside a crop budget (default 1.10). Auto mode switches to track when the camera clearly
  moved or the shot won't register.
- **Gyro + IBIS fusion** for Sony files with `rtmd` metadata (tested on FX3 and FX30), via a small Rust tool built on
  [telemetry-parser](https://github.com/AdrianEddy/telemetry-parser) that reads a time range without loading the
  whole file.
- **Vibration de-blur** (lock mode): each frame borrows detail from crisper neighbours, aligned, in static areas only.
- **Exact colour**: BT.709 conversion to and from 10-bit 4:2:2 is done in numpy, not ffmpeg (whose range arithmetic
  is about one code off).

## Install

macOS on Apple Silicon, Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/), ffmpeg 7+ on the PATH.

```
uv sync --extra gpu          # PyTorch for the Metal (MPS) render path; omit for CPU only
cd rust/gs-gyro && cargo build --release   # only needed for Sony gyro data
```

## Use

```
gigsteady probe clip.mp4
gigsteady stabilise clip.mp4 --in 1200 --out 1350 -o shot.mov      # source frames, --out exclusive
gigsteady batch shots.json job_dir --jobs 2                          # resumes; job_dir/{outputs,logs,results.csv}
gigsteady review single job_dir --out review/                         # blinded review page
```

`shots.json` is a list of `{"name", "src", "in", "out"}`. Useful options: `--mode auto|lock|track`,
`--handles 25`, `--crop-budget 1.10`, `--smoother l1|gauss`, `--track-region whole|edges`, `--fuse N` / `--fuse 0`,
`--no-gyro`, `--cpu`.
Every output gets a `.json` report (mode, crop, de-blur stats, handles used) and a `.csv` of the per-frame correction.

On Sony gyro footage, `batch` first calibrates the gyro once per camera file from the shots that track well (scaled to
each shot's focal length), and
writes `job_dir/gyro_cal/<file stem>_<hash>.json` (`--gyro-cal` passes one to `stabilise`; `batch --gyro-cal-from
<earlier job>` reuses an earlier job's calibrations, so a re-render of one or two shots isn't calibrated on them alone). A close-up whose picture
follows a performer instead of the camera is then stabilised on the gyro alone (`"gyro": "gyro-only"` in the report).
Without it, the shot would hold the performer still and shake the background. Before placing, run
`gigsteady eval gyro-cross job_dir`. It fails a shot whose background shakes more than it did as shot, or whose
held content keeps blur its movement no longer explains ("ghosting"); see `docs/KNOWN-ISSUES.md`.

## DaVinci Resolve

The `scripts/resolve_*.py` tools run with the system Python against a running Resolve (external scripting set to
Local). They read the timeline (`resolve_items.py`, `resolve_export_fcpxml.py`), turn multicam cuts into source
shots through an FCPXML export (`shots_from_fcpxml.py`; after the editor has changed the cut, `gigsteady shots
<cut_list.json> <any export.fcpxml> shots.json --rip-dir <renders>` takes the cut from a live cut list, checks each
angle's multicam offset against the export, and takes Render in Place items from their files; a cut list clipped to the
song's In/Out carries each item's whole range as `item_start`/`item_end`, and the shot covers the whole item), and
place finished results on a *duplicate* of the
timeline (`resolve_place.py`): one change at a time, each read back, grades set from the original, transforms
composed, and an undo that removes only what it created (it refuses if the duplicate was renamed or adopted, since
another timeline may then be playing its media). `eval/timeline_diff.py` then compares renders of the two
timelines cut by cut (`--state` takes another placer's log; `--expect-colour <apply list>` names the cuts graded on
one timeline only, so they aren't flagged). `CopyGrades` left the CDL behind on every graded overlay of three
releases in a row. So every overlay gets `CopyGrades` for its node structure, LUTs and the primaries a CDL doesn't
hold (a LUT left behind is set from `GetLUT` with `NodeGraph.SetLUT`), then `SetCDL` from the original's `GetCDL` on
every node that has one, whatever `CopyGrades` did. The run stops if `CopyGrades` returns False or a read-back (node
count, LUTs, CDLs, then each node's tools, compared after `SetCDL` and ignoring order) differs. bottb's promoted `doc/production/scripts/resolve/place_main.py`, which places
on the main timeline's overlay track, is being changed to the same rule; older copies in song folders aren't.

Two kinds of original need more than `CopyGrades`, which carried nothing from multicam items on Resolve 21.2.1. A
multicam original whose later nodes are all disabled shows node 1, so node 1's LUT and CDL are set and compared. One
with a later node enabled (an OFX, a second corrector) gets its grade as a DRX: a gallery still grabbed on the Color
page with the playhead inside the original (before the overlay covers it), exported, applied with
`ApplyGradeFromDRX`, and read back node by node. An overlay rendered from a Render in Place file (shot `"kind": "rip"`)
must be interpreted like the RiP file, and the API can't set Input Gamma, so `scripts/resolve_rip_di.py` runs the
offline route first (`export` a scratch timeline as .drt, `patch` it to give each overlay its RiP clip's
interpretation and a `<stem>_DI.mov` copy, `import` it and read back, `cleanup` the scratch timelines), and the
placer places the `_DI` clips.

When other work depends on a timeline's unique id, `resolve_place.py <job> --track <name> --timeline-id <id>` places
on an existing, unlocked track of the current timeline instead, with the same per-shot steps and no duplicate. It
refuses on another timeline or when anything sits in an overlay's span on that track, diffs a before/after snapshot
of the whole timeline (`place_track_diff.json`: every video item's position, transform and enable, and each track's
name, enable and lock) and stops on any change outside the track other than the crop matches' zooms, or if one of
its own items moved. Its media goes in its own bin, so a duplicate-mode undo of the same job can't remove it (that
undo refuses while a track placement is live). `--undo` deletes only the items it created (by unique id) and puts
those zooms back. Markers and grades on other items are not in the snapshot.
The placer matches each overlay's V1 original by its record range; an overlay that ends at or past the song's Out
(Mark Out) may sit on a last item that runs on past it, matched by its start, and is placed up to the Out.
Resolve API behaviours found along the way are noted in the code (for example: track enable
reads `False` on a timeline that isn't current, and a flag on a multicam cut lands on the shared multicam clip, so
`resolve_mark_cuts.py` marks cuts with timeline markers instead).

A stabilised shot is a tighter crop of its picture (about 1.10 in track mode). Next to the same picture that crop
shows as a zoom jump: on one delivered song, a cut inside one camera take, with one side stabilised and the other
not, jumped 10%. Three rules in `src/gigsteady/edits.py` and `gigsteady eval boundaries` prevent it:

- **Through-edits are one shot.** Adjacent cuts of one take (same angle and file, source running on) are stabilised
  together, with one camera path, and placed back cut by cut. If one cut can't be (Dynamic Zoom, or not selected),
  none is (`shots_from_fcpxml.py --through-edits neither`, the default), or the take is rendered whole and that cut
  is left to the editor (`render-all`). Source frames may differ by one at the edit (API rounding), so a real
  one-frame jump in the source counts as continuous.
- **Overlay zoom** is the editor's zoom divided by the stabiliser's, but never less than what covers the frame at the
  cut's rotation, pan and tilt. A cut left unstabilised beside a placed overlay of the same take, at the same editor
  zoom, is zoomed to show the overlay's crop (`manifest.py --items` writes `crop_matches.json`; `resolve_place.py`
  applies it, and leaves a Dynamic Zoom cut to the editor). Each overlay's log line says how much tighter the cover
  made it, on top of the stabiliser's crop. Place before any Render in Place: a RiP bakes the frame in, black edges included.
- **Say how tight before rendering.** Work out each zoomed, panned or tilted cut's cover zoom, and list in the handover
  how much tighter than the editor's framing it will be. Put anything over 5% to the editor as a choice: accept it, move
  the framing, or leave the cut as shot. (The 5% is a starting point, not a measured threshold.)
  `scripts/resolve_item_props.py <shots.json> > props.json` reads the cuts' properties from the current timeline, and
  `gigsteady eval cover <shots.json> props.json` prints the table. At zoom 1.5 and Tilt -543 px, covering the frame
  takes 1.503 where the editor's zoom over the stabiliser's would be 1.364, so the cut ends up 10% tighter. The table
  expects track mode's 1.10 crop; a shot that locks off crops about 1.02 (`--stab-zoom 1.02`).
- **Check the render.** `gigsteady eval boundaries <render> --record-in N --overlays <job>/place_state.json` (or `place_track_state.json`) measures
  the scale step across every overlay boundary from the pixels and fails (exit 1) on a 2-30% step where both sides
  show the same picture. Bigger steps are deliberate wide/tight cuts and pass; an editor's own small punch-in at an
  overlay boundary also fails and needs a look. On six delivered songs it fails the one jump and nothing else
  (recorded fixtures, see Tests; `tests/synthetic/boundaries.json` has one made-up case per rule).
- **Check the edges.** `gigsteady eval overlays <job> --state <job>/place_state.json` samples frames from each overlay,
  measures it as rendered and as placed (the item's zoom, rotation, pan and tilt), and fails an overlay when any one
  border has a black edge: picture that is black and unchanged in every sampled frame, along at least a tenth of the
  side. Dark crowd silhouettes carry grain from frame to frame and pass. It writes `overlays.json` and a frame sheet
  (first, middle and last frame of each overlay, failing sides in red) to `<job>/report`.
- **Check the grade.** `gigsteady eval overlays <job> --state <place state> --grade-render <render> --record-in N
  [--apply-list <gigstills apply list>]` compares each overlay in a render with the overlay track on (look off) against
  its output frame under its CDL, warped as placed. It fails an overlay that misses that prediction by more than 0.01
  mean absolute difference, and one that sits closer to the ungraded overlay than to the graded one (a dropped CDL).
  Highlights clipped in the output frame (0.99 and over) are left out: Resolve grades the real value above 1.0, which the
  decoded frame has lost. Each line gives the share left out.
  A grade read back from the API says what the node holds, not what renders. Check the weakest locks first
  (`--only A_rec23875 A_rec24528` on Immigrant Song).

Which cuts to stabilise: `gigsteady eval shake <shots.json> --labels <shots.selection.json>` measures each cut's
shake on the camera source before any render (the buzz, `jitter_rms`, and the handheld wobble, `sway_rms`, in px at
4K) and reports the rule (stabilise on a buzz of 3 px or more; Dean, 6 Dec 2026) against the editor's calls. `--record
<song>` adds the song's numbers and calls to the label file (`eval/shake_labels.json`; a record, see Tests), so the
line rests on labels from several songs;
`--summary` pools them. Immigrant Song's 15 CAM A cuts are there: the buzz line separates Dean's 11 stabilise and 4
leave calls (1.97 px left, 3.55 px stabilised). Wobble is recorded but doesn't decide: he left 21774 alone at 109 px.

What a job left: `gigsteady eval shake --job <job>` measures each output against the source window it was rendered
from, from the picture alone on both sides, over the placed frames, in 4K px as the viewer sees them. Beside
`jitter_rms` it reports `jitter_hf`, the same band through a local quadratic fit, which reads nothing for a steady
acceleration: the sigma-2 Gaussian reads the L1 planner's eases in and out of a move as several px of "jitter". Each
side is also measured on a ring along the frame edges. When the whole frame and the edges disagree by 2 px or more,
the picture is following something that moves against the background (a performer, or a close subject's parallax),
and the shot is judged on the edges, so a held performer doesn't read as improved. It writes
`<job>/report/shake_residual.csv` and exits 1 when an output shakes more than its source. `--track-region edges` makes
track mode hold the edges instead of the whole frame; it is opt-in (see `docs/KNOWN-ISSUES.md`).

After the cut changes: `gigsteady eval handles <job> <new shots.json>` says which shots the job's outputs still cover
(with the output frames to place), and which run past a handle and by how many frames. It writes those to
`<job>/rerender_shots.json` for a batch into a new job directory, and exits 1 when there are any.

An OpenFX plugin front end is being explored: [docs/OFX-EXPLORATION.md](docs/OFX-EXPLORATION.md). Tool work not started is in
[docs/BACKLOG.md](docs/BACKLOG.md).

## Tests

```
uv run pytest                      # unit tests, synthetic clips, ~20 s
uv run pytest -m footage           # regression tests against the author's footage; they skip unless the media is found
```

Tests marked `records` read the author's records: the recorded fixtures in `tests/fixtures` (boundary measurements of
delivered songs, shot lists, prototype motion paths) and the shake label file `eval/shake_labels.json`. These live
in a private records checkout (`$BOTTB_RECORDS/gigsteady/<same path>`, see `src/gigsteady/records.py`), and the
tests skip when they are absent; `tests/synthetic/` holds made-up fixtures in the same formats, so the rules stay
covered without them. On a machine with the records checkout, a missing record fails its test instead of skipping
it. `python -m gigsteady.records` shows where each record path resolves, and `--link` makes the in-repo
paths links to the records copy.

The footage tests read their media from `GIGSTEADY_MEDIA_SYD26` (folder holding `PHOTOPIT_ROAMING/` and
`STATIC DESKCAM/`), `GIGSTEADY_MEDIA_BOTTB` (folder holding `Footage/CAM A (Roaming)/`), `GIGSTEADY_PROTO`
(prototype data) and optionally `GIGSTEADY_DEV_DIR` (render scratch); see `tests/regress/media.py`. The scripts in
`eval/`, `scripts/` and `ofx/spike/` name the variable they need when it is unset.

## Layout

`src/gigsteady/` the package (`pipeline.py` is the entry point; `lock.py`, `track.py`, `paths.py`, `warp.py`,
`gpu.py`/`fuse_cpu.py`, `colour.py`, `io.py`, `gyro/`, `resolve/`). `eval/` independent checks. `scripts/` Resolve
and job tools. `rust/` the gyro reader and the vendored, patched telemetry-parser. `docs/PLAN.md` the design.

## Licence

MIT. `rust/vendor/telemetry-parser` is © AdrianEddy, MIT or Apache-2.0 (its own licence files).
