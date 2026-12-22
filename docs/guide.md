# Guide

Frame numbers are source frames counted from 0, and `--out` is exclusive: `--in 100 --out 200` is 100 frames.

## A fixed camera

```
gigsteady stabilise desk.mp4 --in 5000 --out 5250 -o desk.mov --mode lock
```

Lock mode registers every frame to the shot's own median picture, so the set stands still. The crop is only as big as the
shake, usually 1 to 3%.

It also repairs vibration blur. Where neighbouring frames are at least 5% crisper, each frame borrows their detail, in areas
where nothing moves. Set `--fuse 0` to turn this off, and see
[ghosting](troubleshooting.md#a-doubled-outline-on-people-in-a-fixed-shot) if people show a faint double.

Leave `--mode` out and gigsteady tries lock first. It switches to track when under 80% of frames register, or when the
camera moved more than 40 px (at 4K).

## A handheld camera

```
gigsteady stabilise pit.mp4 --in 3000 --out 3120 -o pit.mov --mode track --crop-budget 1.15
```

Track mode measures the camera's path and plans the smoothest one that fits the crop: held still where it can be,
steady pans, and eases between them. `--crop-budget` is the most it may zoom in (1.10 by default). A bigger budget gives a
smoother move and a tighter picture.

In a close-up the performer can fill the frame, and holding *them* still makes the background shake. If that happens, use
`--track-region edges` to follow the edges of the picture instead.

## Sony gyro

Sony bodies that write `rtmd` metadata record their own motion; `gigsteady probe` says whether a clip has it. Track mode uses
it by default. It carries the path through blackouts and strobes, and tells the camera's movement from the
performer's. Tested on the FX3 and FX30.

Run gyro shots as a batch where you can. A batch calibrates the gyro once per camera file, on the shots that track
well, and uses that for the close-ups that don't. A shot on its own only has itself to calibrate on.

```
gigsteady batch shots.json job/
gigsteady check gyro job/          # is the background steadier than it was? exits 1 if not
```

To re-render a few shots later, reuse the first job's calibration: `gigsteady batch few.json job2/ --gyro-cal-from job/`.

## A batch

`shots.json` is a list. Names must be unique, and `handles` overrides `--handles` for one shot:

```json
[
  {"name": "verse_desk", "src": "/footage/desk.mp4", "in": 5000, "out": 5250},
  {"name": "solo_pit", "src": "/footage/pit.mp4", "in": 3000, "out": 3120, "handles": 0}
]
```

`gigsteady batch shots.json job/` writes:

| Path | What it is |
|---|---|
| `job/outputs/<name>.mov` | the shot |
| `job/outputs/<name>.json`, `.csv` | its report and per-frame correction |
| `job/logs/<name>.log` | what it printed |
| `job/results.csv` | one row per shot |
| `job/gyro_cal/` | the gyro calibrations, one per camera file |

Run it again and only shots that are missing, failed or have changed options are done. A new gigsteady version redoes
them all. The command exits 1 when a shot failed.

`--jobs` sets how many shots run at once (2 by default). Allow about 6 GB of memory for each at 4K.

`gigsteady check shake job/` measures each output against its source from the picture alone. It writes
`job/report/shake_residual.csv`, with a verdict per shot, and exits 1 when an output shakes more than its source.

## Options

These work for `stabilise` and `batch`.

| Option | Default | What it does |
|---|---|---|
| `--mode auto\|lock\|track` | `auto` | hold a fixed camera, smooth a moving one, or decide from the picture |
| `--handles N` | 25 | extra frames at each end, as far as the file allows |
| `--crop-budget X` | 1.10 | track mode: the most it may zoom in |
| `--smoother l1\|gauss` | `l1` | track mode: planned moves, or a plain Gaussian average of the path |
| `--track-region whole\|edges` | `whole` | track mode: follow the whole picture, or only its edges |
| `--zoom X` | from the shake | force the output zoom; too small a value shows mirrored edges |
| `--fuse N` | 4 lock, 0 track | de-blur from up to N frames each side; 0 turns it off |
| `--fuse-denoise X` | 0 | also average equally sharp frames, 0 to 1: less noise, slightly softer |
| `--fuse-contrast X` | 0.4 | how much change counts as movement; lower protects people in haze, repairs less |
| `--no-gyro` | | ignore recorded gyro |
| `--gyro-cal FILE` | | use this calibration, from a batch's `gyro_cal/` |
| `--cpu` | | don't use the GPU |
| `--no-render` | | write only the report and path |
| `--min-free-gb X` | 25 | refuse a render that would leave the output's disk with less |

## Files, disk and memory

4K ProRes 422 HQ takes about 5.5 GB a minute at 25 fps. A render is written as `<name>.partial.mov` and renamed when it is
complete.

A whole range is analysed at once, at about 0.8 GB of memory a minute at 25 fps (2.5 GB for an
upright phone clip, and more at higher frame rates), on top of about 5 GB for the render at 4K.
Stabilise shots, or a song, but not an hour-long recording.

Gyro readings are cached; set `GIGSTEADY_CACHE` to move the cache.

In the `.csv`, `dx_4k` and `dy_4k` are the correction in pixels of a 3840-wide frame, whatever the source's size, and
`matched` is 0 where the frame couldn't be registered and was filled in.
