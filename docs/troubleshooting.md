# Troubleshooting

Start with the report beside the output, `<name>.json`. `mode`, `matched`, `zoom` and `gyro` explain most results.

## The background shakes while the performer holds still

Track mode followed the performer. This happens in close-ups.

- Try `--track-region edges`.
- On Sony gyro footage, run the shot in a batch with others from the same camera file, so there is a calibration to use.
- `gigsteady check gyro job/` finds these shots in a job; `gigsteady check shake job/` finds them without gyro.

## A blur or double image that doesn't match the movement

The frame was blurred by movement that has since been removed. In track mode the blur stays. The report's
`held_blur_frames` counts such frames on Sony footage. Use a smaller `--crop-budget`, which leaves more of the camera's
movement in, or a faster shutter next time.

## A doubled outline on people in a fixed shot

The de-blur took a slow movement in haze for a still area. Lower `--fuse-contrast` to 0.3, or use `--fuse 0`.
Lower values also repair less: at 0.35 one of our two test shots lost part of its repair.

## A fixed shot came out in track mode

`lock_rejected` says why.

- `moved`: the camera drifted or was nudged by more than 40 px (at 4K). Split the shot at the nudge, or use `--mode lock`.
- `registration`: too few frames matched the reference, often because the shot is nearly black or people fill it.

## The picture jumps at one frame

Look at that frame's `matched` column in the `.csv`. A 0 means it couldn't be registered and was filled in from its
neighbours. A blackout or hard flash during a fast move can do this on a camera without gyro.

## The gyro wasn't used

The report's `gyro` says why. `unavailable: the gyro reader gs-gyro is missing` means it was installed with
`GIGSTEADY_NO_GYRO=1`: reinstall without that, with Rust. `rejected` means the shot didn't fit its own gyro well enough: run it in a batch.

## It is too tight

Lower `--crop-budget`. In lock mode the crop is what the shake needs; one large bump sets it for the whole shot, so
cut the bump out.

## It refuses to start

| Message | What to do |
|---|---|
| `gigsteady needs ffmpeg and ffprobe` | `brew install ffmpeg` |
| `... would leave less than 25 GB` | write to another disk, or lower `--min-free-gb` |
| `prores_videotoolbox is not available here` | nothing: it uses ffmpeg's software encoder, which is slower |
| `... frames at once need about ... GB of memory` | stabilise the clip in parts with `--in` and `--out`, or run fewer `--jobs` |
| `... has a variable frame rate` | make a constant-rate copy with the command it prints; phones often record this way |

## Known limits

- **Apple Silicon only.** Intel Macs, Windows and Linux aren't supported.
- **One movement per frame.** Each frame gets one shift and rotation. Rolling-shutter wobble and
  parallax stay.
- **Gyro is Sony only**, tested on the FX3 and FX30. Scaling for a lens that zooms *during* a shot is not proven.
- **Two lighting states at most** in lock mode. More levels share the nearest one.
- **Haze:** slow movement behind it can still leave a trace after de-blur.
- **Handheld blur isn't repaired.** De-blur works on fixed cameras; `--fuse` in track mode is untested.
- **No audio** in the outputs.
- **A light sweeping over a set that is mostly dark** can be taken for a fast camera move when there is no gyro.
- **Variable frame rate** clips are refused: convert them first.
- **HDR and wide-gamut sources** haven't been tested.
