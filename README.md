# gigsteady

A stabiliser for live-concert footage, on Apple Silicon Macs. It is made for the two cameras a gig gives you trouble with:

- **a fixed camera that shakes**, on a desk, riser or stand the PA moves. gigsteady holds it still and repairs the
  frames that vibration blurred.
- **a handheld camera**, in the photo pit or on stage. gigsteady plans a smooth move inside a crop you set.

It matches on structure instead of brightness, so lights that flip, strobe or sweep don't kick the picture. On Sony files
that carry gyro data it uses that too. Each shot comes out as ProRes 422 HQ at the source's size, frame rate and
timecode, so it drops back into your edit. Outputs have no audio.

**Status: beta.** Read [what it can't do yet](https://github.com/dpovey/gigsteady/blob/main/docs/troubleshooting.md#known-limits) before you rely on it.

## Install

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/) and ffmpeg 7 or later.

```
brew install ffmpeg uv
uv tool install --python 3.12 "gigsteady[gpu] @ git+https://github.com/dpovey/gigsteady"
```

This compiles the Sony gyro reader, which needs [Rust](https://rustup.rs); without Rust, put `GIGSTEADY_NO_GYRO=1` in
front of the command to leave gyro out. `[gpu]` adds PyTorch, which
renders on the Mac's GPU; without it everything runs on the CPU, slower.

## Stabilise a shot

```
gigsteady probe clip.mp4                                        # frame rate, length, timecode, gyro
gigsteady stabilise clip.mp4 -o steady.mov                      # the whole clip
gigsteady stabilise clip.mp4 --in 1200 --out 1350 -o shot.mov   # source frames 1200 to 1349
```

gigsteady decides whether the camera was fixed (*lock mode*) or moving (*track mode*) and prints one line when it is
done. This one is a 159-frame 4K shot (run with `--handles 0`) from a shaking desk camera, rendered on a Mac busy with other work:

```
shot.mov: lock zoom 1.025 matched 100% fusion {'frames': 159, 'fused': 42, 'pairs': 105} in 438s
```

`zoom` is how far it cropped in, `matched` the share of frames it could register, and `fused` the number of frames it
de-blurred. Unless you set `--handles`, the output has 25 extra frames at each end for the edit. Beside it are `shot.json`, a report, and
`shot.csv`, the correction for each frame.

For many shots, list them and run a batch. It resumes where it stopped:

```
gigsteady batch shots.json job/        # [{"name": "s1", "src": "clip.mp4", "in": 1200, "out": 1350}, ...]
gigsteady check shake job/             # did each output end up steadier than its source?
```

## Documentation

| | |
|---|---|
| [Guide](https://github.com/dpovey/gigsteady/blob/main/docs/guide.md) | fixed cameras, handheld, Sony gyro, batches, and every option |
| [How it works](https://github.com/dpovey/gigsteady/blob/main/docs/how-it-works.md) | the method, and why it does it that way |
| [Troubleshooting](https://github.com/dpovey/gigsteady/blob/main/docs/troubleshooting.md) | what went wrong and what to change; known limits |
| [DaVinci Resolve](https://github.com/dpovey/gigsteady/blob/main/docs/resolve.md) | experimental: shots from a timeline and back onto it |
| [Changelog](https://github.com/dpovey/gigsteady/blob/main/CHANGELOG.md) · [Contributing](https://github.com/dpovey/gigsteady/blob/main/CONTRIBUTING.md) · [Backlog](https://github.com/dpovey/gigsteady/blob/main/docs/BACKLOG.md) | |

## Licence

MIT. `rust/vendor/telemetry-parser` is © AdrianEddy, MIT or Apache-2.0 (its own licence files). The licences of
the other Rust code in the gyro reader are in `rust/THIRD-PARTY-LICENSES.txt`, which the package includes.
