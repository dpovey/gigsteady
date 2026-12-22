# Contributing

```
git clone https://github.com/dpovey/gigsteady && cd gigsteady
uv sync --extra gpu
(cd rust/gs-gyro && cargo build --release)            # Sony gyro reader; needs Rust
uv run pytest                                        # made-up clips only, no footage needed
```

A bug report is most useful with the output's `.json` report, the result of `gigsteady probe`, and what you saw at which frame.
Please don't attach footage you don't have the band's permission to share.

For a code change:

- Add a test that fails without it. `tests/unit/test_render.py` shows how to make a shaking clip in a few lines.
- If it can change the picture, say on what footage you compared before and after.
- Keep people's names, show names and paths on your machine out of the code. A test checks for paths.

Some tests need recordings that aren't public. They skip without them.

- `records` tests read measurements of real shows, from `$GIGSTEADY_RECORDS`.
- `footage` tests (`uv run pytest -m footage`) read camera files, from the folders named in `tests/regress/media.py`.

| Where | What |
|---|---|
| `src/gigsteady/pipeline.py` | one shot, start to finish: start reading here |
| `lock.py`, `track.py`, `register.py`, `prep.py` | matching |
| `paths.py`, `warp.py` | the planned path and the crop |
| `fusion.py`, `fuse_cpu.py`, `gpu.py` | de-blur: the decisions, then each backend |
| `gyro/`, `rust/` | Sony gyro |
| `resolve/`, `scripts/` | DaVinci Resolve (experimental) |
| `eval/` | checks behind `gigsteady check`, `resolve` and `dev` |
