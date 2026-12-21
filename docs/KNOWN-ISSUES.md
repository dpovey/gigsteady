# Known issues

## De-blur ghosts moving people seen through haze (found 2026-11-03, shipped in good 4 u; mitigated in 0.1.3)

**What:** in lock mode with vibration de-blur, a moving person can be blended in from a neighbouring frame, leaving
a faint doubled outline. Seen by Dean on good 4 u, SD_rec155859 (record 155860 on the Sydney final cut; drummer and
singer behind stage haze) and "a few other frames". Shipped as is.

**Evidence** (`work/artefact_155859/`, not in git): `trio.png` = camera original | gigsteady v0.1.2 output | Render in
Place (graded), drummer region at 1:1, record frame 155860 (source 3O1A7144.MP4 frame 65900, output frame 26). `trio2.png`
= original | output | same shot re-rendered with `--fuse 0`: the doubling is gone with de-blur off, so de-blur causes it.
That shot fused 56 of 155 frames.

**Dean's marks (2026-11-03):** ghost visible at 01:43:54:10 and :11 (strong) and :16, :17, :18 (faint). De-blur
blended exactly the run :10 to :18 (output frames 26-34; fused vs `--fuse 0` differs on those 9 and is identical
elsewhere, `work/artefact_155859/ghost_metric.csv`). The unmarked :12 to :15 change about as much (mean |d| 1.6-2.6 vs
1.4-2.7 10-bit codes in the drummer/singer region) and still-frame crops show doubling there too
(`fused_2468.png`: :11 | :13 | :15 | :17), so the whole fused run is affected and the marks record what reads at
playback speed. A ghost check therefore can't be "how much did fusion change the frame"; it has to detect doubled
edges (structure in the fused frame that lines up with the neighbour's position, not the current frame's).

**Cause:** the moving-area gate (`src/gigsteady/gpu.py:146-149`, same logic in `fuse_cpu.py`) flags a pixel as
moving when the coarse (sigma 8, half-res) difference to a neighbour exceeds `tau` (0.06) of the local *mean*
luminance `L`. Haze raises `L` and lowers the contrast of people behind it, so their motion stays under 6% and they
are fused. The similarity term (same `tau`, same `L`) is lenient for the same reason.

**Fix to build (next version):**
1. Normalise the motion and similarity tests by local *contrast* (local std of luma, or the noise level), not local
   mean, so a low-contrast subject that moves still trips the gate. Calibrate on this shot plus the SD_unstab_308139
   burst (which must keep its 70 → 92 sharpness gain).
2. Use a finer coarse map (sigma 8 at half res is wider than a head at this distance) or add a per-pixel test.
3. Add a ghost check to the regression tests and to timeline QC: compare fused against `--fuse 0` in non-static
   areas and fail on edge doubling.
4. Until then: on hazy shots with people moving, `--fuse 0` (lock-off without de-blur) avoids it.

**Mitigation in 0.1.3:** a second moving-area test normalised by local contrast (`--fuse-contrast`, default 0.4;
`gpu.py`/`fuse_cpu.py`). Measured with `eval/ghost_check.py` on SD_rec155859 (people box, de-blurred frames, 10-bit
codes) and the SD_unstab_308139 burst (sharpness of frames 122-123, un-de-blurred 67/67):

| fuse-contrast | ghost max | ghost mean | burst 122-123 |
|---|---|---|---|
| 0 (0.1.2 behaviour) | 10.3 | 2.3 | 86 / 88 |
| 0.5 | 1.5 | 0.7 | 86 / 88 |
| **0.4 (default)** | **1.3** | **0.5** | **86 / 88** |
| 0.35 | 1.0 | 0.4 | 85 / 70 |
| 0.25 | 0.65 | 0.2 | 70 / 67 |

Both shots are regression tests (`tests/regress/test_reference_shots.py`). One knob can't separate the two cases
fully: below 0.4 the burst repair goes. Still open: a per-pixel doubled-edge test (items 2 and 3 above), and checking
whether the remaining ~1 code on frames 62-64/72-74 of SD_rec155859 is faint ghosting or legitimate repair of the
drum kit inside the box.

## Track mode pins a close-up subject and moves the background; held frames keep their motion blur (found 2026-12-06, shipped in When You Were Young)

**What:** on a delivered song video (When You Were Young), the editor felt "some stabilised shots had some
ghosting, or the frame-to-frame movement was unusual". Job `wywy_v1` (v0.1.3, track mode, CAM A roaming
handheld, Sony rtmd gyro + IBIS, 1/50 s exposure, 8.9 ms readout). Investigation files sit under the job directory
in `investigate_2026-12-06/` (README there).

**Not the cause:**
- De-blur: these shots weren't fused (track mode, `fusion None`), so the 0.1.3 haze ghost can't occur.
- Resolve: the Render in Place files and the delivered render show the gigsteady output frame for frame (high-pass
  NCC against the same output frame at least 0.979; neighbour-frame blend weight at most 0.09). No retime, blend or offset.
- Rolling shutter: the predicted frame-to-frame change in lean is at most 2.3 px at 4K. The readout is fast.

**Cause:** in a close-up (a guitar or crowd filling the frame), the picture tracker locks onto the subject, not the
camera. The camera's real motion, from gyro + IBIS calibrated on the job's three well-tracked shots (pooled R2 0.87 /
0.92, same lens), shows it (`gigsteady eval gyro-cross`, first as `eval/gyro_cross.py`; shake = residual after a sigma-3 smoothing, 4K px):

| shot | gyro in job | background shake as shot → output | held subject shake in output | tracker vs gyro error, p95 per step | blur-without-motion frames |
|---|---|---|---|---|---|
| A_rec105549 singer | used | 7.1 → 1.4 | 2.2 | 7 | 4 |
| A_rec107240 guitar close-up | rejected (R2 0.42) | **10.2 → 16.6** | 0.7 | **48** | **25** |
| A_rec108296 crowd | used | 33 → 13 | 13 | 24 | 5 |
| A_rec109007 singer | used | 9.4 → 1.8 | 3.3 | 9 | 5 |
| A_rec109474 guitar (disabled by editor) | used (R2 0.64, 140/209 steps gyro-filled) | 20 → 17 | **27** | **75** | 0 |
| A_rec110018 singer | rejected (R2 0.38) | 2.3 → 4.4 (low signal, cross R2 0.23) | 0.0 | 10 | 0 |

- **With the gyro rejected, the shot is stabilised on the picture alone, which follows the subject.** A_rec107240
  holds the guitar still and moves the background (mic stand, wall, lights) 63% more than the camera did.
- **When the gyro calibration is marginal, the fusion follows neither the subject nor the camera.** The complementary
  filter takes the slow part from the picture (the subject) and the fast part from the gyro (the camera). In
  A_rec109474 that leaves both shaking, which is why the editor disabled it.
- **The "ghosting" is blur without motion.** At 1/50 s, a frame is smeared by half of that frame's step. When the
  subject is held still, the smear stays but the motion that explained it is gone. A_rec107240 output frames 72-74 show
  the Bigsby and knobs doubled sideways while the guitar sits still
  (`investigate_2026-12-06/sheets/107240_guitar_crop_out72-74_vs_95.jpg`). The 25 flagged frames are record
  107269-107325, about 1:42.8-1:45.0 in the delivered file.

**Fix to build:**
1. Calibrate the gyro once per camera and job, on the shots that track well, instead of on each shot. Then a
   subject-dominated close-up can be judged against the camera's real motion.
2. When the picture path disagrees with the gyro (tracker error p95 over about 20 px a step), don't fall back to
   picture-only. Use a gyro-only path (camera rotation) or leave the shot as shot. Don't fuse on a shot's own
   calibration under R2 0.8.
3. Motion-blur-aware smoothing: don't take out motion that the frame's own blur shows (exposure fraction × step,
   from the rtmd exposure time). Alternatively, cap the correction where the source blur is 8 px or more.
4. QC: run `gigsteady eval gyro-cross <job>` before placing. Fail a shot when background shake in the output is
   above the as-shot figure, when tracker error p95 is over 20 px, or when blur-without-motion frames are over 10%
   of the cut. On this job it fails A_rec107240 and A_rec109474. A_rec110018 is borderline (below the 3 px stabilise
   line anyway, and the gyro signal is weak).

**Fixed in 0.1.4 (fixes 1, 2 and 4; fix 3 is measured and gated, not built):** `batch` calibrates the gyro once per
camera file (`gyro/calib.py`, `<job>/gyro_cal/<file stem>_<hash>.json`). A shot's own calibration is trusted at R2 0.8
and above, not 0.5. Below that, the job calibration is used, and when picture steps differ from it by more than
20 px (95th percentile, 4K) the path is the gyro's alone; under that it is fused on the job calibration (A_rec107240
fused at 17 px, close to the line, so the QC check is what guards it). The job calibration's offset is the
calibrating shots' median, searched only +-6 ms per shot. It assumed one focal length per camera file;
0.1.5 scales it (below). Without a job calibration (standalone `stabilise`, `eval shake`), a shot
whose own fit is R2 0.5-0.8 now runs on the picture alone and loses gyro fill on strobe steps. When a camera file's
calibration changes (a well-tracked shot added), every shot from that file re-runs on resume. Reports carry `gyro_cal`, `disagree_p95_4k` and
`held_blur_frames`. `gigsteady eval gyro-cross <job>` is the QC check. WYWY analysis rerun with 0.1.4
(`wywy_v2check`, analysis only, plus renders of the two close-ups):

| shot | gyro (0.1.3 → 0.1.4) | background shake: as shot / 0.1.3 / 0.1.4 | frame-step jolt: as shot / 0.1.3 / 0.1.4 | held blur: 0.1.3 → 0.1.4 |
|---|---|---|---|---|
| A_rec105549 | used → used | 6.8 / 1.0 / 1.0 | 4.3 / 0.7 / 0.7 | 4% → 4% |
| A_rec107240 | rejected → used (job cal) | 10.2 / **16.6** / 4.5 | 4.2 / **7.7** / 1.1 | **18%** → 1% |
| A_rec108296 | used → used | 32.8 / 12.6 / 12.6 | 16.7 / 3.8 / 3.8 | 8% → 8% |
| A_rec109007 | used → used | 9.4 / 1.6 / 1.6 | 6.2 / 1.1 / 1.1 | 5% → 5% |
| A_rec109474 | used (own R2 0.64) → gyro-only | 19.8 / 16.5 / 10.3 | 12.5 / 11.2 / 2.5 | 0% → 1% |
| A_rec110018 | rejected → used (job cal) | 1.9 / 4.3 / 1.4 | 1.0 / 3.2 / 0.4 | 0% → 0% |

On the 0.1.3 job, `eval gyro-cross` fails A_rec107240 (background worse, held blur 18%). It passes A_rec109474,
whose background was slightly steadier by gyro truth (19.8 → 16.5) but no less jolty (12.5 → 11.2); the editor
disabled that shot on a picture-based jitter check that the guitar dominates. With 0.1.4, a held close-up moves
with the performer as shot (A_rec109474 held content 29 → 30 px) and only the camera's shake is removed.

Fix 3 (motion-blur-aware planning) is not built. Once the path follows the camera, the blur matches the motion
again (held-blur frames 18% → 1% on A_rec107240), so the QC gate on `held_blur_frac` covers it for now.

**Focal length (fixed in 0.1.5):** a zoom lens moved between shots made the job calibration wrong, because the same
camera turn moves the picture in proportion to the focal length. A calibration from 68 mm shots over-corrected 25 mm
shots, and pooling shots at different focal lengths fitted none of them. The calibration now carries the focal length
it was made at, and its pitch and yaw part is scaled per step to the shot's (`gyro/calib.py`). Checked on one FX3 file
(15 shots, 25-68 mm, picture steps against the calibrated gyro):

| | 0.1.4 | 0.1.5 |
|---|---|---|
| pooled fit over 9 shots at 25-68 mm, R2 of dx / dy | 0.59 / 0.52 | 0.93 / 0.93 |
| 68 mm calibration used on four 25 mm shots, R2 | -1.2 to -9.3 | 0.78 to 0.95 |
| a 25 mm shot that needs the job calibration, disagreement p95 | 55 px (gyro-only, wrong scale) | 8 px (fused) |
| 68 mm shots on a 68 mm calibration | | unchanged |

Not settled: scaling while the lens is zooming. The picture tracker matches few steps then, so only 16 could be
compared (at the frame centre, without roll: R2 -1.1 not scaled, 0.2 scaled). A shot's own fit still takes one focal length for the whole shot.
The focal length comes from `gs-gyro`: rebuild it. With an older build, or a calibration file from before 0.1.5,
nothing is scaled; a message says so when the build is the cause, and a report whose shot ran unscaled says
`focal_ratio: unknown`. After the rebuild, a resumed batch adds the focal length to its cached fits and redoes those shots.

The calibration pass decodes every shot once more. The WYWY analysis batch took 842 s for 6 shots at
`--jobs 3`, against about 60 s analysis per shot before, measured while other jobs shared the CPU.

## Track mode follows a close subject on cameras without gyro; the shake metric read planned eases as jitter (found 2026-12-11)

**What:** on one 2026 job (gigsteady 0.1.4, 20 outputs, 18 photo pit shots on a camera with no gyro), every output
improved, but three pit close-ups kept 5.3-5.4 px of `jitter_rms` against 0.97-2.9 px for the others.

**Cause, part 1 (the measure):** `jitter_rms` is the path minus a sigma-2 Gaussian, which also reads curvature. The L1
planner makes constant-acceleration eases in and out of a move, and the Gaussian reads 1 px/frame^2 as 2 px of jitter.
On the three shots the planned path itself scored 2.6-4.4 px Gaussian but 1.1-1.3 px through a local quadratic fit
(`jitter_hf`), and 0.02-0.3 px on two well-gained shots. Part of the "weak gain" was the instrument.

**Cause, part 2 (the tracker):** track mode matches the textured 40% of the whole frame, which on a close-up is the
performer. On the residual check (`gigsteady eval shake --job`), the whole frame and a ring along the edges disagree
by 4.8-11.9 px at shake frequencies on the three shots' source (under 2 px on the well-gained ones). The correction
follows the subject, and the edges keep shaking: judged on the edges, 14.4 -> 8.4, 10.6 -> 8.4 ("no gain") and
10.1 -> 4.6 px `jitter_hf`, where the whole frame reads 8.9 -> 2.8, 10.1 -> 4.4 and 11.4 -> 4.1. The disagreement is
performer motion or the parallax of a close subject against the stage; the picture alone can't tell which.

**What changed:** `jitter_hf` beside `jitter_rms` (the stabilise rule still uses `jitter_rms`, on which the labels
rest), and the residual check, which judges a shot on its edges when the two disagree by 2 px or more.
`--track-region edges` makes track mode match only the edge ring. On the three shots, planning on the edges was
predicted (from the analysis, not rendered) to hold the edges to 0.2-0.6 px `jitter_hf`, with the subject then moving
as shot by 3.6-7.4 px. It is opt-in: whether a held background with a moving performer looks better than the reverse
needs the editor's A/B on these shots. With Sony gyro, the 0.1.4 gyro-only route already handles close-ups. The batch gyro
calibration still fits whole-frame steps.

## Path CSV columns `dx_4k`/`dy_4k` are source px, not 4K px (found 2026-12-06, pre-existing)

`pipeline.path_csv` writes the correction times width/960, so on a 1920-wide source the "4K" columns are HD px.
`eval gyro-cross` rescales them. `eval/parity.py`, `eval/pick_ab.py` and the regression tests read them as 4K px,
which halves their figures on HD sources. The fix: write true 4K px, or rename the columns. Not fixed yet.
