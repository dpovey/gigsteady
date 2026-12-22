# Changelog

## 0.2.0 (unreleased)

The first public beta.

**Changed**

- Commands are grouped: `gigsteady check` for finished jobs, and the experimental `gigsteady resolve` and `gigsteady dev`. An old
  name tells you the new one.
- `stabilise` does the whole clip when `--in` and `--out` are left out, and shows progress.
- `batch` runs 2 shots at once by default, not 3.
- The disk check covers whichever disk the output goes to, with `--min-free-gb`.
- The path `.csv` gives 4K pixels whatever the source's size. It used to be source pixels under a 4K heading.
- Angle names in `resolve shots` have no default; name yours with `--angles`.

**Fixed**

- GPU de-blur crashed on sizes other than 1080p and 4K.
- Track mode lost a step bigger than about 7 px at 960 px wide (28 px at 4K), and the picture jumped there. Fast pans are now followed.
- `-o` naming the source replaced the source. It is refused.
- Clips with a variable frame rate lost their end. They are refused, with the command that converts them.
- A range too long for the Mac's memory is refused at the start.
- Clips with a rotation tag, such as portrait phone video, came out scrambled.
- Drop-frame timecode is kept. It used to be refused or written as non-drop.
- A long fixed shot no longer needs several copies of itself in memory.
- The CPU de-blur picks the same frames and areas as the GPU one.

**Removed**

- Support for 0.1 job directories and shot lists with `start` and `n`. A batch from 0.1 is redone from the start.
- The OpenFX plugin experiment (branch `archive/ofx-spike`).
