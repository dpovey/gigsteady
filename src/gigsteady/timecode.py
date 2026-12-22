"""SMPTE timecode to frame counts and back, drop-frame included. Stdlib only (Resolve's own Python runs it too).

Drop-frame (written with ";" before the frames, at 29.97 fps and its multiples) skips the first 2 frame numbers (4 at
59.94, 8 at 119.88) of every minute except each tenth, so the clock stays with real time. No picture frames are dropped, only numbers.
"""
from fractions import Fraction


def _nominal(fps) -> int:
    return round(float(Fraction(fps)))


def is_drop(tc: str) -> bool:
    return ";" in tc


def _skip(base: int) -> int:
    """Numbers skipped a minute; 0 at rates that have no drop-frame, whatever the file's timecode says."""
    return base // 15 if base % 30 == 0 else 0


def to_frames(tc: str, fps) -> int:
    base = _nominal(fps)
    h, m, s, f = (int(x) for x in tc.replace(";", ":").split(":"))
    n = ((h * 60 + m) * 60 + s) * base + f
    if is_drop(tc):
        minutes = h * 60 + m
        n -= _skip(base) * (minutes - minutes // 10)
    return n


def from_frames(n: int, fps, drop: bool = False) -> str:
    base = _nominal(fps)
    drop = drop and _skip(base) > 0
    if drop:
        skip = _skip(base)
        minute, ten = 60 * base - skip, 600 * base - 9 * skip
        tens, rest = divmod(n, ten)
        n += 9 * skip * tens + (skip * ((rest - skip) // minute) if rest >= skip else 0)
    s, f = divmod(n, base)
    return f"{s // 3600 % 24:02d}:{s // 60 % 60:02d}:{s % 60:02d}{';' if drop else ':'}{f:02d}"
