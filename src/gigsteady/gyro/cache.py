"""Per-file cache of a camera file's motion metadata, filled in 2-minute chunks by rust/gs-gyro.

gs-gyro parses only the rtmd samples in the range it is given (patched telemetry-parser, rust/README), so memory
is bounded: ~1 GB peak on the 100-min FX30 file (fixed header/footer buffers), where a whole-file parse peaked at
24 GB. Each chunk is dumped with 2 s of overlap and trimmed to its own span, so chunks join without duplicates.
A shot only fills the chunks it needs. Chunk files: <cache>/<stem>-<size>-<mtime>/<k>.{imu,ibis,frames,focal}
(f64 rows; layouts in rust/gs-gyro/src/main.rs). focal (0.1.5) is a file of its own, so older versions sharing the
cache still read theirs; a chunk cached without it gets that file added. A gs-gyro built before it gives no focal
length: load() then returns no focal rows, and the gyro is used without it.
"""
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

CHUNK_MS = 120_000
PAD_MS = 2_000
COLS = {"imu": 7, "ibis": 6, "frames": 4}
FOCAL = {"focal": 2}      # optional: see above
_focal_ok: dict[str, bool] = {}   # per gs-gyro binary, asked once per process
PACKAGED = Path(__file__).resolve().parents[1] / "_bin" / "gs-gyro"       # shipped in the wheel (hatch_build.py)
CHECKOUT = Path(__file__).resolve().parents[3] / "rust/gs-gyro/target/release/gs-gyro"   # a source checkout


def gs_gyro() -> Path:
    """The gs-gyro binary: $GIGSTEADY_GS_GYRO, else the one in the installed package, else the checkout's build."""
    if "GIGSTEADY_GS_GYRO" in os.environ:
        p = Path(os.environ["GIGSTEADY_GS_GYRO"])
        if not p.exists():
            raise FileNotFoundError(f"GIGSTEADY_GS_GYRO={p} does not exist")
        return p
    for p in (PACKAGED, CHECKOUT):
        if p.exists():
            return p
    raise FileNotFoundError("the gyro reader gs-gyro is missing: this install has no gs-gyro binary. In a source "
                            "checkout, run cargo build --release in rust/gs-gyro; or set GIGSTEADY_GS_GYRO")


def cache_dir(src: str) -> Path:
    st = os.stat(src)
    root = Path(os.environ.get("GIGSTEADY_CACHE", Path.home() / "Library/Caches/gigsteady"))
    return root / "gyro" / f"{Path(src).stem}-{st.st_size}-{int(st.st_mtime)}"


def writes_focal() -> bool:
    """Whether the gs-gyro in use gives the focal length (its usage text lists what it writes); says so once if not."""
    try:
        exe = str(gs_gyro())
        if exe not in _focal_ok:
            r = subprocess.run([exe], capture_output=True, text=True, timeout=20)
            _focal_ok[exe] = ".focal" in r.stderr
            if not _focal_ok[exe]:
                print(f"gyro: {exe} gives no focal length; rebuild it (cargo build --release in rust/gs-gyro)",
                      file=sys.stderr, flush=True)
        return _focal_ok[exe]
    except (OSError, subprocess.SubprocessError):
        return False


def _ensure_chunk(src: str, d: Path, k: int) -> None:
    if not all((d / f"{k}.{e}").exists() for e in COLS):
        _dump_chunk(src, d, k, {**COLS, **FOCAL} if writes_focal() else COLS)
    elif not (d / f"{k}.focal").exists() and writes_focal():
        try:
            _dump_chunk(src, d, k, FOCAL)
        except (OSError, subprocess.CalledProcessError) as e:   # what is cached still works without the focal length
            print(f"gyro: no focal length for {Path(src).name} chunk {k} ({type(e).__name__})", file=sys.stderr, flush=True)


def _dump_chunk(src: str, d: Path, k: int, cols: dict[str, int]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    t0, t1 = k * CHUNK_MS, (k + 1) * CHUNK_MS
    tmp = d / f"{k}.{os.getpid()}-{threading.get_ident()}.tmp"     # shots running in parallel may fill the same chunk
    try:
        subprocess.run([str(gs_gyro()), src, str(tmp), "--range", str(max(0, t0 - PAD_MS)), str(t1 + PAD_MS)],
                       check=True, capture_output=True)
        for e, c in cols.items():
            a = np.fromfile(f"{tmp}.{e}", "<f8").reshape(-1, c)
            a = a[(a[:, 0] >= t0) & (a[:, 0] < t1)]
            a.astype("<f8").tofile(f"{tmp}.{e}.part")
            os.replace(f"{tmp}.{e}.part", d / f"{k}.{e}")
    finally:
        for f in d.glob(f"{tmp.name}.*"):
            f.unlink(missing_ok=True)


def load(src: str, t0_ms: float, t1_ms: float) -> dict[str, np.ndarray]:
    """IMU, IBIS, frame and focal length rows with timestamps in [t0_ms, t1_ms), dumping missing chunks first."""
    d = cache_dir(src)
    ks = range(int(max(0, t0_ms) // CHUNK_MS), int(t1_ms // CHUNK_MS) + 1)
    for k in ks:
        _ensure_chunk(src, d, k)
    out = {}
    for e, c in {**COLS, **FOCAL}.items():
        a = np.concatenate([np.fromfile(d / f"{k}.{e}", "<f8").reshape(-1, c) if e in COLS or (d / f"{k}.{e}").exists()
                            else np.empty((0, c)) for k in ks])
        out[e] = a[(a[:, 0] >= t0_ms) & (a[:, 0] < t1_ms)]
    return out
