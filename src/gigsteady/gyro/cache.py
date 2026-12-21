"""Per-file cache of a camera file's motion metadata, filled in 2-minute chunks by rust/gs-gyro.

gs-gyro parses only the rtmd samples in the range it is given (patched telemetry-parser, rust/README), so memory
is bounded: ~1 GB peak on the 100-min FX30 file (fixed header/footer buffers), where a whole-file parse peaked at
24 GB. Each chunk is dumped with 2 s of overlap and trimmed to its own span, so chunks join without duplicates.
A shot only fills the chunks it needs. Chunk files: <cache>/<stem>-<size>-<mtime>/<k>.{imu,ibis,frames,focal}
(f64 rows; layouts in rust/gs-gyro/src/main.rs). focal (0.1.5) is a file of its own, so older versions sharing the
cache still read theirs; a chunk cached without it is dumped again. A gs-gyro built before it gives no focal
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
_no_focal: set[str] = set()   # gs-gyro binaries found not to write it, so they are asked once per process
REPO = Path(__file__).resolve().parents[3]


def gs_gyro() -> Path:
    p = Path(os.environ.get("GIGSTEADY_GS_GYRO", REPO / "rust/gs-gyro/target/release/gs-gyro"))
    if not p.exists():
        raise FileNotFoundError(f"{p} not built: cargo build --release in rust/gs-gyro")
    return p


def cache_dir(src: str) -> Path:
    st = os.stat(src)
    root = Path(os.environ.get("GIGSTEADY_CACHE", Path.home() / "Library/Caches/gigsteady"))
    return root / "gyro" / f"{Path(src).stem}-{st.st_size}-{int(st.st_mtime)}"


def _ensure_chunk(src: str, d: Path, k: int) -> None:
    have = all((d / f"{k}.{e}").exists() for e in COLS)
    if have:
        if (d / f"{k}.focal").exists():
            return
        try:
            if str(gs_gyro()) in _no_focal:
                return
            _dump_chunk(src, d, k)
        except (OSError, subprocess.CalledProcessError) as e:   # what is cached still works without the focal length
            print(f"gyro: no focal length for {Path(src).name} chunk {k} ({type(e).__name__})", file=sys.stderr, flush=True)
        return
    _dump_chunk(src, d, k)


def _dump_chunk(src: str, d: Path, k: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    t0, t1 = k * CHUNK_MS, (k + 1) * CHUNK_MS
    exe = str(gs_gyro())
    tmp = d / f"{k}.{os.getpid()}-{threading.get_ident()}.tmp"     # shots running in parallel may fill the same chunk
    try:
        subprocess.run([exe, src, str(tmp), "--range", str(max(0, t0 - PAD_MS)), str(t1 + PAD_MS)],
                       check=True, capture_output=True)
        for e, c in {**COLS, **FOCAL}.items():
            if e in FOCAL and not os.path.exists(f"{tmp}.{e}"):
                _no_focal.add(exe)
                print(f"gyro: {exe} writes no focal length; rebuild it (cargo build --release in rust/gs-gyro)",
                      file=sys.stderr, flush=True)
                continue
            a = np.fromfile(f"{tmp}.{e}", "<f8").reshape(-1, c)
            a = a[(a[:, 0] >= t0) & (a[:, 0] < t1)]
            a.astype("<f8").tofile(f"{tmp}.{e}.part")
            os.replace(f"{tmp}.{e}.part", d / f"{k}.{e}")
    finally:
        for e in {**COLS, **FOCAL}:
            for f in (f"{tmp}.{e}", f"{tmp}.{e}.part"):
                if os.path.exists(f):
                    os.unlink(f)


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
