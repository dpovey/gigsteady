import subprocess
from pathlib import Path

import numpy as np
import pytest

from gigsteady.records import records_expected


def pytest_runtest_setup(item):
    """`@pytest.mark.records(path, ...)`: the test reads the author's records (absolute paths from records_path). Skip
    it when any is absent (public CI has none). After the cutover, on a machine with the records checkout, a missing
    record fails instead, so an incomplete copy can't pass as green. Runs after pytest's own skip marks, so a footage
    test without its media still skips."""
    for mk in item.iter_markers("records"):
        if not mk.args:
            pytest.fail("the records marker needs the paths the test reads", pytrace=False)
        gone = [str(p) for p in mk.args if not Path(p).exists()]
        if gone:
            if records_expected():
                pytest.fail(f"record missing from the records checkout: {', '.join(gone)}", pytrace=False)
            pytest.skip(f"records not on this machine: {', '.join(gone)}")

W, H, BITS = 640, 360, 10


def code_frame(k: int) -> np.ndarray:
    """A frame whose index is written as 10 black/white bars (readable after lossy compression)."""
    f = np.full((H, W), 128, np.uint8)
    bw = W // BITS
    for b in range(BITS):
        f[: H // 2, b * bw:(b + 1) * bw] = 235 if (k >> b) & 1 else 16
    return f


def read_code(f: np.ndarray) -> int:
    h, w = f.shape
    bw = w / BITS
    return sum(1 << b for b in range(BITS) if f[: h // 4, int(b * bw + bw / 4):int((b + 1) * bw - bw / 4)].mean() > 128)


@pytest.fixture(scope="session")
def coded_clips(tmp_path_factory) -> dict:
    """Synthetic clips with frame indices burnt in: H.264 25p, H.264 29.97p, HEVC 25p (B-frames, GOP 48)."""
    d = tmp_path_factory.mktemp("coded")
    n = 300
    raw = b"".join(code_frame(k).tobytes() for k in range(n))
    out = {}
    for name, codec, rate in (("h264_25", "libx264", "25"), ("h264_2997", "libx264", "30000/1001"),
                              ("hevc_25", "libx265", "25")):
        p = d / f"{name}.mp4"
        extra = ["-x265-params", "log-level=error:keyint=48:bframes=4"] if codec == "libx265" else ["-g", "48", "-bf", "3"]
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", rate,
                        "-i", "-", "-c:v", codec, *extra, "-pix_fmt", "yuv420p", "-tag:v",
                        "hvc1" if codec == "libx265" else "avc1", "-y", str(p)], input=raw, check=True)
        out[name] = str(p)
    return out
