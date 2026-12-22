"""Frame-exact ranged decode and ProRes 422 HQ encode, all through ffmpeg.

Seeking: `-ss` before `-i` is accurate in ffmpeg (it decodes from the previous keyframe and drops frames before the
target). The target is set a quarter frame *before* frame `start`, so rounding of the time can never skip it; the
frames before it are dropped by ffmpeg because their timestamps are earlier still. Tested against sequential decode
(tests/unit/test_io.py) at 25 and 29.97 fps, H.264 and HEVC.

Hardware decode (VideoToolbox) is used for HEVC only: it fails on Sony 4K H.264 ("hardware accelerator failed to
decode picture" on every frame), so H.264 decodes in software.
"""
import queue
import subprocess
import sys
import threading
from collections.abc import Iterator

import numpy as np

from .colour import rgb48_to_yuv422p10, yuv422p10_to_rgb48
from . import timecode
from .probe import Clip, probe


def hw_args(clip: Clip) -> list[str]:
    return ["-hwaccel", "videotoolbox"] if clip.codec == "hevc" else []


def seek_args(clip: Clip, start: int) -> list[str]:
    if start <= 0:
        return []
    t = (start - 0.25) / clip.fps
    return ["-ss", f"{float(t):.6f}"]


def _input(clip: Clip, start: int, n: int) -> list[str]:
    return ["ffmpeg", "-nostdin", "-v", "error", *hw_args(clip), *seek_args(clip, start), "-i", clip.path,
            "-map", "0:v:0", "-frames:v", str(n)]


def analysis_size(clip: Clip, width: int = 960) -> tuple[int, int]:
    h = int(round(clip.height * width / clip.width / 2)) * 2
    return width, h


def decode_gray(path: str, start: int, n: int, width: int = 960) -> np.ndarray:
    """Frames [start, start+n) as (n, h, w) uint8 luma at analysis size."""
    clip = probe(path)
    w, h = analysis_size(clip, width)
    out = np.empty((n, h, w), np.uint8)       # read in place: a long shot is held once, not twice
    buf, got = memoryview(out).cast("B"), 0
    cmd = [*_input(clip, start, n), "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as dec:
        while got < len(buf) and (k := dec.stdout.readinto(buf[got:])):
            got += k
    if dec.returncode:
        raise subprocess.CalledProcessError(dec.returncode, cmd)
    return out[:got // (w * h)]


MATRICES = {"bt709": "bt709", "smpte170m": "smpte170m", "bt470bg": "bt470bg", "bt2020nc": "bt2020", "bt2020c": "bt2020"}


def rgb_in_filter(clip: Clip) -> str:
    """YUV -> 16-bit RGB with the clip's own matrix and range, stated explicitly: left to itself the converter can
    use BT.601 on one side and the tag on the other (a measured 3.6-code luma / 2.6-code V shift on Canon HEVC)."""
    m = MATRICES.get(clip.color_space or "", "bt709" if clip.height >= 720 else "smpte170m")
    r = "pc" if clip.color_range == "pc" else "tv"
    return f"scale=in_color_matrix={m}:in_range={r},format=rgb48le"


def read_rgb48(path: str, start: int, n: int, prefetch: int = 4) -> Iterator[np.ndarray]:
    """Frames [start, start+n) as (H, W, 3) uint16 RGB at full size, decoded on a background thread.
    Raises if the decoder delivers fewer than n frames."""
    clip = probe(path)
    # 10-bit 4:2:2 BT.709 (the Canon/Sony cameras): take the planes as they are and convert exactly here;
    # anything else goes through ffmpeg's converter with the matrix and range stated
    exact = clip.pix_fmt == "yuv422p10le" and (clip.color_space or "bt709") == "bt709"
    size = clip.width * clip.height * (4 if exact else 6)
    conv = ["-pix_fmt", "yuv422p10le"] if exact else ["-vf", rgb_in_filter(clip)]
    dec = subprocess.Popen([*_input(clip, start, n), *conv, "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop = threading.Event()

    def put(item) -> bool:  # gives up when the consumer has gone, so the thread never blocks forever
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False

    def reader():
        try:
            for j in range(n):
                b = dec.stdout.read(size)
                if len(b) < size:
                    put(RuntimeError(f"decoder ended at frame {j} of {n} ({path} @ {start})"))
                    return
                if not put(yuv422p10_to_rgb48(b, clip.width, clip.height, clip.color_range == "pc") if exact
                           else np.frombuffer(bytearray(b), np.uint16).reshape(clip.height, clip.width, 3)):
                    return
            put(None)
        finally:
            dec.stdout.close()

    threading.Thread(target=reader, daemon=True).start()
    try:
        while (f := q.get()) is not None:
            if isinstance(f, Exception):
                raise f
            yield f
    finally:
        stop.set()
        dec.kill() if dec.poll() is None else None
        dec.wait()


_encoder_ok: dict[str, bool] = {}


def usable_encoder(encoder: str) -> str:
    """`encoder` if ffmpeg can open it here, else the software prores_ks (said once per process). Hardware ProRes
    needs Apple silicon's media engine: virtual Macs and ffmpeg builds without VideoToolbox lack it."""
    if encoder != "prores_videotoolbox":
        return encoder
    if encoder not in _encoder_ok:
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=0.04",
                            "-pix_fmt", "p210le", "-c:v", encoder, "-profile:v", "hq", "-f", "null", "-"],
                           capture_output=True)
        _encoder_ok[encoder] = r.returncode == 0
        if r.returncode:
            print(f"encode: {encoder} is not available here; using prores_ks (software, slower)", file=sys.stderr)
    return encoder if _encoder_ok[encoder] else "prores_ks"


class ProResWriter:
    """ProRes 422 HQ (VideoToolbox, else prores_ks), 10-bit 4:2:2 BT.709 video range (tagged), fed 16-bit RGB on a background thread;
    the RGB -> Y'CbCr conversion is done exactly in gigsteady.colour, ffmpeg only repacks and encodes.
    Writes to `out` directly; callers write to a .partial name and rename on success."""

    def __init__(self, out: str, width: int, height: int, fps, timecode: str | None = None, prefetch: int = 4,
                 encoder: str = "prores_videotoolbox"):
        encoder = usable_encoder(encoder)
        fps_s = f"{fps.numerator}/{fps.denominator}" if hasattr(fps, "numerator") else str(fps)
        tc = ["-timecode", timecode] if timecode else []
        prof = ["-profile:v", "hq"] if encoder == "prores_videotoolbox" else ["-profile:v", "3"]
        self.proc = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-s", f"{width}x{height}",
             "-r", fps_s, "-colorspace", "bt709", "-color_range", "tv", "-i", "-",
             "-pix_fmt", "p210le" if encoder == "prores_videotoolbox" else "yuv422p10le", "-c:v", encoder, *prof,
             "-colorspace", "bt709", "-color_range", "tv", *tc, "-y", out],
            stdin=subprocess.PIPE)
        self.q: queue.Queue = queue.Queue(maxsize=prefetch)
        self.err: Exception | None = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        self.count = 0

    def _run(self):
        while (f := self.q.get()) is not None:
            try:
                self.proc.stdin.write(rgb48_to_yuv422p10(f))  # exact BT.709 video range (gigsteady.colour)
            except Exception as e:  # keep draining so put() never blocks forever
                self.err = e

    def write(self, frame: np.ndarray) -> None:
        if self.err:
            raise self.err
        self.q.put(frame)
        self.count += 1

    def close(self) -> None:
        self.q.put(None)
        self.t.join()
        try:
            self.proc.stdin.close()
        except BrokenPipeError as e:  # encoder already died: keep its return code
            self.err = self.err or e
        rc = self.proc.wait()
        if self.err or rc != 0:
            raise RuntimeError(f"encoder failed (rc={rc}): {self.err}")


def output_timecode(clip: Clip, first_frame: int) -> str | None:
    """Timecode of source frame `first_frame` (the first frame written), from the clip's start timecode; drop-frame
    stays drop-frame."""
    if not clip.timecode:
        return None
    first = timecode.to_frames(clip.timecode, clip.fps) + first_frame
    return timecode.from_frames(first, clip.fps, timecode.is_drop(clip.timecode))
