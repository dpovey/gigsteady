"""What a clip is: frame rate (exact), size, codec, timecode, whether it carries Sony rtmd gyro."""
import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache


@dataclass(frozen=True)
class Clip:
    path: str
    width: int
    height: int
    fps: Fraction
    codec: str
    pix_fmt: str
    frames: int | None
    timecode: str | None
    has_rtmd: bool
    rotation: int = 0               # degrees the picture is turned for display; width and height are as displayed
    color_space: str | None = None  # YUV matrix tag (bt709 ...); None when untagged
    color_range: str | None = None  # "pc" (full) or "tv" (video); None when untagged
    varies: bool = False            # variable frame rate: frame numbers don't say when a frame was shot

    def describe(self) -> str:
        n = self.frames
        rows = {"size": f"{self.width}x{self.height}" + (f" (turned {self.rotation} degrees)" if self.rotation else ""),
                "rate": f"{float(self.fps):.5g} fps" + (", variable" if self.varies else ""),
                "length": f"{n} frames, {n / float(self.fps):.1f} s" if n else "unknown: give --out",
                "codec": f"{self.codec} {self.pix_fmt}, {self.color_space or 'no colour tag'}",
                "timecode": self.timecode or "none",
                "gyro": "Sony (rtmd)" if self.has_rtmd else "none"}
        return "\n".join([self.path, *(f"  {k:<9} {v}" for k, v in rows.items())])


@lru_cache(maxsize=64)
def probe(path: str) -> Clip:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    v = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    if v is None:
        raise ValueError(f"{path} has no video")
    fps = Fraction(v.get("r_frame_rate") or v["avg_frame_rate"])
    tc = v.get("tags", {}).get("timecode") or info.get("format", {}).get("tags", {}).get("timecode")
    for s in info["streams"]:
        tc = tc or s.get("tags", {}).get("timecode")
    frames = int(v["nb_frames"]) if v.get("nb_frames", "").isdigit() else None
    if frames is None and "duration" in info.get("format", {}):
        frames = int(round(float(info["format"]["duration"]) * fps))
    lasts = float(v.get("duration") or 0) * fps      # frames that would fill the time at a constant rate
    varies = bool(v.get("nb_frames", "").isdigit() and lasts and abs(lasts - frames) > max(2, 0.01 * frames))
    rtmd = any(s.get("codec_tag_string") == "rtmd" for s in info["streams"])
    cs = v.get("color_space") if v.get("color_space") not in (None, "unknown", "reserved") else None
    cr = v.get("color_range") if v.get("color_range") in ("pc", "tv") else None
    turned = next((int(d["rotation"]) % 360 for d in v.get("side_data_list", []) if "rotation" in d), 0)
    w, h = int(v["width"]), int(v["height"])
    if turned % 180 == 90:          # ffmpeg turns the picture upright as it decodes
        w, h = h, w
    return Clip(path, w, h, fps, v["codec_name"], v.get("pix_fmt", ""), frames, tc, rtmd,
                turned, cs, cr, varies)


def count_frames(path: str) -> int:
    """Frames in the file, counted packet by packet: exact where the container's own count may not be."""
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0])
