"""Offline edits to a Resolve timeline archive (.drt): no Resolve involved.

Why: an overlay rendered from a Render in Place file must be interpreted the way the RiP file is (its input colour
space and gamma, e.g. DaVinci Wide Gamut / DaVinci Intermediate), or it shows a different picture from the item it
covers. Through the API, SetClipProperty("Input Color Space", ...) sets the gamut but every "Input Gamma" value is
refused (Resolve 21.2.1), so the gamma stays wrong. The route that works:

1. put the overlay clips and their RiP source clips on a scratch timeline and export it as .drt (in Resolve);
2. `patch_archive` (here): in the archive's media pool, give each overlay clip its RiP clip's Radiometry (the input
   interpretation) and point it at a copy of its file named <stem>_DI.mov, with new ids so the import makes a new
   pool item instead of merging with the existing one;
3. import the patched .drt (in Resolve): the pool gains <stem>_DI.mov clips interpreted like the RiP files, which the
   placer then puts on the timeline.

A .drt is a zip of XML documents. The pool is MediaPool/Master/MpFolder.xml; each clip is an <Sm2MpVideoClip> with a
<Name>, a <Radiometry> under <Video>, and a <Clip> holding a hex blob: 4 version bytes, then length-prefixed records
(marker 0x80 raw or 0x81 zstd), whose protobuf body holds the file's folder (field 1) and name (field 2).
"""
from __future__ import annotations

import re
import shutil
import struct
import uuid
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from zipfile import ZipFile

POOL = "MediaPool/Master/MpFolder.xml"


# ---- protobuf (wire format only) -------------------------------------------------------------------------------

def _varint(b: bytes, p: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[p]
        p += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, p


def _enc_varint(n: int) -> bytes:
    if n < 0:
        n += 1 << 64
    out = bytearray()
    while True:
        c = n & 0x7F
        n >>= 7
        if n:
            out.append(c | 0x80)
        else:
            out.append(c)
            return bytes(out)


def pb_parse(b: bytes) -> list[tuple[int, str, object]]:
    """[(field, type, value)]: type 'v' varint, 'd' double, 'f' float, 'b' bytes. Order kept, for a lossless rewrite."""
    p, out = 0, []
    while p < len(b):
        k, p = _varint(b, p)
        f, w = k >> 3, k & 7
        if f == 0:
            raise ValueError("protobuf field 0")
        if w == 0:
            v, p = _varint(b, p)
            out.append((f, "v", v))
        elif w == 1:
            out.append((f, "d", struct.unpack("<d", b[p:p + 8])[0]))
            p += 8
        elif w == 5:
            out.append((f, "f", struct.unpack("<f", b[p:p + 4])[0]))
            p += 4
        elif w == 2:
            n, p = _varint(b, p)
            if p + n > len(b):
                raise ValueError("protobuf length past the end")
            out.append((f, "b", b[p:p + n]))
            p += n
        else:
            raise ValueError(f"protobuf wire type {w}")
    return out


def pb_encode(fields) -> bytes:
    out = bytearray()
    for f, t, v in fields:
        if t == "v":
            out += _enc_varint(f << 3) + _enc_varint(v)
        elif t == "d":
            out += _enc_varint(f << 3 | 1) + struct.pack("<d", v)
        elif t == "f":
            out += _enc_varint(f << 3 | 5) + struct.pack("<f", v)
        elif t == "b":
            out += _enc_varint(f << 3 | 2) + _enc_varint(len(v)) + v
        else:
            raise ValueError(t)
    return bytes(out)


# ---- Resolve's blob framing ------------------------------------------------------------------------------------

def _zstd():
    try:
        import zstandard
    except ImportError as e:      # only compressed records need it
        raise RuntimeError("a compressed (0x81) blob record needs the 'zstandard' package") from e
    return zstandard


def blob_split(raw: bytes) -> tuple[bytes, list[tuple[int | None, bytes]]]:
    p, recs = 4, []
    while p + 4 <= len(raw):
        n = int.from_bytes(raw[p:p + 4], "big")
        p += 4
        rec = raw[p:p + n]
        p += n
        if not rec:
            recs.append((None, b""))
        elif rec[0] == 0x80:
            recs.append((0x80, rec[1:]))
        elif rec[0] == 0x81:
            recs.append((0x81, _zstd().ZstdDecompressor().decompress(rec[1:])))
        else:
            raise ValueError(f"unknown blob record marker {rec[0]:02x}")
    if p != len(raw):
        raise ValueError("trailing bytes in blob")
    return raw[:4], recs


def blob_join(ver: bytes, recs) -> bytes:
    out = bytearray(ver)
    for marker, payload in recs:
        if marker is None:
            body = b""
        elif marker == 0x81:
            body = bytes([marker]) + _zstd().ZstdCompressor().compress(payload)
        else:
            body = bytes([marker]) + payload
        out += len(body).to_bytes(4, "big") + body
    return bytes(out)


# ---- the patch -------------------------------------------------------------------------------------------------

def _xml(text: str):
    # Resolve writes element names with "::" (C++ scopes), which ElementTree can't parse
    return ET.fromstring(re.sub(r"(</?[\w]+)::", r"\1__", text))


def di_path(path: str | Path) -> Path:
    p = Path(path)
    return p.with_name(p.stem + "_DI" + p.suffix)


def clip_file(clip_hex: str) -> Path:
    """The media file a pool clip's <Clip> blob points at."""
    _, recs = blob_split(bytes.fromhex(clip_hex))
    if len(recs) != 1:
        raise ValueError(f"<Clip> blob has {len(recs)} records, expected 1")
    fields = pb_parse(recs[0][1])
    folder = next((v.decode() for f, t, v in fields if (f, t) == (1, "b")), None)
    name = next((v.decode() for f, t, v in fields if (f, t) == (2, "b")), None)
    if folder is None or name is None:
        raise ValueError("<Clip> blob has no folder (field 1) or file name (field 2)")
    return Path(folder) / name


def _retarget(clip_hex: str, new_name: str) -> str:
    ver, recs = blob_split(bytes.fromhex(clip_hex))
    marker, body = recs[0]
    fields = [(f, t, new_name.encode() if (f, t) == (2, "b") else v) for f, t, v in pb_parse(body)]
    return blob_join(ver, [(marker, pb_encode(fields))]).hex()


def patch_archive(source: str | Path, destination: str | Path, pairs, copy=shutil.copyfile) -> list[dict]:
    """Write `destination`, a copy of the .drt `source` in which each overlay clip of `pairs` ((RiP clip name,
    overlay clip name), pool clip names) takes the RiP clip's Radiometry and points at <overlay stem>_DI.<ext>, a copy
    of its file made here (an existing copy of the same size is reused; a different size stops). Never overwrites
    `destination`. A copy older than its overlay (the overlay re-rendered since) stops the patch: remove it and run
    again. Returns [{overlay, rip, file, di_file}]."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"{destination} exists")
    done = []
    with ZipFile(source) as z:
        pool = z.read(POOL).decode()
        nodes = {}
        for el in _xml(pool).iter("Sm2MpVideoClip"):
            nodes.setdefault(el.findtext("Name"), []).append(el)
        ids = []
        for rip_name, ov_name in pairs:
            for nm in (rip_name, ov_name):
                if len(nodes.get(nm, [])) != 1:
                    raise ValueError(f"pool clip {nm!r}: {len(nodes.get(nm, []))} in the archive, expected 1")
            rip, ov = nodes[rip_name][0], nodes[ov_name][0]
            key = f'<Sm2MpVideoClip DbId="{ov.attrib["DbId"]}">'
            if pool.count(key) != 1:
                raise ValueError(f"{ov_name}: clip block not found once")
            begin = pool.index(key)
            end = pool.index("</Sm2MpVideoClip>", begin)
            block = pool[begin:end]
            want, have = rip.findtext("Video//Radiometry"), ov.findtext("Video//Radiometry")
            # findtext unescapes; the raw XML is matched and written escaped
            if not want or not have or block.count(f"<Radiometry>{escape(have)}</Radiometry>") != 1:
                raise ValueError(f"{ov_name}: Radiometry not found once (RiP {bool(want)}, overlay {bool(have)})")
            block = block.replace(f"<Radiometry>{escape(have)}</Radiometry>", f"<Radiometry>{escape(want)}</Radiometry>")
            clip = ov.findtext("Video//Clip")
            before = clip_file(clip)
            after = di_path(before)
            if not before.is_file():
                raise FileNotFoundError(before)
            if after.exists():
                if after.stat().st_size != before.stat().st_size:
                    raise ValueError(f"{after} exists with a different size from {before.name}")
                if after.stat().st_mtime < before.stat().st_mtime:
                    raise ValueError(f"{after} is older than {before.name} (re-rendered since?): remove it and patch again")
            else:
                copy(before, after)
            if block.count(f"<Clip>{clip}</Clip>") != 1:
                raise ValueError(f"{ov_name}: <Clip> not found once")
            block = block.replace(f"<Clip>{clip}</Clip>", f"<Clip>{_retarget(clip, after.name)}</Clip>")
            pool = pool[:begin] + block + pool[end:]
            ids += [(ov.attrib["DbId"], str(uuid.uuid4())),
                    (ov.findtext("UniqueMediaPoolItemId"), str(uuid.uuid4())),
                    (escape(str(before)), escape(str(after)))]
            done.append({"overlay": ov_name, "rip": rip_name, "file": str(before), "di_file": str(after)})
        with ZipFile(destination, "x") as out:
            for m in z.infolist():
                if m.filename.endswith(".xml"):
                    text = pool if m.filename == POOL else z.read(m).decode()
                    for a, b in ids:
                        if a:
                            text = text.replace(a, b)
                    out.writestr(m, text.encode())
                else:
                    out.writestr(m, z.read(m))
    with ZipFile(destination) as check:
        if check.testzip() is not None:
            raise ValueError(f"{destination}: zip check failed")
    return done
