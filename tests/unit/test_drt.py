"""gigsteady.resolve.drt: the offline .drt patch that gives overlay clips their RiP clips' interpretation. The
archive is synthetic: a zip whose pool XML and clip blobs have the shape Resolve writes."""
import zipfile

import pytest

from gigsteady.resolve import drt


def _clip_hex(folder, name):
    body = drt.pb_encode([(1, "b", str(folder).encode()), (2, "b", name.encode()), (3, "v", 7), (4, "d", 25.0)])
    return drt.blob_join(b"\x00\x00\x00\x02", [(0x80, body)]).hex()


def _clip(dbid, uid, name, folder, rad):
    return (f'<Sm2MpVideoClip DbId="{dbid}"><Name>{name}</Name><UniqueMediaPoolItemId>{uid}</UniqueMediaPoolItemId>'
            f"<Video><Element><Clip>{_clip_hex(folder, name)}</Clip><Radiometry>{rad}</Radiometry></Element></Video>"
            "</Sm2MpVideoClip>")


def _archive(tmp_path):
    media = tmp_path / "outputs"
    media.mkdir()
    (media / "A_100.mov").write_bytes(b"overlay pixels")
    renders = tmp_path / "renders"
    renders.mkdir()
    (renders / "Clip - Angle A Render 12.mov").write_bytes(b"rip pixels")
    pool = ('<?xml version="1.0"?><SyncDb::Folder><Name>Master</Name>'
            + _clip("db-rip", "uid-rip", "Clip - Angle A Render 12.mov", renders, "RAD-DWG-DI")
            + _clip("db-ov", "uid-ov", "A_100.mov", media, "RAD-709")
            + "</SyncDb::Folder>")
    src = tmp_path / "scratch.drt"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr(drt.POOL, pool)
        z.writestr("SeqContainer/tl.xml", '<Seq><Item Clip="db-ov"/><Item Clip="db-rip"/></Seq>')
        z.writestr("thumb.bin", b"\x00\x01")
    return src, media


def test_protobuf_and_blob_round_trip():
    f = [(1, "b", b"/x"), (2, "v", 300), (3, "d", 1.5), (4, "f", 2.0), (5, "v", -1)]
    assert drt.pb_parse(drt.pb_encode(f)) == [(1, "b", b"/x"), (2, "v", 300), (3, "d", 1.5), (4, "f", 2.0),
                                              (5, "v", (1 << 64) - 1)]
    raw = drt.blob_join(b"VERS", [(0x80, b"abc"), (None, b"")])
    assert drt.blob_split(raw) == (b"VERS", [(0x80, b"abc"), (None, b"")])
    with pytest.raises(ValueError, match="marker"):
        drt.blob_split(b"VERS" + (2).to_bytes(4, "big") + b"\x7fz")


def test_patch_gives_the_overlay_the_rip_interpretation_and_a_di_file(tmp_path):
    src, media = _archive(tmp_path)
    dst = tmp_path / "patched.drt"
    done = drt.patch_archive(src, dst, [("Clip - Angle A Render 12.mov", "A_100.mov")])
    assert done[0]["di_file"] == str(media / "A_100_DI.mov")
    assert (media / "A_100_DI.mov").read_bytes() == b"overlay pixels"
    with zipfile.ZipFile(dst) as z:
        pool = z.read(drt.POOL).decode()
        tl = z.read("SeqContainer/tl.xml").decode()
        assert z.read("thumb.bin") == b"\x00\x01"
    root = drt._xml(pool)
    clips = {c.findtext("Name"): c for c in root.iter("Sm2MpVideoClip")}
    ov = clips["A_100.mov"]
    assert ov.findtext("Video//Radiometry") == "RAD-DWG-DI"
    assert drt.clip_file(ov.findtext("Video//Clip")) == media / "A_100_DI.mov"
    assert ov.attrib["DbId"] != "db-ov" and ov.findtext("UniqueMediaPoolItemId") != "uid-ov"
    assert f'Clip="{ov.attrib["DbId"]}"' in tl and 'Clip="db-rip"' in tl         # the timeline follows the new id
    rip = clips["Clip - Angle A Render 12.mov"]                                     # the RiP clip is untouched
    assert rip.attrib["DbId"] == "db-rip" and rip.findtext("Video//Radiometry") == "RAD-DWG-DI"


def test_patch_never_overwrites_and_checks_an_existing_copy(tmp_path):
    src, media = _archive(tmp_path)
    dst = tmp_path / "patched.drt"
    dst.write_text("x")
    with pytest.raises(FileExistsError):
        drt.patch_archive(src, dst, [("Clip - Angle A Render 12.mov", "A_100.mov")])
    dst.unlink()
    (media / "A_100_DI.mov").write_bytes(b"something else entirely")
    with pytest.raises(ValueError, match="different size"):
        drt.patch_archive(src, dst, [("Clip - Angle A Render 12.mov", "A_100.mov")])
    with pytest.raises(ValueError, match="expected 1"):
        drt.patch_archive(src, tmp_path / "p2.drt", [("missing.mov", "A_100.mov")])


def test_a_di_copy_older_than_its_overlay_stops(tmp_path):
    import os
    src, media = _archive(tmp_path)
    di = media / "A_100_DI.mov"
    di.write_bytes(b"overlay pixels")              # same size, from before a re-render
    os.utime(di, (1, 1))
    with pytest.raises(ValueError, match="older"):
        drt.patch_archive(src, tmp_path / "p.drt", [("Clip - Angle A Render 12.mov", "A_100.mov")])


def test_radiometry_with_xml_entities_is_matched_and_written_escaped(tmp_path):
    src, media = _archive(tmp_path)
    with zipfile.ZipFile(src) as z:
        pool = z.read(drt.POOL).decode().replace("RAD-DWG-DI", "RAD &amp; DI")
    src2 = tmp_path / "s2.drt"
    with zipfile.ZipFile(src2, "w") as z:
        z.writestr(drt.POOL, pool)
    dst = tmp_path / "p.drt"
    drt.patch_archive(src2, dst, [("Clip - Angle A Render 12.mov", "A_100.mov")])
    with zipfile.ZipFile(dst) as z:
        out = z.read(drt.POOL).decode()
    assert out.count("<Radiometry>RAD &amp; DI</Radiometry>") == 2
    assert drt._xml(out) is not None
