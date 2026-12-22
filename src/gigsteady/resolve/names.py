"""Timeline item names: the angle a multicam item shows, and the Render in Place rename.

A multicam item is named "<multicam clip> - <angle>". Render in Place replaces the item with a rendered file and
renames it after that file, "<multicam clip> - <angle> Render NN.mov", so a parser that takes the text after the last
" - " as the angle reads "<angle> Render NN.mov" and finds no such angle. `angle_of` strips the rename.
"""
from __future__ import annotations

import re

# " Render 18.mov", " Render 3" (Resolve numbers the renders; the extension is the render format's)
RIP_SUFFIX = re.compile(r"\s+Render\s+\d+(?:\.[A-Za-z0-9]+)?$")


def strip_rip(name: str) -> str:
    """The name without a Render in Place suffix."""
    return RIP_SUFFIX.sub("", name or "")


def is_rip(name: str) -> bool:
    """Was the item rendered in place (its name carries the " Render NN" suffix)?"""
    return bool(RIP_SUFFIX.search(name or ""))


def angle_of(item_name: str) -> str:
    """The angle a multicam item shows, from its name: the text after the last " - ", without a RiP suffix."""
    return strip_rip((item_name or "").split(" - ")[-1])


def shows_angle(item_name: str, angle: str) -> bool:
    """Does an item (RiP-renamed or not) show `angle`? Names end with the angle once the RiP suffix is gone."""
    return bool(angle) and strip_rip(item_name).endswith(angle)


def tag(angle: str) -> str:
    """The angle's short form in shot names: initials for a name of two or more whole words ("Balcony Left" -> "BL",
    so "BL_rec210695"), else the name without spaces ("Cam A" -> "CamA")."""
    words = angle.split()
    if len(words) > 1 and all(w.isalpha() and len(w) > 2 for w in words):
        return "".join(w[0].upper() for w in words)
    return "".join(words)


def item_keys(shots: list[dict]) -> tuple[dict, dict]:
    """({item id: key}, {(record start, end): key}) of the timeline items a shot list covers. The key is the shot's name,
    or "<name>@<record_start>" for each part of a shot merged across a through-edit."""
    by_id, by_range = {}, {}
    for s in shots:
        for p in s.get("parts") or [s]:
            key = f"{s['name']}@{p['record_start']}" if s.get("parts") else s["name"]
            if p.get("item_id"):
                by_id[p["item_id"]] = key
            if p.get("record_start") is not None:
                by_range[(p["record_start"], p.get("item_end", p["record_end"]))] = key
    return by_id, by_range
