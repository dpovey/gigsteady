"""Timeline item names: the angle a multicam item shows, and the Render in Place rename.

A multicam item is named "<multicam clip> - <angle>". Render in Place replaces the item with a rendered file and
renames it after that file, "<multicam clip> - <angle> Render NN.mov", so a parser that takes the text after the last
" - " as the angle reads "<angle> Render NN.mov" and finds no such angle. `angle_of` strips the rename.
"""
from __future__ import annotations

import re

# " Render 18.mov", " Render 3" (Resolve numbers the renders; the extension is the render format's)
RIP_SUFFIX = re.compile(r"\s+Render\s+\d+(?:\.[A-Za-z0-9]+)?$")

# Short tags used in shot names ("SD_rec210695"); any other angle is its name without spaces.
TAGS = {"Static Desk": "SD", "Photo Pit": "PP"}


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
    return TAGS.get(angle, angle.replace(" ", ""))
