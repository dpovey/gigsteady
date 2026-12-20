"""Where the author's records live: real show measurements and judgements kept out of this public repo.

The recorded test fixtures (boundary pair rows of delivered songs, shot lists, prototype motion paths) and the shake
label file (an editor's stabilise / leave calls beside each cut's numbers) are moving into a private records repo.
Until the cutover they stay at their in-repo paths (MOVED); after it they are read from
`$BOTTB_RECORDS/gigsteady/<path>`. Tests that need them carry the `records` marker and skip when they are absent, so
the suite passes with no records anywhere; the synthetic fixtures in `tests/synthetic/` keep the same rules covered.

  BOTTB_RECORDS     root of the records checkout (default ~/src/personal/bottb-records)
  RECORDS_CUTOVER   set to 1 to test the post-cutover layout before the constant below is flipped
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REPO_NAME = "gigsteady"

# The one cutover switch for this repo. False: records are read from their in-repo paths (today's layout).
RECORDS_CUTOVER = False

# Record paths, relative to the repo root, that move to the records repo at cutover.
MOVED = ("tests/fixtures", "eval/shake_labels.json")


class StaleRecordsCopy(RuntimeError):
    """A record path still exists in the repo after cutover and is not a link to the records copy."""


def cutover() -> bool:
    return RECORDS_CUTOVER or os.environ.get("RECORDS_CUTOVER") == "1"


def records_root() -> Path:
    return Path(os.environ.get("BOTTB_RECORDS", "~/src/personal/bottb-records")).expanduser()


def records_path(rel: str) -> Path:
    """The path of record `rel` (relative to the repo root, e.g. "tests/fixtures/boundaries").

    Before cutover: <repo>/<rel>. After: $BOTTB_RECORDS/gigsteady/<rel>, and an in-repo copy that is not a link
    into that path raises, so a stale copy never wins silently."""
    if not cutover():
        return REPO / rel
    target = records_root() / REPO_NAME / rel
    _refuse_stale_copy(rel)
    return target


def _refuse_stale_copy(rel: str) -> None:
    """Walk <repo>/<rel> from the top: a link on the way must point at the same place in the records repo; reaching
    an existing file or folder at <rel>, or a moved root that is a real folder, means an in-repo copy is left over."""
    parts = Path(rel).parts
    for i in range(1, len(parts) + 1):
        legacy = REPO.joinpath(*parts[:i])
        if not os.path.lexists(legacy):
            return
        if legacy.is_symlink():
            want = records_root() / REPO_NAME / Path(*parts[:i])
            if os.path.realpath(legacy) == os.path.realpath(want):
                return
            raise StaleRecordsCopy(f"{legacy} is a link to {os.path.realpath(legacy)}, not to {want}")
        if Path(*parts[:i]).as_posix() in MOVED:
            break                                   # a moved root left in place as a real folder
    raise StaleRecordsCopy(f"{REPO / rel} still exists and is not a link to {records_root() / REPO_NAME / rel}; "
                           f"remove the in-repo copy (records live in {records_root()})")
