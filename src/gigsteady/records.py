"""Where the author's records live: real show measurements and judgements kept out of this public repo.

The recorded test fixtures (boundary pair rows of delivered songs, shot lists, prototype motion paths) and the shake
label file (an editor's stabilise / leave calls beside each cut's numbers) live in a private records repo, read from
`$BOTTB_RECORDS/gigsteady/<path>`; their in-repo paths (MOVED) are untracked and, on the author's machine, links to
that place. Before the cutover they were tracked at those paths. Tests that need them carry the `records` marker and skip when they are absent, so
the suite passes with no records anywhere; the synthetic fixtures in `tests/synthetic/` keep the same rules covered.

After the cutover, on a machine that has the records checkout, a missing record fails its test instead of skipping it
(`records_expected`), so an incomplete copy can't pass as green; only a machine without records skips.

  BOTTB_RECORDS     root of the records checkout (default ~/src/personal/bottb-records)
  RECORDS_CUTOVER   set to 1 to test the post-cutover layout before the constant below is flipped

    python -m gigsteady.records          # the switch, the root, and where each record path resolves
    python -m gigsteady.records --link   # after the cutover: make each absent in-repo record path a link to its records copy
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REPO_NAME = "gigsteady"

# The one cutover switch for this repo. True: records are read from the records checkout (False was the old layout).
RECORDS_CUTOVER = True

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


def records_expected() -> bool:
    """After the cutover on a machine with this repo's records checkout, a missing record is an error, not a skip."""
    return cutover() and (records_root() / REPO_NAME).is_dir()


def link_all() -> list[str]:
    """Make the cutover links: each MOVED path that is absent in this checkout becomes a link to its records copy.
    Never removes or replaces anything; one line per path."""
    out = []
    for rel in MOVED:
        legacy, target = REPO / rel, records_root() / REPO_NAME / rel
        if os.path.lexists(legacy):
            ok = os.path.realpath(legacy) == os.path.realpath(target)
            out.append(f"{rel}\t{'linked' if ok else 'EXISTS, NOT A LINK TO RECORDS'}")
        elif not os.path.lexists(target):
            out.append(f"{rel}\tno records at {target}")
        else:
            legacy.parent.mkdir(parents=True, exist_ok=True)
            legacy.symlink_to(target)
            out.append(f"{rel}\tlink made")
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--link"]:
        if not cutover():
            print("records cutover is off: nothing to link", file=sys.stderr)
            return 1
        lines = link_all()
        print("\n".join(lines))
        return 1 if any("NOT A LINK" in x or "no records" in x for x in lines) else 0
    if args:
        print(__doc__, file=sys.stderr)
        return 2
    print(f"cutover {cutover()}  root {records_root()}  repo {REPO}")
    bad = 0
    for rel in MOVED:
        try:
            p = records_path(rel)
            state = "present" if p.exists() else "absent"
        except StaleRecordsCopy as e:
            p, state = REPO / rel, f"stale: {e}"
        bad += state != "present"
        print(f"{rel}\t{p}\t{state}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
