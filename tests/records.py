"""Recorded fixtures from real shows, which aren't in this repository.

A few tests check against measurements of real footage. Those files are kept in a private checkout at
$GIGSTEADY_RECORDS (or $BOTTB_RECORDS/gigsteady). Without it the tests skip, and `tests/synthetic/` covers the same
rules with made-up data. Where the checkout exists, a missing file fails its test, so a partial copy can't pass.
"""
import os
from pathlib import Path


def records_root() -> Path:
    if "GIGSTEADY_RECORDS" in os.environ:
        return Path(os.environ["GIGSTEADY_RECORDS"]).expanduser()
    base = os.environ.get("BOTTB_RECORDS")
    return Path(base).expanduser() / "gigsteady" if base else _sibling()


def _sibling() -> Path:
    """The checkout beside this one, or beside the main checkout this worktree belongs to."""
    repo = Path(__file__).resolve().parents[1]
    git = repo / ".git"
    if git.is_file():                       # a worktree: "gitdir: <main>/.git/worktrees/<name>"
        repo = Path(git.read_text().split("gitdir:", 1)[1].strip()).parents[2]
    return repo.parent / "bottb-records" / "gigsteady"


def records_path(rel: str) -> Path:
    return records_root() / rel


def records_expected() -> bool:
    return records_root().is_dir()
