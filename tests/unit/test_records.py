"""Nothing recorded at a real show, and no personal path, is tracked in this public repository."""
import os
import subprocess
from pathlib import Path

import pytest
import records as rp

REPO = Path(__file__).resolve().parents[2]
DRIVES = tuple("/Volumes/" + d for d in ("BOTTB", "Media", "show-2026", "Supp1Tb", "External Storage", "Extreme SSD"))
DRIVE_PATH_ALLOWED = {
    "tests/regress/media.py",              # maps the paths in recorded shot lists to this machine's folders
    "tests/unit/test_no_personal_paths.py",
}


def _git(*args) -> list[str]:
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    if r.returncode not in (0, 1):
        raise RuntimeError(r.stderr)
    return [x for x in r.stdout.split("\n") if x]


def _in_git_checkout() -> bool:
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=REPO, capture_output=True, text=True)
    return r.returncode == 0 and Path(r.stdout.strip()).resolve() == REPO.resolve()


needs_git = pytest.mark.skipif(not _in_git_checkout(), reason="not a git checkout: tracked files cannot be listed")


@needs_git
def test_no_recorded_fixture_is_tracked():
    assert not _git("ls-files", "--", "tests/fixtures", "eval/shake_labels.json")


@needs_git
def test_no_tracked_link_into_the_records_repo():
    r = subprocess.run(["git", "ls-files", "-s", "-z"], cwd=REPO, capture_output=True, text=True, check=True)
    links = [e.split("\t", 1)[1] for e in r.stdout.split("\0") if e.startswith("120000 ")]
    links = [f for f in links if os.path.islink(REPO / f)]          # a tracked link deleted from the work tree
    bad = [f for f in links if "bottb-records" in os.readlink(REPO / f)
           or Path(os.path.realpath(REPO / f)).is_relative_to(rp.records_root().resolve())]
    assert not bad, f"tracked links into the records repo (they belong in .gitignore): {bad}"


@needs_git
def test_no_answer_key_is_tracked():
    assert not [f for f in _git("ls-files") if "DO_NOT_SHOW" in f]


@needs_git
def test_no_file_names_a_media_drive():
    found = set(_git("grep", "-l", "-I", "-F", *[a for d in DRIVES for a in ("-e", d)]))
    assert found <= DRIVE_PATH_ALLOWED | {"tests/unit/test_records.py"}, sorted(found - DRIVE_PATH_ALLOWED)


def test_records_come_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BOTTB_RECORDS", str(tmp_path))
    monkeypatch.delenv("GIGSTEADY_RECORDS", raising=False)
    assert rp.records_path("tests/fixtures/x") == tmp_path / "gigsteady/tests/fixtures/x" and not rp.records_expected()
    (tmp_path / "here").mkdir()
    monkeypatch.setenv("GIGSTEADY_RECORDS", str(tmp_path / "here"))
    assert rp.records_path("x") == tmp_path / "here/x" and rp.records_expected()
