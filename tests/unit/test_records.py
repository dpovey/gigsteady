"""The records seam (src/gigsteady/records.py) and the guard that keeps records out of this public repo."""
import os
import subprocess
from pathlib import Path

import pytest

from gigsteady import records as rp

REPO = rp.REPO
DRIVE = "/Volumes/" + "BOTTB"      # split so this file doesn't match itself
# The drives of the 2026-12 reorganisation (the BotTB roots map, and the legacy names it maps from). No tracked file
# names any of them, so none is allow-listed.
NEW_DRIVES = tuple("/Volumes/" + d for d in ("Media", "show-2026", "Supp1Tb", "External Storage", "Extreme SSD"))
# Tracked files that held the BOTTB drive path on 2026-11-30 (5 files). The three shot lists are records and leave the
# repo at cutover; media.py maps recorded paths to env roots; test_no_personal_paths.py tests that mapping. Files main
# added up to 2026-12-20 add none.
DRIVE_PATH_ALLOWED = {
    "tests/fixtures/pit_hard_shots.json",
    "tests/fixtures/v2_photopit_shots.json",
    "tests/fixtures/v2_staticdesk_shots.json",
    "tests/regress/media.py",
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
def test_no_moved_record_path_is_tracked_after_cutover():
    if not rp.cutover():
        pytest.skip("before cutover the records are tracked at their in-repo paths")
    tracked = _git("ls-files", "--", *rp.MOVED)
    assert not tracked, f"records tracked after cutover: {tracked[:10]}"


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
def test_no_new_file_names_the_media_drive():
    found = set(_git("grep", "-l", "-I", "-F", "-e", DRIVE))
    assert found <= DRIVE_PATH_ALLOWED, f"new files name {DRIVE}: {sorted(found - DRIVE_PATH_ALLOWED)}"


@needs_git
def test_no_file_names_a_reorganised_drive():
    args = [a for d in NEW_DRIVES for a in ("-e", d)]
    found = _git("grep", "-l", "-I", "-F", *args)
    assert not found, f"files name a media drive ({', '.join(NEW_DRIVES)}): {found}"


def test_before_cutover_records_are_read_in_place(monkeypatch):
    monkeypatch.delenv("RECORDS_CUTOVER", raising=False)
    monkeypatch.setattr(rp, "RECORDS_CUTOVER", False)
    monkeypatch.setenv("BOTTB_RECORDS", "/nonexistent")
    assert rp.records_path("tests/fixtures/boundaries") == REPO / "tests/fixtures/boundaries"


def test_after_cutover_records_are_read_from_the_records_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDS_CUTOVER", "1")
    monkeypatch.setenv("BOTTB_RECORDS", str(tmp_path / "rec"))
    monkeypatch.setattr(rp, "REPO", tmp_path / "repo")
    (tmp_path / "repo").mkdir()
    assert rp.records_path("tests/fixtures/x") == tmp_path / "rec/gigsteady/tests/fixtures/x"
    monkeypatch.delenv("BOTTB_RECORDS")
    assert rp.records_root() == Path.home() / "src/personal/bottb-records"


def test_after_cutover_a_stale_in_repo_copy_raises_and_a_link_is_fine(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDS_CUTOVER", "1")
    monkeypatch.setenv("BOTTB_RECORDS", str(tmp_path / "rec"))
    monkeypatch.setattr(rp, "REPO", tmp_path / "repo")
    target = tmp_path / "rec/gigsteady/tests/fixtures"
    target.mkdir(parents=True)
    (tmp_path / "repo/tests/fixtures").mkdir(parents=True)
    with pytest.raises(rp.StaleRecordsCopy, match="not a link"):
        rp.records_path("tests/fixtures/boundaries")
    (tmp_path / "repo/tests/fixtures").rmdir()
    (tmp_path / "repo/tests/fixtures").symlink_to(target)            # the state wave 3 leaves behind
    assert rp.records_path("tests/fixtures/boundaries") == target / "boundaries"
    (tmp_path / "repo/tests/fixtures").unlink()
    (tmp_path / "repo/tests/fixtures").symlink_to(tmp_path)          # a link to somewhere else is stale too
    with pytest.raises(rp.StaleRecordsCopy):
        rp.records_path("tests/fixtures/boundaries")


def test_records_are_expected_only_after_cutover_with_a_records_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "RECORDS_CUTOVER", False)
    monkeypatch.setenv("BOTTB_RECORDS", str(tmp_path / "rec"))
    monkeypatch.delenv("RECORDS_CUTOVER", raising=False)
    (tmp_path / "rec/gigsteady").mkdir(parents=True)
    assert not rp.records_expected()                                 # before cutover: in-repo, never expected
    monkeypatch.setenv("RECORDS_CUTOVER", "1")
    assert rp.records_expected()
    monkeypatch.setenv("BOTTB_RECORDS", str(tmp_path / "none"))
    assert not rp.records_expected()                                 # public CI: no records checkout, tests skip


def test_link_makes_absent_paths_links_and_touches_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDS_CUTOVER", "1")
    monkeypatch.setenv("BOTTB_RECORDS", str(tmp_path / "rec"))
    monkeypatch.setattr(rp, "REPO", tmp_path / "repo")
    rec = tmp_path / "rec/gigsteady"
    (rec / "tests/fixtures").mkdir(parents=True)
    (rec / "eval").mkdir()
    (rec / "eval/shake_labels.json").write_text("{}")
    (tmp_path / "repo/tests").mkdir(parents=True)
    assert rp.main(["--link"]) == 0
    for rel in rp.MOVED:
        legacy = tmp_path / "repo" / rel
        assert legacy.is_symlink() and os.path.realpath(legacy) == os.path.realpath(rec / rel)
    assert rp.link_all() == [f"{rel}\tlinked" for rel in rp.MOVED]   # a second run changes nothing
    assert rp.main([]) == 0                                          # status: both present
    (tmp_path / "repo/eval/shake_labels.json").unlink()
    (tmp_path / "repo/eval/shake_labels.json").write_text("{}")      # a real file left in place is reported, kept
    assert rp.main(["--link"]) == 1
    assert (tmp_path / "repo/eval/shake_labels.json").read_text() == "{}"
    assert rp.main([]) == 1                                          # status: stale copy


def test_link_refuses_before_cutover(monkeypatch):
    monkeypatch.setattr(rp, "RECORDS_CUTOVER", False)
    monkeypatch.delenv("RECORDS_CUTOVER", raising=False)
    assert rp.main(["--link"]) == 1
