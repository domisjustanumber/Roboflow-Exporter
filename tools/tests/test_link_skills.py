"""Tests of tools/link_skills.py: .claude/skills is a link to .agents/skills, or a copy of it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import link_skills  # noqa: E402

SKILL = ".agents/skills/one/SKILL.md"
COPY = ".claude/skills/one/SKILL.md"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / ".agents/skills/one").mkdir(parents=True)
    (tmp_path / SKILL).write_text("first\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def copy_repo(repo):
    """A repository with the copy that Windows gets, on each system."""
    link_skills.write_copy(repo / ".claude/skills", link_skills.read_files(repo / ".agents/skills"))
    return repo


def junction(link: Path, target: Path) -> None:
    link.parent.mkdir(exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)  # noqa: S603, S607


def test_the_tool_gives_claude_code_the_skills_and_a_second_run_changes_nothing(repo, capsys):
    assert link_skills.run(repo) == 0
    assert (repo / COPY).read_text(encoding="utf-8") == "first\n"
    capsys.readouterr()
    assert link_skills.run(repo) == 0
    assert capsys.readouterr().out == ""


def test_a_run_updates_the_copy(copy_repo):
    (copy_repo / ".agents/skills/two").mkdir()
    (copy_repo / ".agents/skills/two/SKILL.md").write_text("two\n", encoding="utf-8")
    (copy_repo / SKILL).write_text("second\n", encoding="utf-8")
    assert link_skills.run(copy_repo) == 0
    assert (copy_repo / COPY).read_text(encoding="utf-8") == "second\n"
    (copy_repo / SKILL).unlink()
    assert link_skills.run(copy_repo) == 0
    assert not (copy_repo / COPY).exists()
    assert (copy_repo / ".claude/skills/two/SKILL.md").is_file()


@pytest.mark.parametrize("name", [COPY, ".claude/skills/new/SKILL.md"])
def test_an_edit_in_the_copy_is_kept_and_refused(copy_repo, capsys, name):
    (copy_repo / name).parent.mkdir(exist_ok=True)
    (copy_repo / name).write_text("my edit\n", encoding="utf-8")
    (copy_repo / SKILL).write_text("second\n", encoding="utf-8")
    assert link_skills.run(copy_repo) == 1
    assert name.removeprefix(".claude/skills/") in capsys.readouterr().out
    assert (copy_repo / name).read_text(encoding="utf-8") == "my edit\n"


def test_a_missing_file_of_the_copy_is_restored(copy_repo):
    (copy_repo / COPY).unlink()
    assert link_skills.run(copy_repo) == 0
    assert (copy_repo / COPY).read_text(encoding="utf-8") == "first\n"


def test_a_copy_that_stopped_before_its_record_continues(copy_repo):
    (copy_repo / SKILL).write_text("second\n", encoding="utf-8")
    (copy_repo / COPY).write_text("second\n", encoding="utf-8")
    assert link_skills.run(copy_repo) == 0


def test_git_ignores_the_copy_also_when_no_other_gitignore_names_it(copy_repo):
    def untracked():
        command = ["git", "status", "--porcelain", "--untracked-files=all"]
        return subprocess.run(command, cwd=copy_repo, check=True, capture_output=True, text=True).stdout  # noqa: S603

    subprocess.run(["git", "init", "-q"], cwd=copy_repo, check=True)  # noqa: S607
    assert untracked() == f"?? {SKILL}\n"
    (copy_repo / ".claude/skills/.gitignore").unlink()  # A copy of an older version of the tool has none.
    assert ".claude" in untracked()
    assert link_skills.run(copy_repo) == 0
    assert untracked() == f"?? {SKILL}\n"


def test_a_real_skills_folder_is_refused(repo, capsys):
    (repo / ".claude/skills/two").mkdir(parents=True)
    assert link_skills.run(repo) == 1
    assert "real folder" in capsys.readouterr().out


def test_a_link_to_another_folder_is_refused(repo, tmp_path_factory):
    other = tmp_path_factory.mktemp("other")
    if os.name == "nt":
        junction(repo / ".claude/skills", other)
    else:
        (repo / ".claude").mkdir()
        (repo / ".claude/skills").symlink_to(other, target_is_directory=True)
    assert link_skills.run(repo) == 1


@pytest.mark.skipif(os.name != "nt", reason="only Windows has junctions")
def test_a_junction_of_an_older_version_is_replaced_and_its_target_stays(repo):
    junction(repo / ".claude/skills", repo / ".agents/skills")
    assert link_skills.run(repo) == 0
    assert not (repo / ".claude/skills").is_junction()
    assert (repo / SKILL).read_text(encoding="utf-8") == "first\n"
    assert (repo / COPY).read_text(encoding="utf-8") == "first\n"


def test_git_can_remove_a_worktree_and_check_out_a_commit_that_tracks_the_old_folder(tmp_path):
    def git(*args, cwd):
        subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid", *args], cwd=cwd, check=True, capture_output=True)  # noqa: S603, S607

    main, tree = tmp_path / "main", tmp_path / "tree"
    (main / COPY).parent.mkdir(parents=True)
    (main / COPY).write_text("old\n", encoding="utf-8")
    git("init", "-q", "-b", "main", cwd=main)
    git("add", ".", cwd=main)
    git("commit", "-q", "-m", "Old.", cwd=main)
    git("tag", "old", cwd=main)
    (main / ".agents").mkdir()
    git("mv", ".claude/skills", ".agents/skills", cwd=main)
    (main / SKILL).write_text("new\n", encoding="utf-8")
    (main / ".gitignore").write_text(".claude/\n", encoding="utf-8")
    git("add", ".", cwd=main)
    git("commit", "-q", "-m", "New.", cwd=main)
    git("worktree", "add", "-q", "-b", "work", str(tree), cwd=main)

    assert link_skills.run(tree) == 0
    git("checkout", "-q", "--detach", "old", cwd=tree)
    git("checkout", "-q", "work", cwd=tree)
    assert link_skills.run(tree) == 0
    assert (tree / SKILL).read_text(encoding="utf-8") == "new\n"
    assert (tree / COPY).read_text(encoding="utf-8") == "new\n"
    git("worktree", "remove", str(tree), cwd=main)
    assert not tree.exists()


def test_a_repository_with_no_skills_folder_passes(tmp_path):
    assert link_skills.run(tmp_path) == 0
    assert not (tmp_path / ".claude").exists()
