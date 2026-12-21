"""The versions, change notes and releases of tools/release.py (decision 0001).

The tests of ``bump`` run bumpver and towncrier. They skip when the dev group does not have them, or
when the repository does not take the unit ``towncrier.toml``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import release as rl

V = rl.Version.parse
TOWNCRIER_TOML = Path(rl.__file__).resolve().parents[1] / "towncrier.toml"
needs_bump_tools = pytest.mark.skipif(
    not (shutil.which("bumpver") and shutil.which("towncrier") and TOWNCRIER_TOML.is_file()),
    reason="bumpver, towncrier or towncrier.toml is missing",
)


@pytest.mark.parametrize(
    ("current", "kind", "pre", "final", "wanted"),
    [
        ("1.2.3", "patch", None, False, "1.2.4"),
        ("1.2.3", "minor", None, False, "1.3.0"),
        ("1.2.3", "major", None, False, "2.0.0"),
        ("1.2.3", "major", "alpha", False, "2.0.0-alpha.0"),
        ("0.4.2", "major", None, False, "0.5.0"),
        ("2.0.0-alpha.26", "patch", None, False, "2.0.0-alpha.27"),
        ("2.0.0-alpha.26", "major", None, False, "2.0.0-alpha.27"),
        ("2.0.0-alpha.26", None, "beta", False, "2.0.0-beta.0"),
        ("2.0.0-rc.1", None, None, True, "2.0.0"),
        ("1.3.0-alpha.2", "major", None, False, "2.0.0-alpha.0"),
        ("1.3.1-beta.0", "minor", None, False, "1.4.0-beta.0"),
        ("0.5.0-alpha.1", "major", None, False, "0.5.0-alpha.2"),
        ("0.5.1-alpha.1", "major", None, False, "0.6.0-alpha.0"),
    ],
)
def test_the_next_version_follows_the_largest_change_note(
    current: str, kind: str | None, pre: str | None, final: bool, wanted: str
) -> None:
    assert str(rl.next_version(V(current), kind, pre, final)) == wanted


@pytest.mark.parametrize(
    ("current", "kind", "pre", "final", "message"),
    [
        ("1.2.3", None, None, False, "no change note"),
        ("1.2.3", "patch", None, True, "already a final"),
        ("2.0.0-beta.1", None, "alpha", False, "past alpha"),
        ("1.2.3", "patch", "dev", False, "--pre must be"),
    ],
)
def test_the_next_version_refuses(current: str, kind: str | None, pre: str | None, final: bool, message: str) -> None:
    with pytest.raises(rl.ReleaseError, match=message):
        rl.next_version(V(current), kind, pre, final)


def test_only_semver_with_alpha_beta_and_rc_parses() -> None:
    assert V("2.0.0-alpha.26").pep440 == "2.0.0a26"
    assert V("1.0.0-rc.2").pep440 == "1.0.0rc2"
    for text in ("v1.2.3", "2025.10.1024-x", "1.2", "1.2.3-dev.1", "1.2.3-alpha"):
        with pytest.raises(rl.ReleaseError):
            V(text)
    assert V("2.0.0-rc.1").key < V("2.0.0").key < V("2.0.1-alpha.0").key


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout  # noqa: S603, S607


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "test@example.org")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "remote", "add", "origin", "https://github.com/freemocap/project.git")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text('__version__ = "1.2.3"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "pkg"\nversion = "1.2.3"  # bumpver\n\n'
        '[tool.bumpver]\ncurrent_version = "1.2.3"\nversion_pattern = "MAJOR.MINOR.PATCH[-TAG.NUM]"\n'
        "commit = false\ntag = false\npush = false\n\n[tool.bumpver.file_patterns]\n"
        "\"pyproject.toml\" = ['current_version = \"{version}\"', 'version = \"{pep440_version}\"  # bumpver']\n"
        "\"pkg/__init__.py\" = ['__version__ = \"{version}\"']\n",
        encoding="utf-8",
    )
    if TOWNCRIER_TOML.is_file():
        shutil.copy(TOWNCRIER_TOML, tmp_path / "towncrier.toml")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n<!-- towncrier release notes start -->\n", encoding="utf-8")
    bumpver, towncrier = shutil.which("bumpver"), shutil.which("towncrier")
    lines = ['[versioning]', 'code_paths = ["pkg/"]']
    if bumpver and towncrier:
        lines += [f'bumpver = ["{Path(bumpver).as_posix()}"]', f'towncrier = ["{Path(towncrier).as_posix()}"]']
    (tmp_path / "kit.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "Start.")
    return tmp_path


def test_check_passes_files_that_hold_the_version_and_reports_one_that_does_not(repo: Path) -> None:
    assert rl.check(repo)[0] == []
    (repo / "pkg" / "__init__.py").write_text('__version__ = "1.2.4"\n', encoding="utf-8")
    errors, _ = rl.check(repo)
    assert len(errors) == 1
    assert errors[0].startswith("pkg/__init__.py")


def test_check_reports_a_bad_note_name_and_a_wrong_tag(repo: Path) -> None:
    (repo / "changes").mkdir()
    (repo / "changes" / "fix.md").write_text("x\n", encoding="utf-8")
    (repo / "changes" / ".gitignore").write_text("", encoding="utf-8")
    errors, _ = rl.check(repo, tag="v1.2.4")
    assert [e.split(":")[0] for e in errors] == ["changes/fix.md", "tag v1.2.4"]
    assert rl.check(repo, tag="v1.2.3")[0] == ["changes/fix.md: a change note is named <name>.<major|minor|patch>.md"]


def test_a_branch_that_changes_shipped_code_needs_a_change_note(repo: Path) -> None:
    git(repo, "checkout", "-q", "-b", "work")
    (repo / "README.md").write_text("docs\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "Docs.")
    assert rl.check(repo, notes_base="main")[0] == [], "a path outside code_paths needs no note"
    (repo / "pkg" / "core.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "Code.")
    assert "adds no change note" in rl.check(repo, notes_base="main")[0][0]
    rl.cmd_note(repo, "minor", "Add the core module.", None)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "Note.")
    assert rl.check(repo, notes_base="main")[0] == []


def test_a_path_of_no_note_paths_needs_no_change_note(repo: Path) -> None:
    config = repo / "kit.toml"
    config.write_text(config.read_text(encoding="utf-8") + 'no_note_paths = ["**/tests/**"]\n', encoding="utf-8")
    git(repo, "commit", "-q", "-am", "Config.")
    git(repo, "checkout", "-q", "-b", "work")
    (repo / "pkg" / "tests" / "unit").mkdir(parents=True)
    (repo / "pkg" / "tests" / "unit" / "test_core.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "A test.")
    assert rl.check(repo, notes_base="main")[0] == []
    (repo / "pkg" / "core.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "Code.")
    assert "changes 1 shipped files" in rl.check(repo, notes_base="main")[0][0]


def test_a_repository_with_no_bumpver_config_is_not_adopted(tmp_path: Path) -> None:
    assert rl.check(tmp_path) == ([], ["versioning: not adopted (no bumpver config)"])


def test_note_refuses_a_second_note_of_the_same_name(repo: Path) -> None:
    assert rl.cmd_note(repo, "patch", "Fix the crash on close.", None) == ["wrote changes/+fix-the-crash-on-close.patch.md"]
    assert (repo / "changes" / "+fix-the-crash-on-close.patch.md").read_bytes() == b"Fix the crash on close.\n"  # LF on Windows too.
    with pytest.raises(rl.ReleaseError, match="exists"):
        rl.cmd_note(repo, "patch", "Fix the crash on close.", None)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://github.com/freemocap/project.git", True),
        ("@".join(("git", "github.com:freemocap/project.git")), True),
        ("https://github.com/someone/pkg.git", False),
        ("https://github.com/freemocap-fork/pkg", False),
        ("https://example.org/freemocap/project", False),
        ("no_push", False),
        (None, False),
    ],
)
def test_only_a_repository_of_the_organization_bumps_and_publishes(repo: Path, url: str | None, allowed: bool) -> None:
    git(repo, "remote", "remove", "origin")
    if url:
        git(repo, "remote", "add", "origin", url)
    if allowed:
        rl.refuse_a_fork(repo, "origin")
        return
    rl.cmd_note(repo, "patch", "Fix a crash.", None)
    with pytest.raises(rl.ReleaseError, match="only those release"):
        rl.cmd_bump(repo, "kit.toml", None, False, None, False)
    with pytest.raises(rl.ReleaseError, match="only those release"):
        rl.cmd_publish(repo, "kit.toml", yes=True, dry_run=False)
    assert rl.cmd_next(repo, "kit.toml", None, False)[-1].startswith("next: 1.2.4")


def test_publish_tags_only_the_merged_release_commit(
    repo: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = tmp_path_factory.mktemp("remote")
    git(remote, "init", "-q", "--bare")
    git(repo, "remote", "set-url", "origin", str(remote))
    monkeypatch.setattr(rl, "refuse_a_fork", lambda root, remote: None)
    git(repo, "push", "-q", "origin", "main")
    git(repo, "checkout", "-q", "-b", "release")
    git(repo, "commit", "-q", "--allow-empty", "-m", "Release v1.2.3.")
    git(repo, "push", "-q", "origin", "release")
    with pytest.raises(rl.ReleaseError, match="not on origin/main; merge the release PR"):
        rl.cmd_publish(repo, "kit.toml", yes=True, dry_run=False)

    git(repo, "push", "-q", "origin", "release:main")
    shown = rl.cmd_publish(repo, "kit.toml", yes=False, dry_run=True)
    assert shown[-1] == "git push origin refs/tags/v1.2.3"
    assert git(repo, "tag") == "", "a dry run makes no tag"

    release = git(repo, "rev-parse", "HEAD").strip()
    rl.cmd_note(repo, "patch", "Fix a later bug.", None)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "Later work.")
    git(repo, "push", "-q", "origin", "release:main")
    with pytest.raises(rl.ReleaseError, match="1 newer change notes"):
        rl.cmd_publish(repo, "kit.toml", yes=True, dry_run=False)

    git(repo, "checkout", "-q", "--detach", release)
    assert rl.cmd_publish(repo, "kit.toml", yes=True, dry_run=False) == ["publish: pushed v1.2.3 to origin"]
    assert git(remote, "rev-parse", "v1.2.3^{commit}").strip() == release
    git(repo, "commit", "-q", "--allow-empty", "-m", "Another commit.")
    git(repo, "push", "-q", "--force", "origin", "HEAD:main")
    with pytest.raises(rl.ReleaseError, match="a tag does not move"):
        rl.cmd_publish(repo, "kit.toml", yes=True, dry_run=False)


@needs_bump_tools
def test_bump_writes_the_files_and_the_changelog_and_commits(repo: Path) -> None:
    rl.cmd_note(repo, "minor", "Add the export of C3D files.", None)
    rl.cmd_note(repo, "patch", "Fix a crash on close.", "42")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "Notes.")
    assert rl.cmd_bump(repo, "kit.toml", "alpha", False, None, False)[0].startswith("bump: 1.2.3 -> 1.3.0-alpha.0")
    assert git(repo, "log", "-1", "--format=%s").strip() == "Release v1.3.0-alpha.0."
    assert git(repo, "tag") == ""
    assert (repo / "pkg" / "__init__.py").read_text(encoding="utf-8") == '__version__ = "1.3.0-alpha.0"\n'
    assert 'version = "1.3.0a0"  # bumpver' in (repo / "pyproject.toml").read_text(encoding="utf-8")
    changelog = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## 1.3.0-alpha.0" in changelog
    assert "Fix a crash on close. (#42)" in changelog
    assert git(repo, "status", "--porcelain") == ""
    assert rl.check(repo, tag="v1.3.0-alpha.0")[0] == []


@needs_bump_tools
def test_bump_ignores_an_old_calver_tag(repo: Path) -> None:
    """A version pattern that starts with v makes bumpver read v2025.09.1097 as the current version."""
    config = repo / "pyproject.toml"
    text = config.read_text(encoding="utf-8").replace('current_version = "1.2.3"', 'current_version = "v1.2.3"')
    config.write_text(text.replace('version_pattern = "', 'version_pattern = "v'), encoding="utf-8")
    (repo / "pkg" / "__init__.py").write_text('__version__ = "v1.2.3"\n', encoding="utf-8")
    rl.cmd_note(repo, "patch", "Fix a crash on close.", None)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "Pattern with v.")
    git(repo, "tag", "v2025.09.1097")
    rl.cmd_bump(repo, "kit.toml", None, False, None, False)
    assert 'current_version = "v1.2.4"' in config.read_text(encoding="utf-8")


@pytest.fixture
def locked(repo: Path) -> Path:
    """The test repository with a current ``uv.lock`` and a change note, in a commit."""
    if not shutil.which("uv"):
        pytest.skip("uv is not installed")
    subprocess.run(["uv", "lock"], cwd=repo, check=True, capture_output=True)  # noqa: S607
    rl.cmd_note(repo, "patch", "Fix a crash on close.", None)
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "Fix a crash.")
    return repo


@needs_bump_tools
def test_bump_writes_only_the_project_version_in_uv_lock(locked: Path) -> None:
    before = git(locked, "show", "HEAD:uv.lock")
    rl.cmd_bump(locked, "kit.toml", "alpha", False, None, False)
    assert git(locked, "show", "HEAD:uv.lock") == before.replace('version = "1.2.3"', 'version = "1.2.4a0"') != before
    assert git(locked, "status", "--porcelain") == ""


@needs_bump_tools
def test_bump_refuses_an_old_uv_lock_and_changes_nothing(locked: Path) -> None:
    lock = locked / "uv.lock"
    lock.write_text(lock.read_text(encoding="utf-8").replace('version = "1.2.3"', 'version = "1.2.2"'), encoding="utf-8", newline="\n")
    git(locked, "commit", "-am", "An old lock file.")
    with pytest.raises(rl.ReleaseError):
        rl.cmd_bump(locked, "kit.toml", "alpha", False, None, False)
    assert git(locked, "status", "--porcelain") == ""
