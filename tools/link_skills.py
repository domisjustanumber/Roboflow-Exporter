#!/usr/bin/env python3
# script-purpose: tool (gives .claude/skills the skills of .agents/skills for Claude Code)
"""Give ``.claude/skills`` the skills of ``.agents/skills``, as a link or a copy (decision 0001).

Usage::

    python tools/link_skills.py [ROOT]

The skills of a repository are in ``.agents/skills/<name>/SKILL.md``. Codex and other agents read
that folder. Claude Code reads only ``.claude/skills``. git does not track ``.claude/skills``:
``.gitignore`` names it, and each clone and each worktree makes its own.

- The tool first tries a symbolic link with the relative target ``../.agents/skills``.
- When Windows refuses the link, the tool makes a copy. It does not make a directory junction: git
  writes and deletes through a junction, so ``git worktree remove`` and a checkout of an old commit
  fail. The tool replaces a junction of an older version with the copy.

The hook ``skills-link`` runs the tool at each commit, checkout and merge, and each run updates the
copy. Between two runs, the copy can be older than ``.agents/skills``. The copy holds its own
``.gitignore``, so git ignores it also on an old commit whose ``.gitignore`` does not name it.

Edit a skill only in ``.agents/skills``. The file ``.kit-copy.json`` in the copy holds the SHA-256
of each copied file. When a file of the copy has an edit, or is new, the tool changes nothing, names
the file and exits 1. It also exits 1 for a real folder that it did not make, and for a link to
another folder. git gives no such protection: a checkout of an old commit that tracks a file of the
copy overwrites an edit in that file with no message. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

SKILLS = Path(".agents/skills")
LINK = Path(".claude/skills")
TARGET = Path("../.agents/skills")
RECORD = ".kit-copy.json"
IGNORE = ".gitignore"


def is_link(path: Path) -> bool:
    """True for a symbolic link or a Windows directory junction."""
    return path.is_symlink() or path.is_junction()


def points_to_skills(root: Path) -> bool:
    try:
        return (root / LINK).resolve(strict=True) == (root / SKILLS).resolve(strict=True)
    except OSError:
        return False


def read_files(folder: Path) -> dict[str, bytes]:
    """Each file under ``folder``, by its POSIX path. Python cache files and the two files of the tool do not count."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path not in (folder / RECORD, folder / IGNORE)
    }


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def edited_files(link: Path, source: dict[str, bytes]) -> list[str]:
    """The files of the copy that the tool did not write.

    A missing file is not an edit: a checkout of a commit that tracks ``.claude/skills`` removes files.
    A file that equals its source is not an edit: an earlier run can stop before it writes the record.
    """
    record = json.loads((link / RECORD).read_text(encoding="utf-8"))
    return [name for name, data in read_files(link).items() if data != source.get(name) and record.get(name) != sha256(data)]


def write_copy(link: Path, source: dict[str, bytes]) -> bool:
    """Make the copy equal to ``source``. True when a file changed."""
    current = read_files(link) if link.is_dir() else {}
    if current == source and (link / RECORD).is_file() and (link / IGNORE).is_file():
        return False
    for name, data in source.items():
        if current.get(name) != data:
            path = link / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    for name in current.keys() - source.keys():
        (link / name).unlink()
    record = {name: sha256(data) for name, data in source.items()}
    link.mkdir(parents=True, exist_ok=True)
    (link / IGNORE).write_text("*\n", encoding="utf-8", newline="\n")
    (link / RECORD).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return True


def run(root: Path) -> int:
    link = root / LINK
    if not (root / SKILLS).is_dir():
        print(f"skills link: no {SKILLS.as_posix()} folder, nothing to do")
        return 0
    if is_link(link):
        if not points_to_skills(root):
            print(f"skills link: {LINK.as_posix()} is a link to another folder; delete it and run tools/link_skills.py")
            return 1
        if link.is_symlink():
            return 0
        link.rmdir()  # A junction: this removes only the link and not the files of its target.
    source = read_files(root / SKILLS)
    if link.exists():
        if not (link / RECORD).is_file():
            print(
                f"skills link: {LINK.as_posix()} is a real folder; move each skill to {SKILLS.as_posix()},"
                " delete the folder and run tools/link_skills.py"
            )
            return 1
        if edited := edited_files(link, source):
            print(
                f"skills link: {LINK.as_posix()} is a copy, and these files in it have an edit: {', '.join(edited)}."
                f" Move the edit to {SKILLS.as_posix()}, delete {LINK.as_posix()} and run tools/link_skills.py"
            )
            return 1
    else:
        link.parent.mkdir(exist_ok=True)
        try:
            link.symlink_to(TARGET, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
        else:
            print(f"skills link: made {LINK.as_posix()} -> {SKILLS.as_posix()}")
            return 0
    if write_copy(link, source):
        print(f"skills link: copied {SKILLS.as_posix()} to {LINK.as_posix()}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) > 1 or any(a.startswith("-") for a in argv):
        print(__doc__.split("\n\n")[1])
        return 2
    try:
        return run(Path(argv[0]) if argv else Path.cwd())
    except OSError as error:
        print(f"skills link: cannot make {LINK.as_posix()}: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
