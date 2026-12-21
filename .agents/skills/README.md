# Skills

Each skill of this repository is in `.agents/skills/<name>/SKILL.md`. `AGENTS.md` tells when to
load each skill. This file gives the source of each skill.

<!-- kit:skill-sources -->
A skill has one of three sources:

- **Kit:** the agents and ADR kit of freemocap/project writes it. `tools/kit_sync.py pull` updates it.
- **Imported:** another repository writes it. Its folder has an `UPSTREAM.toml` with the source, the
  release tag and the SHA-256 of each file. Do not edit it. `tools/upstream_skills.py check` fails
  when its text is not the upstream text.
- **Local:** this repository writes it.

A skill with no link is one that a repository can skip (`skip` in `kit.toml`).

| Skill | Source |
|---|---|
| [`commit-files`](commit-files/SKILL.md) | Kit |
| [`change-decision-log`](change-decision-log/SKILL.md) | Kit |
| [`kit-or-local`](kit-or-local/SKILL.md) | Kit |
| [`lanes-and-worktrees`](lanes-and-worktrees/SKILL.md) | Kit |
| `verify-on-other-systems` | Kit |
| `add-change-note` | Kit |
| `release-version` | Kit |
| `ui-style-system` | Kit. Only for a repository with a UI. |
| [`writing-for-agents`](writing-for-agents/SKILL.md) | Imported through the kit: [mattpocock/skills](https://github.com/mattpocock/skills), MIT licence. The tag is in its `UPSTREAM.toml`. |
<!-- /kit -->

This repository has no local skill.
