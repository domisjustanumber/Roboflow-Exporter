# VCR5 — Kit commit, answers to the kit questions and skipped units

**Status:** accepted, 2026-12-21 (user).

## Decision

1. The kit is version 1.0.0-alpha.0, commit `a297c201c935527c6920b44edcd7bd6a0ca64a0d`.
2. The answers: the repo is public; PRs target `main`; code, docs and CI go in separate PRs; there are
   no other normative documents; no sibling repo shares the log; the docs use ASD-STE100; the agent
   asks before each push; the only module is `research/`.
3. There is no public contact address.
4. The repo skips the units of the other systems, the tree rule of certify, the UI style, and the
   versions and releases. `skip` of `kit.toml` lists them.
5. The version of the exporter is 0.2.0. The version before the rebuild was 0.1.0.
6. `target_branch` of `kit.toml` is `v2` until the rebuild lands on `main`.

## Reason

- These are the proposed answers of the exporter guide. The user accepted each one.
