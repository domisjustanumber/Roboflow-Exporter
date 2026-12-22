# B605 — The licence of this repository

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2026-12-21 (user).

## Decision

1. The files of this repository have the licence AGPL-3.0-or-later. `LICENSE` holds the text.
2. An imported skill keeps its own licence.
3. The licence does not cover the kit text of freemocap/project. That repository has no licence file.
4. The licence does not apply to the model weights. They keep the licence of the upstream model.

## Reason

- The user wants a person who distributes a changed copy to share the changes.
- skellytracker has the same licence, and the exporter imports skellytracker.
- `rfdetr` 1.13.2 has the licence Apache-2.0. A program with the licence AGPL-3.0 can use it.
- One person wrote each commit of this repository, so no other person must agree.

## Consequences

- The kit text stays without a licence until freemocap/project gives one.

## Alternatives rejected

- Apache-2.0, the licence of `skellyspecs` and of `rfdetr`. It lets a person distribute a changed copy
  and keep the changes private.
