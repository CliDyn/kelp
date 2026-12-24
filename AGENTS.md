# Instructions for AI agents

This project uses `CLAUDE.md` as the single source of truth for LLM development instructions;
the per-module notes it points to live in `docs/dev/`.

**Read `CLAUDE.md` before doing anything.** It contains:

- What this project is, and one line per feature with the page that describes it
- The skill for each task: setting up a run, a physics module, reading output, figures
- Where the code is (the import graph is in `docs/dev/modules/imports.md`)
- Where the per-module notes are (`docs/dev/`: an index, then notes per module with
  function signatures, data shapes and traps; read them before changing a module)
- Conventions to follow when adding code (Numba, type hints, immutable state, etc.)
- How a change is tested and documented, and the traps that cost the most time

It is an index: read the page it names before you use or change a feature.

All code conventions, naming patterns, and architectural decisions are documented there.
