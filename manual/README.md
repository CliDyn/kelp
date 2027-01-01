# KELP — Numerical Methods and Implementation: Reference Manual

A code-grounded, book-style LaTeX reference for the KELP engine: every
algorithm and numeric is stated as the discrete formula **as implemented**, each
claim linked to the source (`file:function`), with a purpose-built schematic for
each non-trivial method. Scope is the engine's numerics and code linkage (no
experiment results; engineering measurements of speed and memory are in chapter 17), plus a
final part on the in-run statistics (chapter 18), the agent skills (chapter 19) and physics
modules (chapters 20-25). The built `main.pdf` has about 455 pages.

## Build

```
make          # runs latexmk -> main.pdf (TeX Live on PATH, or make TEXBIN=<texlive bin dir>)
make clean    # remove LaTeX build artifacts
```

Requires TeX Live 2025 on PATH, or pass its binary directory as `TEXBIN` (equivalent to
the TeX module your cluster provides). Hold the bar at **0 errors, 0
overfull boxes, all references and citations resolved**.

## Layout

- `main.tex` — document root (parts → `\include`d chapters); `preamble.tex`,
  `notation.tex`, `style/` — packages, symbols, and the shared TikZ conventions.
- `frontmatter/`, `chapters/` (01–25), `appendices/` (A–D) — one file each.
- `figs/` — the one reused result PNG (`revtest_roundtrip.png`); every other figure is inline TikZ
  or pgfplots.
  `\graphicspath` is `{figs/}`, so the manual builds standalone.
- `refs.bib` — bibliography. `PROGRESS.md` — which page of `docs/` belongs to which chapter.

## Updating the manual

The **code is the source of truth**. When the engine changes, re-verify the
affected chapter against the current source and its `docs/` topic doc, update the
formula and the `file:function` anchor, and rebuild clean. Style: full
sentences, "we" for what the manual does, every figure and table named in the text, a `\codeanchor` with the source
at the end of a method.

LaTeX: columns of a `longtable` need a width (`p{0.xx\linewidth}`), underscores in `\texttt` are escaped, `\degree`
stands only inside `\SI{}{}` (in formulas `^{\circ}`), and TikZ `calc` cannot divide a coordinate (write `0.333*(C)`).
