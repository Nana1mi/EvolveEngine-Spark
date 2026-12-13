# Paper: *Calibrated Joint Sparse Attention for Batched Speculative Verification*

This directory contains the complete LaTeX source, BibTeX bibliography, TikZ architecture diagram, reproducible figure-generation script, Markdown mirror, and compiled 15-page PDF for the revised manuscript (**v4.2**, December 2026).

## Contents

- **[`manuscript.pdf`](manuscript.pdf)** — Compiled 15-page PDF (13-page main text + 1-page References with 23 entries + 1-page Appendix A & B; 0 LaTeX errors/warnings/overfull hboxes).
- **[`manuscript.tex`](manuscript.tex)** & **[`references.bib`](references.bib)** — Full LaTeX source and verified 23-entry bibliography.
- **[`manuscript_readable.md`](manuscript_readable.md)** — Readable Markdown summary aligned with `manuscript.tex`.
- **[`figures/`](figures/)** — 9 vector PDF figures (`fig0_system_overview.pdf` + `fig2`–`fig8` + TikZ source `fig0_system_overview.tex`).
- **[`scripts/generate_figures.py`](scripts/generate_figures.py)** — 100% data-driven Matplotlib figure generator reading directly from [`../results/`](../results/README.md).

## Rebuilding Figures & Compiling the PDF

From the repository root:

```bash
# 1. Regenerate all data-driven PDF figures directly from ../results/*.json
python paper/scripts/generate_figures.py

# 2. (Optional) Recompile the TikZ system overview diagram (Figure 1)
(cd paper/figures && pdflatex -interaction=nonstopmode fig0_system_overview.tex)

# 3. Compile manuscript.pdf
(cd paper && pdflatex manuscript.tex && bibtex manuscript && pdflatex manuscript.tex && pdflatex manuscript.tex)
```
