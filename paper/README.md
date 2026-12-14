# Paper: *Calibrated Joint Sparse Attention for Batched Speculative Verification* (v5.1)

This directory contains the complete LaTeX sources, verified BibTeX bibliography, TikZ architecture diagram, 100% data-driven figure generator, and compiled PDFs for **v5.1** (frozen final research closure, December 2026).

## Two Independent Builds

1. **Non-Anonymous arXiv Preprint ([`arxiv/`](arxiv/))** — `acmart[sigconf,nonacm]`, 16 pages (`0` errors, `0` undefined refs/citations, `0` overfull hboxes):
   - [`arxiv/arxiv_preprint_v51.pdf`](arxiv/arxiv_preprint_v51.pdf) (also synced to [`manuscript.pdf`](manuscript.pdf))
   - [`arxiv/main.tex`](arxiv/main.tex) (synced to [`manuscript.tex`](manuscript.tex)) & [`arxiv/references.bib`](arxiv/references.bib)
   - [`arxiv/arxiv_source.zip`](arxiv/arxiv_source.zip) — Standalone-compile-verified arXiv upload package (`main.tex`, `main.bbl`, `references.bib`, 10 vector PDF figures, zero PNGs).
2. **Double-Blind Conference Submission ([`anonymous/`](anonymous/))** — `acmart[sigplan,10pt,anonymous,review,nonacm]`, 17 pages (`0` errors, `0` undefined refs/citations, `0` overfull hboxes, line numbers enabled, zero identifying author/affiliation/repo/version strings):
   - [`anonymous/anonymous_submission.pdf`](anonymous/anonymous_submission.pdf)
   - [`anonymous/main.tex`](anonymous/main.tex) & [`anonymous/references.bib`](anonymous/references.bib)

## Vector Figures & Regeneration

- **[`figures/`](figures/)** — 10 clean vector PDF figures (`fig0_system_overview.pdf` + `fig2`–`fig10` + TikZ source `fig0_system_overview.tex`), synced identically to `arxiv/figures/` and `anonymous/figures/`.
- **[`scripts/generate_figures.py`](scripts/generate_figures.py)** — 100% data-driven Matplotlib figure generator reading directly from [`../results/`](../results/README.md).

```bash
python paper/scripts/generate_figures.py
(cd paper/figures && pdflatex -interaction=nonstopmode fig0_system_overview.tex)
(cd paper/arxiv && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
(cd paper/anonymous && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
```
