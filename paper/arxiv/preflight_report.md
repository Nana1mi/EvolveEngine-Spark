# arXiv Preprint Preflight Report — v5.1 (Frozen Research Closure)

- **Title**: *Calibrated Joint Sparse Attention for Batched Speculative Verification*
- **Author**: Jiazheng Sun, School of Computer Science, Nanjing University, Nanjing, China (`hainatsu@gmail.com`)
- **Format**: `\documentclass[sigconf,nonacm]{acmart}` (`\setcopyright{none}`, `\settopmatter{printacmref=false,printccs=false,printfolios=true}`)
- **Compiled PDF**: `paper/arxiv/arxiv_preprint_v51.pdf` (16 pages; mirrored to `paper/manuscript.pdf`)
- **Double-Blind Companion**: `paper/anonymous/anonymous_submission.pdf` (`acmart[sigplan,10pt,anonymous,review,nonacm]`, 17 pages)
- **arXiv Upload Bundle**: `paper/arxiv/arxiv_source.zip` (465.3 KB)

## Automated Preflight Verification Checklist

| Check | Status | Verified Result |
|---|---|---|
| `\pdfoutput=1` first line | PASS | Line 1 of `main.tex` |
| Main arXiv `pdflatex + bibtex + pdflatex×2` | PASS | 16 pages, `0` errors, `0` undefined refs, `0` undefined citations, `0` overfull hboxes |
| Standalone `arxiv_source.zip` compile (fresh temp dir) | PASS | 16 pages, `0` errors, `0` undefined refs/citations, `0` overfull hboxes |
| Vector-only figures in `arxiv_source.zip` | PASS | Exactly 10 referenced PDF figures (`fig0` + `fig2..fig10`), `0` PNGs, `0` stale unused figures |
| Double-blind `anonymous_submission.pdf` compile | PASS | 17 pages, `0` errors, `0` undefined refs/citations, `0` overfull hboxes, `0` anonymity/version-jargon leaks |
| Abstract length & anti-overclaiming audit | PASS | 243 whitespace words (`200–250` target); `0` banned phrases (`Pareto-optimal`, `lossless`, `certified non-inferior`, etc.) |
| Bibliography & provenance verification | PASS | 23 verified BibTeX entries (`references.bib`, fabricated SKIVE OpenReview URL removed); `results/paper_claims_provenance.json` complete |
| Visual page inspection | PASS | Key pages of both arXiv and anonymous PDFs rendered to PNG and inspected for zero clipping, overlap, or margin overflow |
| Release gate compliance | PASS | Local build only — NOT pushed to GitHub and NOT uploaded to arXiv pending explicit author approval |
