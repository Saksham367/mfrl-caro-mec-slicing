# Final QC Report — Paper 08 (mean-field RL for MEC slicing)

Date: 2026-10-08. Target: Computer Communications (Elsevier; SCIE).

## Build checks
| Item | Result |
|---|---|
| LaTeX (elsarticle, pdflatex + bibtex) | 0 errors, 0 undefined references, 0 overfull boxes > 5 pt |
| BibTeX | 2 cosmetic warnings ("empty pages" for two conference papers) |
| Manuscript PDF | 15 pages; 3 figures, 3 tables |
| Manuscript DOCX (pandoc from the same LaTeX) | Rendered in Microsoft Word (10 pages). Equations are native, tables and table notes are present, figures are embedded |
| Supplement PDF/DOCX | 2 pages; Table S1, Fig. S1 |
| Abstract | 243 words (unstructured) |
| Highlights | 5 bullets, each ≤ 85 characters |
| Keywords | 6 |
| Main text | about 2,500 words (2,272 counted outside lists) |
| References | 24, all verified. One DOI typo in the candidate list was caught by the registry and corrected (Mitzenmacher 2000), and the Kleinrock book entry was corrected by hand |

## Content checks
- Every number in the abstract, Results and Discussion was compared with `05_RESULTS/VERIFIED_RESULTS/summary.csv`, `sensitivity_summary.csv` and `STATISTICS/comparisons.csv`. Two statements were corrected during writing: the learners' SLA range up to 200 slices starts at 0.004, and the 300-slice latency of the centralised greedy is "less than half", not "a third", of the next-best policy.
- The source draft's claims (latency, energy, SLA and a 20–25 % utilisation gain) are not used. The paper states that they were not reproduced.
- The sensitivity analysis is labelled post hoc.
- Determinism was verified by re-running one job; the results were identical.

## Visual checks
- All PDF pages and the Word rendering were inspected on contact sheets.
- Fixed during QC:
  - system-diagram text overflow;
  - Fig. S1 legend overlap;
  - Table 2 and 3 widths (two-row CI layout, shorter policy labels);
  - Table 1 width.
- Fig. 2 uses a fixed colour order plus distinct markers, because two of the six series are greens.

## Pending author inputs
Author names and affiliations; CRediT; funding; competing interests; repository URL; suggested reviewers.

**QC verdict: PASS** (pending author inputs).


## Expansion (2026-10-16)
- Main text expanded from ~3,960 to ~4,940 words (`_TOOLS/wordcount.py` on FINAL_PAPER_08.docx); PDF 22 pages; 38 references cited.
- Content added: Related work on coordination of independent learners, price of anarchy and reward design; new exploratory section (reward vs operational metrics, instance load as driver, convergence); Discussion restructured into 6 subsections incl. comparison with previous studies and recommendations; expanded limitations.
- New analysis code and outputs (exploratory, labelled as such in the text): `10_CODE/evaluation/exploratory_extra.py` -> `05_RESULTS/STATISTICS/exploratory_{alignment,load,load_instances,convergence,convergence_runs}.csv`; `10_CODE/table_generation/make_exploratory_outputs.py` -> Table `tableE_explore`.
- Key exploratory numbers: Kendall tau reward vs SLA 0.73-1.00 but vs URLLC 0.07-0.60; MF-Q beat IQL in 8/40 instances, unrelated to load (rho -0.10 to 0.12); no convergence advantage (p >= 0.25).
- References: 3 new (Matignon 2012, Roughgarden & Tardos 2002, Ng 1999); Amodei 2016 not verified and not cited; Ng 1999 venue completed by hand (DBLP record lacked the ICML booktitle); all others VERIFIED via Crossref/OpenAlex/DBLP (`02_LITERATURE/.../refs_expansion_verification.md`).
- Rebuild from `15_final_paper/LATEX_src` (`_TOOLS/build_manuscript.py --latex-dir ... --out 15_final_paper/FINAL_PAPER_08`), then `_TOOLS/package_final.py`: 0 errors, 0 undefined references, 0 overfull boxes > 5 pt, 2 cosmetic BibTeX warnings as before (conference papers without pages).
- Non-ASCII author names in `references.bib` converted to LaTeX accents (BibTeX had truncated UTF-8 initials).
- Every number in the new text was checked against the new CSVs. Abstracts unchanged (they summarise the pre-specified results).
- Verdict remains **PASS** (pending author inputs).
