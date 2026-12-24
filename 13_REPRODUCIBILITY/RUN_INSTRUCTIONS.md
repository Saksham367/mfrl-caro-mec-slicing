# Run Instructions — Paper 08 (from `10_CODE/`)

Environment: Python 3.14.3 on Windows 11, CPU only (`requirements.txt`). No external data are needed.

1. Main experiments: `python experiments/run_experiments.py 4`. This runs 6 policies × N ∈ {50, 100, 200, 300} × 10 seeds and writes `05_RESULTS/RAW_RESULTS/results.csv` and `curves.csv`. It takes about 15 minutes with 4 workers.
2. Learner sensitivity (post hoc): `python experiments/run_experiments.py 4 sensitivity`, which writes `results_sensitivity.csv` (about 20 minutes).
3. Statistics: `python evaluation/evaluate.py`, which writes `VERIFIED_RESULTS/summary.csv`, `sensitivity_summary.csv` and `STATISTICS/comparisons.csv`.
4. Figures and tables:
   - `python figure_generation/make_figures.py`
   - `python table_generation/make_tables.py`
5. Manuscript: `python ../../_TOOLS/build_manuscript.py ..` (elsevier-vancouver CSL for Word).
6. Supplement, from the paper folder: `python ../_TOOLS/build_manuscript.py . --latex-dir 11_SUPPLEMENTARY/LATEX --out 11_SUPPLEMENTARY/SUPPLEMENTARY_MATERIAL`.

Seeds:
- network instance: `default_rng(seed)`, with seed 0–9;
- training stream: 1000 + seed;
- evaluation stream: 5000 + seed, identical for every policy.

Results are deterministic for a given NumPy version.
