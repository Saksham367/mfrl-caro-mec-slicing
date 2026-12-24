# Reproducibility — Paper 08

- Hardware: Intel Core Ultra 9 185H laptop; Windows 11; CPU only.
- Software: Python 3.14.3; numpy 2.4.3, pandas 3.0.6, scipy 1.17.1, matplotlib 3.11.2.
- Determinism: all randomness is seeded (see RUN_INSTRUCTIONS.md). Re-running the job (N = 100, seed 3, MF-Q) on 2026-10-08 reproduced the stored SLA violation, latency, energy and reward exactly (differences < 1e-9). Decision-time measurements depend on machine load and are not deterministic.
- Compute: main experiments about 15 min, sensitivity about 20 min (4 worker processes).
- Artefacts: `05_RESULTS/RAW_RESULTS/` (per-run results, learning curves), `VERIFIED_RESULTS/`, `STATISTICS/`.
