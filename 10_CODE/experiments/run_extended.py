"""Extended (post hoc) experiments for the final manuscript of Paper 08.

Re-runs the six original policies (determinism check against RAW_RESULTS/results.csv and herding diagnostics: server
switching rate and load oscillation) and adds two post hoc policies suggested by the discussion of the original
manuscript: 'twochoice' (better of two random servers by stale predicted latency) and 'seqgreedy_prio' (centralised
sequential greedy with URLLC slices placed first). N in {50, 100, 200, 300} x 10 seeds.
Output: 05_RESULTS/RAW_RESULTS/results_extended.csv
Usage: python run_extended.py [n_workers]
"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_experiments import NS, POLICIES, RAW, SEEDS, job  # noqa: E402

if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [(N, s, p) for N in NS for s in SEEDS for p in POLICIES + ["twochoice", "seqgreedy_prio"]]
    jobs.sort(key=lambda j: -(j[0] * (20 if j[2] in ("iql", "mfq") else 1)))
    with Pool(nw) as pool:
        out = pool.map(job, jobs)
    pd.DataFrame([o[0] for o in out]).to_csv(os.path.join(RAW, "results_extended.csv"), index=False)
    print("ALL DONE", flush=True)
