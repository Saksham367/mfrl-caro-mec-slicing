"""Statistics for Paper 08 from 05_RESULTS/RAW_RESULTS/results.csv (and results_sensitivity.csv when present).

Per policy and N: mean over the 10 seeds (each seed = one network instance) with a 95% t-interval.
Pre-specified comparisons (paired by seed): MF-Q (MFRL-CARO) versus IQL, static, random, greedy and seqgreedy, for the
metrics task-weighted SLA violation rate, mean latency, URLLC SLA violation rate and energy; two-sided Wilcoxon
signed-rank test (exact, n = 10), Holm adjustment over the 5 comparisons within each metric and N.
Outputs: VERIFIED_RESULTS/summary.csv, STATISTICS/comparisons.csv, VERIFIED_RESULTS/sensitivity_summary.csv
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(PAPER, "05_RESULTS", "RAW_RESULTS"); VER = os.path.join(PAPER, "05_RESULTS", "VERIFIED_RESULTS")
ST = os.path.join(PAPER, "05_RESULTS", "STATISTICS")
for d in (VER, ST):
    os.makedirs(d, exist_ok=True)
METRICS = ["sla_violation", "latency_ms", "sla_violation_URLLC", "energy_J_per_s", "p95_latency_ms_URLLC", "overload_rate",
           "mean_reward", "decision_ms_per_epoch", "cpu_util_std"]
PRIMARY = ["sla_violation", "latency_ms", "sla_violation_URLLC", "energy_J_per_s"]


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def summ(df, keys):
    rows = []
    for k, g in df.groupby(keys):
        for m in METRICS:
            v = g[m].values; n = len(v); mu = v.mean(); se = v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            t = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
            rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), metric=m, mean=mu, ci_low=mu - t * se, ci_high=mu + t * se, n=n))
    return pd.DataFrame(rows)


def main():
    r = pd.read_csv(os.path.join(RAW, "results.csv"))
    summ(r, ["policy", "N"]).to_csv(os.path.join(VER, "summary.csv"), index=False)
    comp = []
    for N, g in r.groupby("N"):
        w = g.pivot(index="seed", columns="policy")
        for m in PRIMARY:
            fam = []
            for ref in ["iql", "static", "random", "greedy", "seqgreedy"]:
                a, b = w[(m, "mfq")].values, w[(m, ref)].values
                d = a - b
                p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(a, b).pvalue
                fam.append(dict(N=N, metric=m, policy="mfq", reference=ref, mean_diff=d.mean(), median_diff=np.median(d),
                                wins=int((d < 0).sum()) if m != "mean_reward" else int((d > 0).sum()), n=len(d), p_raw=p))
            for f, adj in zip(fam, holm([f["p_raw"] for f in fam])):
                f["p_holm"] = adj
            comp += fam
    pd.DataFrame(comp).to_csv(os.path.join(ST, "comparisons.csv"), index=False)
    s = os.path.join(RAW, "results_sensitivity.csv")
    if os.path.exists(s):
        summ(pd.read_csv(s), ["policy", "N", "lr", "train_episodes"]).to_csv(os.path.join(VER, "sensitivity_summary.csv"), index=False)
    print(pd.DataFrame(comp).round(4).to_string())


if __name__ == "__main__":
    main()
