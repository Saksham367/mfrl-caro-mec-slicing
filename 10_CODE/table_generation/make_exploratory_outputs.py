"""Table for the exploratory analyses of Paper 08 (added 2026-10-16; see evaluation/exploratory_extra.py).
tableE_explore.tex  per N: Kendall tau between reward and operational metrics; Spearman rho of instance load with the
                    MF-Q - IQL SLA difference; instances where MF-Q beat IQL; median episodes to convergence
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.dirname(os.path.dirname(HERE))
ST = os.path.join(PAPER, "05_RESULTS", "STATISTICS"); OUT = os.path.join(PAPER, "07_TABLES", "FINAL"); NL = " \\\\\n"


def sg(x):
    t = f"{x:.2f}"
    return t.replace("-", "$-$") if float(t) != 0 else "0.00"


def main():
    A = pd.read_csv(os.path.join(ST, "exploratory_alignment.csv")).set_index("N")
    L = pd.read_csv(os.path.join(ST, "exploratory_load.csv")); L = L[L.N != "pooled"].assign(N=lambda d: d.N.astype(int)).set_index("N")
    C = pd.read_csv(os.path.join(ST, "exploratory_convergence.csv"))
    body = ("\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Kendall $\\tau$: reward vs} & \\multicolumn{2}{c}{Instance load} & Episodes to converge \\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n$N$ & SLA viol. & Latency & URLLC viol. & Energy & $\\rho$ with MF-Q$-$IQL & MF-Q better & IQL / MF-Q" + NL + "\\midrule\n")
    for n in A.index:
        c = C[C.N == n].set_index("policy").episode_within5
        body += (f"{n} & {sg(A.loc[n, 'tau_reward_sla_violation'])} & {sg(A.loc[n, 'tau_reward_latency_ms'])} & {sg(A.loc[n, 'tau_reward_sla_violation_URLLC'])} & "
                 f"{sg(A.loc[n, 'tau_reward_energy_J_per_s'])} & {sg(L.loc[n, 'rho_load_mfq_iql'])} & {int(L.loc[n, 'mfq_better_instances'])}/{int(L.loc[n, 'n'])} & "
                 f"{c['iql']:g} / {c['mfq']:g}" + NL)
    body += "\\bottomrule\n\\end{tabular}\n"
    open(os.path.join(OUT, "tableE_explore.tex"), "w", encoding="utf-8").write(body)
    print(body)


if __name__ == "__main__":
    main()
