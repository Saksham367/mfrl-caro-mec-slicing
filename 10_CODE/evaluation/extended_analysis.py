"""Extended (post hoc) analyses for the final manuscript of Paper 08, from RAW_RESULTS/results_extended.csv.

  * herding diagnostics per policy and N: server switching rate, load oscillation (mean over servers of the temporal SD
    of CPU utilisation), overload rate (mean and 95% t-interval over 10 instances)
  * post hoc policies: two-choice (vs MF-Q, IQL and random) and URLLC-first sequential greedy (vs sequential greedy);
    paired two-sided Wilcoxon signed-rank tests over the 10 instances, Holm-adjusted within metric and N
  * determinism check: re-run original policies equal results.csv
  * load trace: CPU utilisation of every server over one evaluation episode (N = 200, instance 0) for greedy, IQL, MF-Q
  * variability across instances (coefficient of variation of the SLA violation rate)
  * code size
Outputs: 05_RESULTS/STATISTICS/extended/*, 06_FIGURES/RESULTS/figE1_herding.*, 07_TABLES/FINAL/tableE_*.tex
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as tdist, wilcoxon

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "experiments")); sys.path.insert(0, os.path.join(HERE, "figure_generation"))
import mec_sim as ms  # noqa: E402
import pubstyle  # noqa: E402

PAPER = os.path.dirname(HERE)
RAW = os.path.join(PAPER, "05_RESULTS", "RAW_RESULTS"); OUT = os.path.join(PAPER, "05_RESULTS", "STATISTICS", "extended")
TAB = os.path.join(PAPER, "07_TABLES", "FINAL"); FIG = os.path.join(PAPER, "06_FIGURES", "RESULTS")
os.makedirs(OUT, exist_ok=True)
LAB = {"static": "Static", "random": "Random", "greedy": "Greedy (sim.)", "seqgreedy": "Seq. greedy", "iql": "IQL", "mfq": "MF-Q",
       "twochoice": "Two-choice$^{a}$", "seqgreedy_prio": "Seq. greedy URLLC-first$^{a}$"}
ORDER = ["static", "random", "greedy", "seqgreedy", "iql", "mfq", "twochoice", "seqgreedy_prio"]


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def ci(v):
    v = np.asarray(v, float); m = v.mean(); h = tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def code_loc(code_dir):
    loc = []
    for f in sorted(glob.glob(os.path.join(code_dir, "**", "*.py"), recursive=True)):
        n, in_doc = 0, False
        for line in open(f, encoding="utf-8"):
            s = line.strip(); q = s.count('"""') + s.count("'''")
            if q:
                if q % 2:
                    in_doc = not in_doc
                if s.startswith(('"""', "'''")) or in_doc or q % 2:
                    continue
            if in_doc or not s or s.startswith("#"):
                continue
            n += 1
        loc.append(dict(module=os.path.relpath(f, code_dir).replace("\\", "/"), lines=n))
    return pd.DataFrame(loc)


def load_trace(N=200, seed=0):
    env = ms.Env(N, seed); tr = {}
    for kind in ("greedy", "iql", "mfq"):
        agent = ms.Agent(kind) if kind in ("iql", "mfq") else None
        if agent is not None:
            rng = np.random.default_rng(1000 + seed)
            for ep in range(200):
                eps = 1.0 - 0.95 * ep / 199
                ms.run_episode(kind, env, agent, eps, rng, learn=True)
        rng = np.random.default_rng(5000 + seed)
        outs = ms.run_episode(kind, env, agent, 0.0, rng, learn=False)
        tr[kind] = np.array([np.minimum(o["cpu"], 1.5) for o in outs])
    return tr


def main():
    o = pd.read_csv(os.path.join(RAW, "results.csv")); e = pd.read_csv(os.path.join(RAW, "results_extended.csv"))
    m = o.merge(e, on=["N", "seed", "policy"], suffixes=("", "_x"))
    det = {c: float((m[c] - m[c + "_x"]).abs().max()) for c in ["sla_violation", "latency_ms", "sla_violation_URLLC", "energy_J_per_s"]}
    rows = []
    for (p, N), d in e.groupby(["policy", "N"]):
        r = dict(policy=p, N=N)
        for c in ["sla_violation", "latency_ms", "sla_violation_URLLC", "p95_latency_ms_URLLC", "switch_rate", "load_oscillation", "overload_rate"]:
            r[c], r[c + "_lo"], r[c + "_hi"] = ci(d.sort_values("seed")[c])
        r["sla_cv"] = float(d.sla_violation.std(ddof=1) / max(d.sla_violation.mean(), 1e-12))
        rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "summary_extended.csv"), index=False)

    comps = [("twochoice", "mfq"), ("twochoice", "iql"), ("twochoice", "random"), ("seqgreedy_prio", "seqgreedy"),
             ("mfq", "iql")]
    cr = []
    for N in sorted(e.N.unique()):
        for met in ["sla_violation", "latency_ms", "sla_violation_URLLC", "switch_rate", "load_oscillation"]:
            ps, recs = [], []
            for a, b in comps:
                x = e[(e.policy == a) & (e.N == N)].sort_values("seed")[met].values
                y = e[(e.policy == b) & (e.N == N)].sort_values("seed")[met].values
                d = x - y
                p = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
                ps.append(p); recs.append(dict(N=N, metric=met, a=a, b=b, delta=float(d.mean()), wins=int((d < 0).sum()), p=float(p)))
            for r, ph in zip(recs, holm(ps)):
                r["p_holm"] = float(ph); cr.append(r)
    C = pd.DataFrame(cr); C.to_csv(os.path.join(OUT, "comparisons_extended.csv"), index=False)
    tr = load_trace(); np.savez_compressed(os.path.join(OUT, "load_trace_N200_seed0.npz"), **tr)
    loc = code_loc(HERE); loc.to_csv(os.path.join(OUT, "code_loc.csv"), index=False)
    json.dump(dict(determinism_max_abs_diff=det, code=dict(modules=len(loc), lines=int(loc.lines.sum())),
                   trace_osc={k: float(v.std(0).mean()) for k, v in tr.items()}), open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(det); print(C[C.metric.isin(["sla_violation", "sla_violation_URLLC", "switch_rate", "load_oscillation"])].round(4).to_string())

    # ---------------- figure ----------------
    pubstyle.apply(); import matplotlib.pyplot as plt
    cols = {p: pubstyle.SERIES[i] for i, p in enumerate(ORDER)}
    fig = plt.figure(figsize=(7.2, 4.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    for k, (met, lab) in enumerate((("switch_rate", "Server-switching rate"), ("load_oscillation", "Load oscillation (SD of CPU util.)"),
                                    ("sla_violation", "SLA violation rate"))):
        ax = fig.add_subplot(gs[0, k])
        for p in ORDER:
            d = S[S.policy == p].sort_values("N")
            ax.plot(d.N, d[met], marker="o", ms=3, lw=1.2, color=cols[p], label=LAB[p].replace("$^{a}$", "*"))
        ax.set_xlabel("Number of slices"); ax.set_title(f"({'abc'[k]}) {lab}", loc="left", fontsize=8)
    h, l = fig.axes[0].get_legend_handles_labels()
    for k, kind in enumerate(("greedy", "iql", "mfq")):
        ax = fig.add_subplot(gs[1, k]); U = tr[kind][:30]
        for j in range(U.shape[1]):
            ax.plot(np.arange(len(U)), U[:, j], lw=0.7, marker=".", ms=2, color=pubstyle.SERIES[j % len(pubstyle.SERIES)], alpha=0.8)
        ax.set_ylim(0, 1.55); ax.set_xlabel("Evaluation epoch (first 30)"); ax.set_ylabel("CPU utilisation" if k == 0 else "")
        ax.set_title(f"({'def'[k]}) {LAB[kind]}: 10 servers, N = 200", loc="left", fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.legend(h, l, loc="lower center", ncol=8, fontsize=6.2, frameon=False)
    pubstyle.save(fig, FIG, "figE1_herding")

    # ---------------- tables ----------------
    L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule", r"$N$ & Policy & Switching rate & Load oscillation & Overload rate & SLA viol. & URLLC viol. \\", r"\midrule"]
    for N in sorted(S.N.unique()):
        for i, p in enumerate(ORDER):
            d = S[(S.policy == p) & (S.N == N)].iloc[0]
            L.append((f"{N}" if i == 0 else "") + f" & {LAB[p]} & {d.switch_rate:.3f} & {d.load_oscillation:.3f} & {d.overload_rate:.3f} & {d.sla_violation:.3f} & {d.sla_violation_URLLC:.3f}" + r" \\")
        if N != S.N.max():
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_herding.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\begin{tabular}{@{}lllcccc@{}}", r"\toprule", r"Comparison & Metric & & $N=50$ & $N=100$ & $N=200$ & $N=300$ \\", r"\midrule"]
    names = {"sla_violation": "SLA viol.", "latency_ms": "Latency (ms)", "sla_violation_URLLC": "URLLC viol.", "switch_rate": "Switching", "load_oscillation": "Oscillation"}
    for a, b in comps:
        for met in ["sla_violation", "sla_violation_URLLC", "switch_rate", "load_oscillation"] if (a, b) == ("mfq", "iql") else ["sla_violation", "latency_ms", "sla_violation_URLLC"]:
            cells = []
            for N in sorted(e.N.unique()):
                r = C[(C.a == a) & (C.b == b) & (C.N == N) & (C.metric == met)].iloc[0]
                fmt = "{:+.1f}" if met == "latency_ms" else "{:+.3f}"
                cells.append(fmt.format(r.delta) + ("$^{*}$" if r.p_holm < 0.05 else ""))
            L.append(f"{LAB[a].replace('$^{a}$', '')} $-$ {LAB[b].replace('$^{a}$', '')} & {names[met]} & & " + " & ".join(cells) + r" \\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_posthoc.tex"), "w").write("\n".join(L) + "\n")
    roles = {"experiments/mec_sim.py": "MEC slicing environment, policies, learners, metrics and herding diagnostics",
             "experiments/run_experiments.py": "main experiment and sensitivity analysis", "experiments/run_extended.py": "post hoc policies and diagnostics",
             "evaluation/evaluate.py": "summaries, confidence intervals, paired tests", "evaluation/extended_analysis.py": "herding, post hoc policy and trace analyses",
             "figure_generation/make_figures.py": "figures", "figure_generation/pubstyle.py": "figure style", "table_generation/make_tables.py": "LaTeX tables"}
    L = [r"\begin{tabular}{@{}p{5.2cm}p{6.6cm}r@{}}", r"\toprule", r"Module & Role & Lines \\", r"\midrule"]
    for _, r in loc.iterrows():
        L.append(r"\texttt{" + r["module"].replace("_", r"\_").replace("/", r"/\allowbreak{}") + "} & " + roles.get(r["module"], "") + f" & {r['lines']}" + r" \\")
    L += [r"\midrule", f"Total ({len(loc)} modules) & & {int(loc.lines.sum())}" + r" \\", r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_code.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
