"""LaTeX tables for Paper 08 generated from 05_RESULTS (no hand-typed result numbers).
table1_params    simulation parameters (from mec_sim constants)
table2_results   SLA violation, latency, URLLC violation, URLLC p95 latency and energy per policy, N = 100 and 300
table3_compare   paired comparisons MF-Q vs each policy (mean difference, wins, Holm p), all N
tableS1_sens     learner sensitivity (learning rate x training episodes)
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
import mec_sim as ms

PAPER = os.path.dirname(os.path.dirname(HERE))
VER = os.path.join(PAPER, "05_RESULTS", "VERIFIED_RESULTS"); ST = os.path.join(PAPER, "05_RESULTS", "STATISTICS")
OUT = os.path.join(PAPER, "07_TABLES", "FINAL"); os.makedirs(OUT, exist_ok=True)
POL = ["static", "random", "greedy", "seqgreedy", "iql", "mfq"]
LAB = {"static": "Static", "random": "Random", "greedy": "Greedy (simult.)", "seqgreedy": "Seq. greedy (central)",
       "iql": "IQL", "mfq": "MF-Q (MFRL-CARO)"}
NL = " \\\\\n"


def w(name, body):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(body)


def t1():
    rows = [("MEC servers", f"{ms.M}; CPU $F_j\\sim U(5,20)$ GHz; bandwidth $B_j\\sim U(10,100)$ MHz at 5 bit/s/Hz"),
            ("Area; propagation", "1 km $\\times$ 1 km; 0.5 ms + 2 ms/km"),
            ("Slices", "$N\\in\\{50,100,200,300\\}$; URLLC 20\\%, eMBB 30\\%, mMTC 50\\%"),
            ("URLLC / eMBB / mMTC rate", " / ".join(f"{r:g}" for r in ms.RATE) + " tasks/s (times demand level 0.5, 1 or 1.5)"),
            ("Task input $D$", " / ".join(f"{d / 1e6:g}" for d in ms.DSIZE) + " Mbit"),
            ("Task CPU $C$", " / ".join(f"{c / 1e9:g}" for c in ms.CYC) + " Gcycles"),
            ("Latency budget", " / ".join(f"{l * 1e3:g}" for l in ms.LMAX) + " ms"),
            ("Energy", "$\\kappa f_j^2 C$, $\\kappa=10^{-28}$"),
            ("Decision epoch; episode", f"1 s; {ms.EPOCHS} epochs (first 5 not evaluated)"),
            ("Reward", "$-\\min(T/L_{\\max},5)-0.2\\,E/E_{\\mathrm{ref}}-\\mathbb{1}[T>L_{\\max}]$"),
            ("Learning (IQL, MF-Q)", "tabular TD(0), learning rate 0.01, discount 0.9, 200 episodes, $\\epsilon$ 1.0$\\rightarrow$0.05"),
            ("MF-Q mean field", "load bin of each server in the previous epoch: $<$0.3, 0.3--0.6, 0.6--0.85, $\\ge$0.85"),
            ("Evaluation", "20 episodes, $\\epsilon=0$, identical random stream for all policies; 10 network instances (seeds)")]
    body = "\\footnotesize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lp{8.3cm}@{}}\n\\toprule\nParameter & Value" + NL + "\\midrule\n"
    body += "".join(f"{a} & {b}" + NL for a, b in rows) + "\\bottomrule\n\\end{tabular*}\n"
    w("table1_params.tex", body)


def t2():
    s = pd.read_csv(os.path.join(VER, "summary.csv"))
    mets = [("sla_violation", "SLA viol.", 3), ("latency_ms", "Latency (ms)", 0), ("sla_violation_URLLC", "URLLC viol.", 3),
            ("p95_latency_ms_URLLC", "URLLC p95 (ms)", 1), ("energy_J_per_s", "Energy (J/s)", 0)]
    body = ("\\scriptsize\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}ll" + "c" * len(mets) + "@{}}\n\\toprule\n$N$ & Policy & "
            + " & ".join(m[1] for m in mets) + NL + "\\midrule\n")
    for N in [100, 300]:
        for i, p in enumerate(POL):
            est, ci = [], []
            for m, _, dec in mets:
                x = s[(s.policy == p) & (s.N == N) & (s.metric == m)].iloc[0]
                est.append(f"{x['mean']:.{dec}f}"); ci.append(f"({x.ci_low:.{dec}f}--{x.ci_high:.{dec}f})")
            body += f"{N if i == 0 else ''} & {LAB[p]} & " + " & ".join(est) + NL + " & & " + " & ".join(ci) + NL
        body += "\\midrule\n" if N == 100 else ""
    body += ("\\bottomrule\n\\end{tabular*}\n\n\\smallskip\n{\\footnotesize Mean over 10 network instances with 95\\% t-interval (second row). "
             "SLA violation rates and latencies are weighted by the number of tasks; p95, 95th percentile; IQL, independent Q-learning.\\par}\n")
    w("table2_results.tex", body)


def t3():
    c = pd.read_csv(os.path.join(ST, "comparisons.csv"))
    mets = [("sla_violation", "SLA violation", 3), ("latency_ms", "Latency (ms)", 1), ("sla_violation_URLLC", "URLLC violation", 3)]
    body = ("\\scriptsize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}ll" + "c" * len(mets) + "@{}}\n\\toprule\n$N$ & MF-Q minus & "
            + " & ".join(m[1] for m in mets) + NL + "\\midrule\n")
    for N in sorted(c.N.unique()):
        for i, ref in enumerate(["iql", "static", "random", "greedy", "seqgreedy"]):
            cells = []
            for m, _, dec in mets:
                x = c[(c.N == N) & (c.metric == m) & (c.reference == ref)].iloc[0]
                cells.append(f"{x.mean_diff:+.{dec}f} [{x.wins}/10; {x.p_holm:.3f}]" + ("$^{*}$" if x.p_holm < 0.05 else ""))
            body += f"{N if i == 0 else ''} & {LAB[ref]} & " + " & ".join(cells) + NL
        body += "\\midrule\n" if N != max(c.N) else ""
    body += ("\\bottomrule\n\\end{tabular*}\n\n\\smallskip\n{\\footnotesize Mean paired difference (MF-Q minus reference; negative = MF-Q better) "
             "[number of the 10 network instances in which MF-Q was better; Holm-adjusted two-sided Wilcoxon signed-rank $p$ over the five references]. "
             "$^{*}p_\\mathrm{Holm}<0.05$. IQL, independent Q-learning.\\par}\n")
    w("table3_compare.tex", body)


def s1():
    f = os.path.join(VER, "sensitivity_summary.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    body = ("\\footnotesize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lllccc@{}}\n\\toprule\n$N$ & Policy & Learning rate; episodes & "
            "SLA violation & URLLC violation & Latency (ms)" + NL + "\\midrule\n")
    for N in [100, 300]:
        for p in ["iql", "mfq"]:
            for lr, ne in [(0.01, 200), (0.01, 1000), (0.1, 200), (0.1, 1000)]:
                g = s[(s.N == N) & (s.policy == p) & (s.lr == lr) & (s.train_episodes == ne)].set_index("metric")
                body += (f"{N} & {LAB[p]} & {lr:g}; {ne} & {g.loc['sla_violation', 'mean']:.3f} & {g.loc['sla_violation_URLLC', 'mean']:.3f} & "
                         f"{g.loc['latency_ms', 'mean']:.0f}" + NL)
        body += "\\midrule\n" if N == 100 else ""
    body += ("\\bottomrule\n\\end{tabular*}\n\n\\smallskip\n{\\footnotesize Mean over 10 network instances. The setting of the main analysis "
             "(0.01; 200) is that of the source draft. IQL, independent Q-learning.\\par}\n")
    w("tableS1_sens.tex", body)


if __name__ == "__main__":
    for f in (t1, t2, t3, s1):
        f(); print("ok", f.__name__)
