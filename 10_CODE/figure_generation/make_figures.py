"""Figures for Paper 08 (all values read from 05_RESULTS).
fig1_system     simulated system and the compared orchestration policies (diagram)
fig2_scaling    SLA violation, mean latency, URLLC SLA violation and energy versus number of slices (mean, 95% CI)
fig3_learning   training curves (mean reward per episode) of IQL and MF-Q, N = 100 and 300 (mean over seeds, 95% CI)
figS1_sens      sensitivity of IQL and MF-Q to learning rate and training budget (SLA violation, URLLC violation)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pubstyle as ps

PAPER = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(PAPER, "05_RESULTS", "RAW_RESULTS"); VER = os.path.join(PAPER, "05_RESULTS", "VERIFIED_RESULTS")
FIG = os.path.join(PAPER, "06_FIGURES")
ps.apply()
POL = ["static", "random", "greedy", "seqgreedy", "iql", "mfq"]
LAB = {"static": "Static (nearest)", "random": "Random", "greedy": "Greedy (simultaneous)", "seqgreedy": "Sequential greedy (central)",
       "iql": "Independent Q-learning", "mfq": "Mean-field Q (MFRL-CARO)"}
COL = {p: ps.SERIES[i] for i, p in enumerate(POL)}
MARK = dict(static="o", random="s", greedy="^", seqgreedy="D", iql="v", mfq="P")   # secondary encoding


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    g = dict(fc="#f3f3f1", ec=ps.INK2); b = dict(fc="#eef4fc", ec=ps.SERIES[0]); o = dict(fc="#fdf0ea", ec=ps.SERIES[1])
    s = ps.box(ax, 0.165, 0.72, 0.32, 0.36, "N slices (50-300)\nURLLC 20 % / eMBB 30 % / mMTC 50 %\nMarkov demand level\nPoisson task arrivals\n(D bits, C cycles, latency budget)", fs=6.0, **b)
    m = ps.box(ax, 0.835, 0.72, 0.32, 0.36, "10 MEC servers\nCPU 5-20 GHz, access 10-100 MHz\nM/M/1 compute + link delay\nDVFS energy kappa f^2 C", fs=6.0, **b)
    p = ps.box(ax, 0.5, 0.72, 0.26, 0.36, "Orchestration policy\n(every 1 s epoch, each slice\nselects a MEC server)", fs=6.8, **o)
    r = ps.box(ax, 0.5, 0.2, 0.98, 0.24, "Policies: static nearest server | random | greedy (simultaneous best response) | sequential greedy (central, full information)\n"
               "independent Q-learning (state: own demand) | mean-field Q-learning = MFRL-CARO (state: own demand + load of each server)\n"
               "Metrics: SLA violation (task-weighted), latency, URLLC violation and p95 latency, energy, overload, decision time", fs=5.6, **g)
    ps.arrow(ax, s, p); ps.arrow(ax, p, m); ps.arrow(ax, m, r, rad=0.0); ps.arrow(ax, p, r)
    ps.save(fig, os.path.join(FIG, "ARCHITECTURE"), "fig1_system")


def fig2():
    s = pd.read_csv(os.path.join(VER, "summary.csv"))
    panels = [("sla_violation", "SLA violation rate (all tasks)", False), ("latency_ms", "Mean latency (ms)", True),
              ("sla_violation_URLLC", "SLA violation rate (URLLC)", False), ("energy_J_per_s", "Server energy (J/s)", False)]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2)); Ns = sorted(s.N.unique())
    for ax, (m, title, logy) in zip(axes.flat, panels):
        for p in POL:
            d = s[(s.policy == p) & (s.metric == m)].sort_values("N")
            ax.plot(d.N, d["mean"], "-", marker=MARK[p], ms=4, lw=1.5, color=COL[p], label=LAB[p])
            ax.fill_between(d.N, d.ci_low, d.ci_high, color=COL[p], alpha=0.12, lw=0)
        ax.set_title(title, fontsize=8.5, loc="left"); ax.set_xticks(Ns); ax.set_xlabel("number of slices N")
        if logy:
            ax.set_yscale("log")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); ps.save(fig, os.path.join(FIG, "RESULTS"), "fig2_scaling")


def fig3():
    c = pd.read_csv(os.path.join(RAW, "curves.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    for ax, N in zip(axes, [100, 300]):
        for p in ["iql", "mfq"]:
            g = c[(c.N == N) & (c.policy == p)].groupby("episode").mean_reward
            mu, sd, n = g.mean(), g.std(), g.count()
            k = 5; mu_s = mu.rolling(k, min_periods=1).mean(); se = (sd / np.sqrt(n)).rolling(k, min_periods=1).mean()
            ax.plot(mu.index, mu_s, color=COL[p], lw=1.4, label=LAB[p])
            ax.fill_between(mu.index, mu_s - 1.96 * se, mu_s + 1.96 * se, color=COL[p], alpha=0.15, lw=0)
        ax.set_title(f"N = {N} slices", fontsize=8.5, loc="left"); ax.set_xlabel("training episode"); ax.set_ylabel("mean reward per slice-epoch")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); ps.save(fig, os.path.join(FIG, "RESULTS"), "fig3_learning")


def figS1():
    f = os.path.join(VER, "sensitivity_summary.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    cfgs = [(0.01, 200), (0.01, 1000), (0.1, 200), (0.1, 1000)]
    for ax, m, title in [(axes[0], "sla_violation", "SLA violation rate (all tasks)"), (axes[1], "sla_violation_URLLC", "SLA violation rate (URLLC)")]:
        x = np.arange(len(cfgs)) ; w = 0.2
        for k, (N, p) in enumerate([(100, "iql"), (100, "mfq"), (300, "iql"), (300, "mfq")]):
            v = [s[(s.N == N) & (s.policy == p) & (s.lr == lr) & (s.train_episodes == ne) & (s.metric == m)].iloc[0] for lr, ne in cfgs]
            ax.bar(x + (k - 1.5) * w, [r["mean"] for r in v], w * 0.9, color=COL[p], alpha=1.0 if N == 300 else 0.45,
                   yerr=[[r["mean"] - r.ci_low for r in v], [r.ci_high - r["mean"] for r in v]], error_kw=dict(lw=0.6, capsize=1.5),
                   label=f"{LAB[p].split(' (')[0]}, N = {N}")
        ax.set_xticks(x); ax.set_xticklabels([f"lr {lr}\n{ne} ep." for lr, ne in cfgs], fontsize=6.8)
        ax.set_title(title, fontsize=8.5, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.8, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1)); ps.save(fig, os.path.join(FIG, "SUPPLEMENTARY"), "figS1_sens")


if __name__ == "__main__":
    fns = dict(fig1=fig1, fig2=fig2, fig3=fig3, figS1=figS1)
    for k in sys.argv[1:] or list(fns):
        fns[k](); print("ok", k)
