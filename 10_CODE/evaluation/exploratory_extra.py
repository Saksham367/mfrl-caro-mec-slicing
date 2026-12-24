"""Exploratory analyses for Paper 08 (not pre-specified; added 2026-10-16 during manuscript expansion).

Inputs: 05_RESULTS/RAW_RESULTS/results.csv (6 policies x 4 sizes x 10 instances, evaluation stream) and curves.csv
(training curves of IQL and MF-Q, 200 episodes).
  1. Reward-objective alignment: per N, Kendall tau between the policies' mean reward and their SLA violation rate /
     mean latency / URLLC violation rate (instance-averaged), and per-instance Spearman rho between reward and SLA
     violation across policies.
  2. Instance load as a driver: offered CPU load of an instance = mean CPU utilisation under static assignment
     (policy-independent total load / capacity). Spearman rho, per N and pooled, between this load and (a) MF-Q - IQL
     SLA violation, (b) best learner - sequential greedy SLA violation.
  3. Convergence: per learner, N and instance, the first episode at which the 5-episode moving average of training
     reward comes within 5 % of the mean of the last 20 episodes (|gap| relative to |final|), and the SD of the last 20
     episodes (stability).
Outputs: 05_RESULTS/STATISTICS/exploratory_{alignment,load,convergence}.csv
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(PAPER, "05_RESULTS", "RAW_RESULTS"); STATS = os.path.join(PAPER, "05_RESULTS", "STATISTICS")


def main():
    R = pd.read_csv(os.path.join(RAW, "results.csv")); C = pd.read_csv(os.path.join(RAW, "curves.csv"))
    print(sorted(R.policy.unique()), sorted(C.policy.unique()))
    al = []
    for n, g in R.groupby("N"):
        m = g.groupby("policy").mean(numeric_only=True)
        row = dict(N=n)
        for k in ["sla_violation", "latency_ms", "sla_violation_URLLC", "energy_J_per_s"]:
            row[f"tau_reward_{k}"] = stats.kendalltau(m.mean_reward, -m[k])[0]
        row["best_by_reward"] = m.mean_reward.idxmax(); row["best_by_sla"] = m.sla_violation.idxmin(); row["best_by_latency"] = m.latency_ms.idxmin()
        rho = [stats.spearmanr(x.mean_reward, -x.sla_violation)[0] for _, x in g.groupby("seed")]
        row["median_instance_rho_reward_sla"] = float(np.median(rho)); row["min_instance_rho_reward_sla"] = float(np.min(rho))
        al.append(row)
    pd.DataFrame(al).to_csv(os.path.join(STATS, "exploratory_alignment.csv"), index=False)

    W = R.pivot_table(index=["N", "seed"], columns="policy", values="sla_violation")
    load = R[R.policy == "static"].set_index(["N", "seed"]).cpu_util_mean
    learners = [p for p in ["iql", "mfq"] if p in W.columns]
    seq = [c for c in W.columns if "seq" in c][0]
    D = pd.DataFrame(dict(load=load, mfq_minus_iql=W["mfq"] - W["iql"], best_learner_minus_seq=W[learners].min(1) - W[seq])).reset_index()
    ld = []
    for n, g in list(D.groupby("N")) + [("pooled", D)]:
        ld.append(dict(N=n, load_min=g.load.min(), load_max=g.load.max(),
                       rho_load_mfq_iql=stats.spearmanr(g.load, g.mfq_minus_iql)[0], p_load_mfq_iql=stats.spearmanr(g.load, g.mfq_minus_iql)[1],
                       rho_load_gap_seq=stats.spearmanr(g.load, g.best_learner_minus_seq)[0], p_load_gap_seq=stats.spearmanr(g.load, g.best_learner_minus_seq)[1],
                       mfq_better_instances=int((g.mfq_minus_iql < 0).sum()), n=len(g)))
    D.to_csv(os.path.join(STATS, "exploratory_load_instances.csv"), index=False)
    pd.DataFrame(ld).to_csv(os.path.join(STATS, "exploratory_load.csv"), index=False)

    cv = []
    for (n, s, p), g in C.groupby(["N", "seed", "policy"]):
        r = g.sort_values("episode").mean_reward.values; ma = pd.Series(r).rolling(5).mean().values
        fin = r[-20:].mean(); ok = np.where(np.abs(ma - fin) <= 0.05 * abs(fin))[0]
        cv.append(dict(N=n, seed=s, policy=p, final_reward=fin, episode_within5=int(ok[0] + 1) if len(ok) else np.nan, sd_last20=r[-20:].std(ddof=1)))
    V = pd.DataFrame(cv); V.to_csv(os.path.join(STATS, "exploratory_convergence_runs.csv"), index=False)
    S = V.groupby(["N", "policy"]).agg(final_reward=("final_reward", "mean"), episode_within5=("episode_within5", "median"),
                                       sd_last20=("sd_last20", "mean")).reset_index()
    pv = []
    for n, g in V.groupby("N"):
        a = g[g.policy == "mfq"].sort_values("seed"); b = g[g.policy == "iql"].sort_values("seed")
        pv.append(dict(N=n, p_episode=stats.wilcoxon(a.episode_within5.values, b.episode_within5.values).pvalue if (a.episode_within5.values != b.episode_within5.values).any() else 1.0,
                       p_sd=stats.wilcoxon(a.sd_last20.values, b.sd_last20.values).pvalue))
    S = S.merge(pd.DataFrame(pv), on="N"); S.to_csv(os.path.join(STATS, "exploratory_convergence.csv"), index=False)
    pd.set_option("display.width", 250)
    for f in ["alignment", "load", "convergence"]:
        print(pd.read_csv(os.path.join(STATS, f"exploratory_{f}.csv")).round(4).to_string())


if __name__ == "__main__":
    main()
