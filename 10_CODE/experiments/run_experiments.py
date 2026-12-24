"""Experiments for Paper 08: 6 policies x N in {50, 100, 200, 300} x 10 seeds.

For every (N, seed) the environment (server capacities, positions, slice types) is identical across policies.
Learning policies are trained for 200 episodes (learning curves recorded) and then evaluated, like all policies, on the
same 20 evaluation episodes (separate random stream; epsilon = 0). Decision time per epoch is measured on the CPU.
Output: 05_RESULTS/RAW_RESULTS/results.csv, curves.csv
Usage: python run_experiments.py [n_workers] [sensitivity]
Sensitivity (post hoc): IQL and MF-Q with learning rate {0.01, 0.1} x {200, 1000} training episodes, N in {100, 300}.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mec_sim as ms

PAPER = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(PAPER, "05_RESULTS", "RAW_RESULTS"); os.makedirs(RAW, exist_ok=True)
LOCK = os.path.join(os.path.dirname(PAPER), "_TOOLS", "CPU_BUSY_P08.lock")
NS = [50, 100, 200, 300]; SEEDS = list(range(10)); POLICIES = ["static", "random", "greedy", "seqgreedy", "iql", "mfq"]
TRAIN_EP = 200; EVAL_EP = 20


def job(args):
    N, seed, kind = args[:3]
    lr, n_ep = (args[3], args[4]) if len(args) > 3 else (0.01, TRAIN_EP)
    env = ms.Env(N, seed); curves = []
    agent = ms.Agent(kind, lr=lr) if kind in ("iql", "mfq") else None
    if agent is not None:
        rng = np.random.default_rng(1000 + seed)
        for ep in range(n_ep):
            eps = 1.0 - (1.0 - 0.05) * ep / (n_ep - 1)
            outs = ms.run_episode(kind, env, agent, eps, rng, learn=True)
            s = ms.summarise(outs, env); curves.append(dict(N=N, seed=seed, policy=kind, episode=ep + 1, **s))
    rng = np.random.default_rng(5000 + seed)                     # identical evaluation stream for all policies
    t0 = time.perf_counter(); outs = []
    for ep in range(EVAL_EP):
        outs += ms.run_episode(kind, env, agent, 0.0, rng, learn=False)
    dt = (time.perf_counter() - t0) / (EVAL_EP * ms.EPOCHS) * 1e3
    res = dict(N=N, seed=seed, policy=kind, lr=lr, train_episodes=n_ep, decision_ms_per_epoch=dt, **ms.summarise(outs, env))
    return res, curves


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    if len(sys.argv) > 2 and sys.argv[2] == "sensitivity":
        # post hoc sensitivity of the learners to the draft's training budget: learning rate x episodes
        jobs = [(N, s, p, lr, ne) for N in [100, 300] for s in SEEDS for p in ["iql", "mfq"] for lr in [0.01, 0.1] for ne in [200, 1000]]
        open(LOCK, "w").write(f"Paper 08 sensitivity started {time.ctime()}\n")
        try:
            with Pool(nw) as pool:
                out = pool.map(job, jobs)
        finally:
            os.remove(LOCK)
        pd.DataFrame([o[0] for o in out]).to_csv(os.path.join(RAW, "results_sensitivity.csv"), index=False)
        print("SENSITIVITY DONE", flush=True); return
    jobs = [(N, s, p) for N in NS for s in SEEDS for p in POLICIES]
    open(LOCK, "w").write(f"Paper 08 started {time.ctime()}\n")
    try:
        with Pool(nw) as pool:
            out = pool.map(job, jobs)
    finally:
        os.remove(LOCK)
    pd.DataFrame([o[0] for o in out]).to_csv(os.path.join(RAW, "results.csv"), index=False)
    pd.DataFrame([c for o in out for c in o[1]]).to_csv(os.path.join(RAW, "curves.csv"), index=False)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
