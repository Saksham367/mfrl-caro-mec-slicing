"""Multi-access edge computing (MEC) slicing simulator for Paper 08 and the compared orchestration policies.

Environment (one decision epoch = 1 s; every slice chooses one MEC server per epoch)
  * M = 10 MEC servers placed uniformly in a 1 km x 1 km area; CPU capacity F_j ~ U(5, 20) GHz; access bandwidth
    B_j ~ U(10, 100) MHz with spectral efficiency 5 bit/s/Hz (source-draft ranges).
  * N slices (50-300) of three types placed uniformly in the area: URLLC 20 %, eMBB 30 %, mMTC 50 %.
      type    arrival rate (tasks/s)  input D (Mbit)  CPU C (Gcycles)  latency budget L_max (ms)
      URLLC   20                      0.05            0.01             10
      eMBB    10                      1.0             0.10             100
      mMTC    5                       0.01            0.005            1000
    Demand multiplier m_i(t) in {0.5, 1, 1.5} follows a Markov chain (stay 0.8, move to a neighbouring level 0.2);
    task arrivals are Poisson with rate m_i(t) * rate_type.
  * Latency of slice i on server j (M/M/1-type approximation of processor and link sharing):
      T_ij = D_i / (R_j (1 - rho_net_j)) + prop_ij + (C_i / F_j) / (1 - rho_cpu_j),
    with rho_cpu_j = sum_i lambda_i C_i / F_j and rho_net_j = sum_i lambda_i D_i / R_j over slices assigned to j,
    utilisations capped at 0.99 (overload is reported); prop_ij = 0.5 ms + 2 ms/km * distance.
  * Energy per task on server j: kappa * f_j^2 * C_i with kappa = 1e-28 (DVFS model of the source draft, eq. 9).
  * SLA violation: T_ij > L_max of the slice type.
Reward of agent i (source-draft eq. 15 with delta = 0): r_i = -min(T_i / L_max_i, 5) - 0.2 * E_i / E_ref - 1[T_i > L_max_i],
  with E_ref the energy of the slice's task on a 12.5 GHz server. The utilisation term is omitted because utilisation is
  determined by the offered load, not by the assignment (it is reported separately as load balance).

Policies
  static     each slice always uses its nearest server
  random     uniform random server every epoch
  greedy     least-latency heuristic: each slice picks the server with the lowest predicted latency given the loads of
             the previous epoch (context-aware, no learning); slices decide simultaneously
  seqgreedy  centralised sequential greedy (reference with full information): slices, in decreasing order of expected
             CPU demand, are assigned one at a time to the server that minimises their latency given the expected
             loads of the slices already placed (expected demand = current level x type rate)
  iql        independent Q-learning with parameters shared within each slice type; state = own demand level
  mfq        mean-field Q-learning (MFRL-CARO): state = own demand level; the Q-value of action j is also conditioned on
             the discretised load of server j in the previous epoch (the mean field: the empirical distribution of all
             agents' actions, summarised as server load), Q[type, demand, j, load_bin_j]
Learning: tabular TD(0) as in the source draft (learning rate 0.01, discount 0.9, 200 training episodes of 100 epochs),
  epsilon-greedy with epsilon decaying linearly from 1.0 to 0.05 over training; evaluation with epsilon = 0 on 20
  separate episodes.
"""
import numpy as np

TYPES = ["URLLC", "eMBB", "mMTC"]
SHARE = np.array([0.2, 0.3, 0.5])
RATE = np.array([20.0, 10.0, 5.0]); DSIZE = np.array([0.05, 1.0, 0.01]) * 1e6; CYC = np.array([0.01, 0.10, 0.005]) * 1e9
LMAX = np.array([10.0, 100.0, 1000.0]) * 1e-3
LEVELS = np.array([0.5, 1.0, 1.5]); KAPPA = 1e-28; M = 10; EPOCHS = 100
LOAD_BINS = np.array([0.3, 0.6, 0.85])     # utilisation bins: <0.3, 0.3-0.6, 0.6-0.85, >=0.85


class Env:
    def __init__(self, N, seed):
        rs = np.random.default_rng(seed)
        self.N = N; self.rs = rs
        self.F = rs.uniform(5e9, 20e9, M); self.R = rs.uniform(10e6, 100e6, M) * 5
        srv = rs.random((M, 2)); sl = rs.random((N, 2))
        self.typ = rs.choice(3, N, p=SHARE)
        self.prop = 0.5e-3 + 2e-3 * np.linalg.norm(sl[:, None] - srv[None], axis=-1)    # N x M (s)
        self.nearest = self.prop.argmin(1)
        self.lam0 = RATE[self.typ]; self.D = DSIZE[self.typ]; self.C = CYC[self.typ]; self.L = LMAX[self.typ]
        self.Eref = KAPPA * (12.5e9) ** 2 * self.C

    def reset(self, rng):
        self.lvl = rng.integers(0, 3, self.N)
        self.rho_cpu = np.zeros(M); self.rho_net = np.zeros(M)
        return self.lvl.copy()

    def step(self, a, rng):
        """a: server index per slice. Returns per-slice latency, energy, violation, reward and server utilisations."""
        lam = rng.poisson(self.lam0 * LEVELS[self.lvl]).astype(float)          # tasks arriving this epoch (1 s)
        cpu = np.bincount(a, lam * self.C, M) / self.F; net = np.bincount(a, lam * self.D, M) / self.R
        overload = (cpu >= 1) | (net >= 1)
        rc = np.minimum(cpu, 0.99); rn = np.minimum(net, 0.99)
        T = self.D / (self.R[a] * (1 - rn[a])) + self.prop[np.arange(self.N), a] + (self.C / self.F[a]) / (1 - rc[a])
        E = KAPPA * self.F[a] ** 2 * self.C
        V = T > self.L
        r = -np.minimum(T / self.L, 5.0) - 0.2 * E / self.Eref - V
        self.rho_cpu, self.rho_net = cpu, net
        # demand Markov chain
        u = rng.random(self.N); move = u < 0.2; d = np.where(rng.random(self.N) < 0.5, -1, 1)
        self.lvl = np.where(move, np.clip(self.lvl + d, 0, 2), self.lvl)
        return dict(T=T, E=E * lam, V=V, r=r, lam=lam, cpu=cpu, net=net, overload=overload)

    def predicted_latency(self):
        """Latency every slice would see on every server if loads stayed as in the previous epoch (N x M)."""
        rc = np.minimum(self.rho_cpu, 0.99); rn = np.minimum(self.rho_net, 0.99)
        return self.D[:, None] / (self.R[None] * (1 - rn[None])) + self.prop + (self.C[:, None] / self.F[None]) / (1 - rc[None])


def load_bin(rho):
    return np.digitize(np.maximum(rho[0], rho[1]), LOAD_BINS)                    # per server, 0..3


class Agent:
    def __init__(self, kind, lr=0.01, gamma=0.9):
        self.kind = kind; self.lr = lr; self.g = gamma
        self.Q = np.zeros((3, 3, M, 4)) if kind == "mfq" else np.zeros((3, 3, M))

    def qrow(self, env, s):
        if self.kind == "mfq":
            b = load_bin((env.rho_cpu, env.rho_net))
            return self.Q[env.typ, s][:, np.arange(M), b]                         # N x M (load of each server)
        return self.Q[env.typ, s]

    def act(self, env, s, eps, rng):
        q = self.qrow(env, s)
        a = np.argmax(q + 1e-9 * rng.random(q.shape), 1)
        explore = rng.random(env.N) < eps
        a[explore] = rng.integers(0, M, explore.sum())
        return a

    def update(self, env, s, a, b_prev, r, s2):
        q_next = self.qrow(env, s2).max(1)                                        # uses the new mean field
        if self.kind == "mfq":
            idx = (env.typ, s, a, b_prev[a])
        else:
            idx = (env.typ, s, a)
        td = r + self.g * q_next - self.Q[idx]
        np.add.at(self.Q, idx, self.lr * td)


def policy_actions(kind, env, s, agent, eps, rng):
    if kind == "static":
        return env.nearest.copy()
    if kind == "random":
        return rng.integers(0, M, env.N)
    if kind == "greedy":
        return env.predicted_latency().argmin(1)
    if kind == "twochoice":
        # post hoc remedy for herding (Mitzenmacher 2000): the better of two random servers by stale predicted latency
        pl = env.predicted_latency(); c = rng.integers(0, M, (env.N, 2))
        better = pl[np.arange(env.N), c[:, 0]] <= pl[np.arange(env.N), c[:, 1]]
        return np.where(better, c[:, 0], c[:, 1])
    if kind in ("seqgreedy", "seqgreedy_prio"):
        lam = env.lam0 * LEVELS[env.lvl]; cpu = np.zeros(M); net = np.zeros(M); a = np.zeros(env.N, int)
        order = np.argsort(-lam * env.C)
        if kind == "seqgreedy_prio":                    # post hoc: URLLC slices first, then by CPU demand
            order = order[np.argsort(env.typ[order] != 0, kind="stable")]
        for i in order:
            c2 = np.minimum(cpu + lam[i] * env.C[i] / env.F, 0.99); n2 = np.minimum(net + lam[i] * env.D[i] / env.R, 0.99)
            T = env.D[i] / (env.R * (1 - n2)) + env.prop[i] + (env.C[i] / env.F) / (1 - c2)
            j = int(np.argmin(T)); a[i] = j
            cpu[j] += lam[i] * env.C[i] / env.F[j]; net[j] += lam[i] * env.D[i] / env.R[j]
        return a
    return agent.act(env, s, eps, rng)


def run_episode(kind, env, agent, eps, rng, learn):
    s = env.reset(rng); out = []
    for t in range(EPOCHS):
        b_prev = load_bin((env.rho_cpu, env.rho_net))
        a = policy_actions(kind, env, s, agent, eps, rng)
        o = env.step(a, rng); o["a"] = a                                            # actions kept for diagnostics
        s2 = env.lvl.copy()
        if learn:
            agent.update(env, s, a, b_prev, o["r"], s2)
        s = s2
        if t >= 5:                                                                  # skip warm-up epochs (empty history)
            out.append(o)
    return out


def summarise(outs, env):
    T = np.concatenate([o["T"] for o in outs]); typ = np.tile(env.typ, len(outs)); lam = np.concatenate([o["lam"] for o in outs])
    V = np.concatenate([o["V"] for o in outs]); r = np.concatenate([o["r"] for o in outs])
    w = lam                                                                         # task-weighted statistics
    res = dict(mean_reward=float(r.mean()), latency_ms=float((T * w).sum() / w.sum() * 1e3),
               energy_J_per_s=float(np.mean([o["E"].sum() for o in outs])),
               sla_violation=float((V * w).sum() / w.sum()),
               overload_rate=float(np.mean([o["overload"].mean() for o in outs])),
               cpu_util_mean=float(np.mean([np.minimum(o["cpu"], 1).mean() for o in outs])),
               cpu_util_std=float(np.mean([np.minimum(o["cpu"], 1).std() for o in outs])))
    # herding diagnostics: share of slices that change server between consecutive epochs, and the mean over servers of
    # the temporal SD of CPU utilisation (load oscillation); computed within each episode of EPOCHS - 5 recorded epochs
    n_ep = len(outs) // (EPOCHS - 5) if len(outs) >= EPOCHS - 5 else 1
    sw, osc = [], []
    for e in range(n_ep):
        seg = outs[e * (EPOCHS - 5):(e + 1) * (EPOCHS - 5)]
        if "a" in seg[0]:
            A = np.array([o["a"] for o in seg]); sw.append(float((A[1:] != A[:-1]).mean()))
        U = np.array([np.minimum(o["cpu"], 1.5) for o in seg]); osc.append(float(U.std(0).mean()))
    res.update(switch_rate=float(np.mean(sw)) if sw else np.nan, load_oscillation=float(np.mean(osc)))
    for k, name in enumerate(TYPES):
        m = typ == k
        res[f"latency_ms_{name}"] = float((T[m] * w[m]).sum() / max(w[m].sum(), 1) * 1e3)
        res[f"sla_violation_{name}"] = float((V[m] * w[m]).sum() / max(w[m].sum(), 1))
        res[f"p95_latency_ms_{name}"] = float(np.percentile(np.repeat(T[m], np.minimum(w[m], 50).astype(int)), 95) * 1e3) if w[m].sum() else np.nan
    return res
