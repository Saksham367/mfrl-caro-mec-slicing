# Project Overview — Paper 08

**Working title:** Does mean-field reinforcement learning improve edge-server selection for network slices? A reproducible benchmark against simple and centralised baselines.

**Source draft:** `NEW PAPER DRAFT.docx` (about 4,600 words): "Intelligent Context-Aware Resource Orchestration Using Mean-Field Reinforcement Learning for B5G Edge Networks" (MFRL-CARO). It had no code, no simulator and no numerical results apart from "20–25 % utilisation improvement".

**What was done here**
1. Wrote an open MEC slicing simulator using the draft's parameter ranges:
   - 10 servers with 5–20 GHz CPUs and 10–100 MHz access bandwidth;
   - 50–300 slices of the URLLC/eMBB/mMTC types;
   - Poisson traffic and M/M/1-type latency;
   - the DVFS energy model and the reward of the draft's eq. 15.
2. Implemented MF-Q (MFRL-CARO: Q-values conditioned on each server's previous-epoch load), independent Q-learning, and four non-learning baselines: static, random, simultaneous greedy and centralised sequential greedy.
3. Ran 6 policies × 4 sizes × 10 network instances, with learning curves, paired Wilcoxon/Holm tests, and a post hoc learning-rate/training-budget sensitivity analysis.
