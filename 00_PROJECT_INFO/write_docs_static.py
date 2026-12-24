"""Write the static project, audit and journal documents of Paper 08 (run from the paper folder)."""
import os

docs = {
"00_PROJECT_INFO/PROJECT_OVERVIEW.md": """# Project Overview — Paper 08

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
""",
"00_PROJECT_INFO/STUDY_TYPE.md": "# Study type — Paper 08\nOriginal research; simulation benchmark. No human data.\n",
"00_PROJECT_INFO/RESEARCH_QUESTIONS.md": "# Research questions — Paper 08\n- RQ1: Does conditioning on the mean field (server loads) improve on independent Q-learning?\n- RQ2: How do the learned policies compare with static, random, myopic and centralised assignment as N grows?\n- RQ3: Are the conclusions robust to the learning rate and training budget?\n",
"00_PROJECT_INFO/HYPOTHESES.md": "# Hypotheses — Paper 08 (draft claims)\n- H1: MFRL-CARO reduces latency, SLA violations and energy compared with static allocation and conventional RL.\n- H2: MFRL-CARO converges faster and more stably than conventional RL.\n- Primary metric: task-weighted SLA violation rate. Comparisons: MF-Q vs each policy, Wilcoxon signed-rank with Holm adjustment.\n",
"00_PROJECT_INFO/RESEARCH_OBJECTIVES.md": "# Objectives — Paper 08\nTest the draft's claims in an open, reproducible benchmark with strong non-learning baselines.\n",
"00_PROJECT_INFO/CONTRIBUTIONS.md": "# Contributions — Paper 08\n1. An open MEC slicing benchmark.\n2. A negative result: mean-field conditioning did not help, and a simple centralised assignment was far better.\n3. Identification of herding under stale shared information as the mechanism.\n4. A sensitivity analysis of the learners.\n",
"00_PROJECT_INFO/AUTHOR_INFORMATION.md": "# Author information — Paper 08\nPending author input: names, affiliations, CRediT, funding, competing interests.\n",
"01_RESEARCH_AUDIT/RESEARCH_AUDIT.md": """# Research Audit — Paper 08 (MFRL-CARO)

Source: `NEW PAPER DRAFT.docx`. Audited 2026-10-08.

| Draft claim | Status | Decision |
|---|---|---|
| "MFRL-CARO achieves faster and more stable reduction" of latency; lower energy; lowest SLA violation; "utilisation improvement exceeds approximately 20–25 % under high load" | No simulator, code, seeds or numbers (figures not supplied with data) | **Not used**; tested in an open benchmark |
| Baselines: "Static allocation" and "RL orchestration" only | Weak; no strong non-learning baseline | Extended with random, simultaneous greedy and centralised sequential greedy |
| Architecture: context engine, SDN controller, NFV/MANO, slice orchestrator | Conceptual | Only the decision core (server selection) is modelled; stated as a limitation |
| Complexity O(N) vs O(N²) | Qualitative | Decision time measured |
| Parameters: 50–300 slices, 10 MEC, 10–100 MHz, 5–20 GHz, 200 episodes, lr 0.01, γ 0.9, Poisson | Usable | **Adopted** |
| Reward eq. 15 with utilisation bonus δU | Utilisation is fixed by the offered load, not by the assignment | δ = 0; load balance reported separately |
| References [1]–[15] | Partly incomplete | Replaced by a verified set (24/24) |
""",
"01_RESEARCH_AUDIT/DATA_AUDIT.md": "# Data Audit — Paper 08\nNo external data. All results come from the simulator (`10_CODE/experiments/mec_sim.py`), with seeds listed in `13_REPRODUCIBILITY`.\n",
"03_JOURNAL/JOURNAL_SELECTION.md": """# Journal Selection — Paper 08

**Selected: Computer Communications** (Elsevier). Indexed in SCIE and Scopus.

| Check | Result (2026-10-08) |
|---|---|
| Indexing | SCIE-indexed Elsevier journal |
| Scope fit | Networking, edge computing and resource management. Benchmark and simulation studies are in scope |
| Legitimacy | Long-standing Elsevier title |
| Distinct from the other papers | Yes |
""",
"03_JOURNAL/JOURNAL_REQUIREMENTS.md": "# Computer Communications requirements (verify at submission)\n- Research paper.\n- Abstract up to about 250 words (unstructured).\n- Highlights 3–5 bullets of at most 85 characters each.\n- 1–7 keywords.\n- elsarticle template accepted.\n- Declarations: CRediT, competing interests, funding, data availability, generative AI.\n",
"03_JOURNAL/BACKUP_JOURNALS.md": "# Backup journals — Paper 08\n1. Computer Networks (Elsevier, SCIE)\n2. Journal of Network and Computer Applications (Elsevier, SCIE)\n3. IEEE Access (SCIE)\n",
"03_JOURNAL/SUBMISSION_STRATEGY.md": "# Submission strategy — Paper 08\nPresent the paper as a reproducible negative or benchmark study, not as a new orchestration framework. The cover letter explains that the draft's framework was implemented as specified and its claimed benefits were not reproduced.\n",
}

if __name__ == "__main__":
    for p, t in docs.items():
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").write(t)
    print("wrote", len(docs))
