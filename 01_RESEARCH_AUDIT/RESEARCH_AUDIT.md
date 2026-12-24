# Research Audit — Paper 08 (MFRL-CARO)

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
