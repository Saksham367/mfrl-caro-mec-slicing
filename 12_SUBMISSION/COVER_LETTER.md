[Date]

Editor-in-Chief
*Computer Communications*

Dear Editor,

We submit our manuscript, **"Does mean-field reinforcement learning improve edge-server selection for network slices? A reproducible benchmark against simple and centralised baselines"**, for consideration as a research paper.

Mean-field multi-agent reinforcement learning is increasingly proposed for orchestrating resources among many network slices in multi-access edge computing. The usual argument is that conditioning each agent on aggregate system behaviour improves scalability and stability. Such proposals are rarely compared with strong non-learning baselines, and their code is seldom available. We implemented a mean-field Q-learning orchestrator exactly as formulated in an earlier, unpublished draft framework (MFRL-CARO). We compared it with independent Q-learning and four non-learning policies in an open simulator, on ten network instances per size and with identical evaluation randomness.

The main findings are:
- Mean-field conditioning never improved on independent Q-learning.
- A cheap centralised greedy assignment was far better than both learners in latency and SLA violations.
- The learners did protect latency-critical (URLLC) slices under heavy load.
- Simultaneous decisions on shared, stale load information caused herding, which explains both the failure of a myopic heuristic and the lack of benefit from the mean field.
- A sensitivity analysis showed that the conclusions do not depend on the learning rate or training budget.

We believe the paper will interest the journal's readers because it provides a reproducible benchmark and a cautionary, well-explained negative result for a popular class of methods. All code and raw results will be released.

The manuscript has not been published and is not under consideration elsewhere. It replaces an earlier unpublished draft by the authors whose performance claims were not supported by data; none of that draft's results are used. The use of an AI assistant for coding and drafting is declared in the manuscript.

Suggested reviewers: [AUTHOR INPUT REQUIRED]

Sincerely,
[Corresponding author name, affiliation, email — AUTHOR INPUT REQUIRED]
