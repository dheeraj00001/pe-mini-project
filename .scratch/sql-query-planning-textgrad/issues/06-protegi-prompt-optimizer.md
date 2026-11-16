# 06 — ProTeGi Prompt Optimizer with UCB Bandit Beam Search (`ProTeGiOptimizer`)

**What to build:**
A prompt optimization engine driven by natural language gradient descent (ProTeGi) using `Gemma 4 E4B` that iteratively refines target prompts through structured textual feedback and multi-armed bandit search. Represents each prompt candidate with a dual-component anatomy: Operational Directives (reasoning rules, schema grounding instructions, and physical operator heuristics) and an Exemplar Bank (curated few-shot demonstrations). In each optimization round, the Optimizer LLM applies aggregated diagnostic gradients (from Ticket 5) in the opposite semantic direction of diagnosed errors to generate $k=3$ mutated prompt variants per candidate. Manages a beam search pool of size $B=4$ and evaluates candidates across validation mini-batches using Upper Confidence Bound (UCB) bandit pruning. Implements explicit phase-specific objective reward functions, tracks candidate evaluation counts, computes UCB exploration-exploitation values, and prunes unpromising candidates early to maximize optimization sample efficiency.

**Blocked by:**
- 05 — Critic LLM Structured Dual-Interface Diagnostic Gradient Generator (`CriticLLM`).

**Status:** ready-for-agent

- [ ] Implement the dual-component prompt representation (`PromptCandidate`) maintaining modular `operational_directives` and an `exemplar_bank`.
- [ ] Build the prompt mutation engine using `Gemma 4 E4B`: consumes a parent prompt and aggregated diagnostic gradients (`SemanticDiagnosticGradient` or `PhysicalDiagnosticGradient`) to produce $k=3$ mutated prompt variants by editing directives or substituting deficient few-shot exemplars.
- [ ] Implement the Phase 1 semantic reward function: $R_{\text{semantic}} = \text{EX}$ (the fraction of validation mini-batch queries returning identical tabular results to benchmark ground truth).
- [ ] Implement the Phase 2 physical reward function: $R_{\text{physical}} = \mathbb{I}(\text{EX}=1 \land \text{verified}) \times \min\left(\frac{T_{\text{default}}}{T_{\text{hinted}}}, \text{MAX\_SPEEDUP}\right)$, penalizing timeouts, plan regressions, and ignored hints with zero reward.
- [ ] Implement the UCB selection policy: calculate $UCB_i = \bar{R}_i + c \sqrt{\frac{\ln N}{n_i}}$ using configurable exploration coefficient $c$ (default $c = \sqrt{2}$), tracking cumulative evaluations $N$ and per-candidate counts $n_i$.
- [ ] Implement beam pool management and pruning: maintain beam width $B=4$, expand each candidate by factor $k=3$ (yielding 12 variants), evaluate across validation mini-batches, prune underperforming candidates via UCB scores, and advance top candidates.
- [ ] Record complete prompt lineages, mutation directives, mini-batch reward histories, and UCB trajectories to reproducible JSONL trace files.
- [ ] Provide comprehensive unit tests verifying prompt candidate parsing, mathematical accuracy of UCB scores, phase-specific reward calculations, and candidate pruning mechanics.
