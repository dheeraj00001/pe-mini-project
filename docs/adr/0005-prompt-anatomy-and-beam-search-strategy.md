# 5. Prompt Anatomy and ProTeGi Beam Search Strategy

Date: 2026-11-16
Status: Accepted

## Context

We must determine the structural representation of the target prompts ($P_{SQL}$ and $P_{QO}$) and the search parameters for the ProTeGi iterative optimization loop to ensure stable convergence without local optima trapping.

## Decision

We adopt a **Dual-Component Prompt Anatomy with Beam Search**:
1. **Prompt Anatomy**: Each prompt candidate is partitioned into two distinct modular sections:
   - *Operational Directives*: Explicit reasoning heuristics, schema grounding rules, and operator selection guidelines.
   - *Exemplar Bank*: A small, curated set of 2–3 few-shot demonstration pairs illustrating complex relational patterns and valid hint formations.
2. **Textual Gradient Mutation**: The Critic LLM (**Gemma 4 E4B**) diagnoses whether mini-batch failures stem from ambiguous operational directives or absent query topological exemplars. The Optimizer LLM (**Gemma 4 E4B**) selectively rewrites the directives or substitutes deficient exemplars.
3. **Beam Search & Exploration Budget**:
   - Beam Width $B = 4$ (top 4 candidate prompts retained per generation).
   - Expansion Factor $k = 3$ (each parent prompt generates 3 gradient-directed candidate variations, yielding 12 candidates per step).
   - Mini-batch scoring: Evaluated across 16–24 Spider training instances, using UCB bandit pruning to discard unpromising candidates early.

## Consequences

- Prompts balance high-level abstract reasoning rules with concrete grounding examples for both Qwen2.5-Coder-3B-Instruct and Gemma 4 E4B.
- Prevents catastrophic prompt drift by maintaining multiple diverse prompt lineages in parallel.
- Requires managing token context budgets carefully to ensure few-shot exemplars fit within model context windows.
