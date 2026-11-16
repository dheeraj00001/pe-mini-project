from __future__ import annotations
from typing import Union
from sql_query_planning.generator.models import SemanticPrompt
from sql_query_planning.optimizer.models import PhysicalPrompt


class SemanticCriticPromptFormatter:
    """Formats diagnostic critique prompts for Phase 1 Semantic SQL generation failures."""

    SYSTEM_INSTRUCTIONS = (
        "You are the Critic LLM (powered by Gemma 4 E4B) in an automated SQL query optimization loop.\n"
        "Your task is to analyze semantic SQL generation failures—specifically runtime compilation errors\n"
        "or tabular result set mismatches against the gold query benchmark—and emit a structured, four-field\n"
        "natural language diagnostic gradient in JSON format.\n\n"
        "Your output MUST be a valid JSON object with EXACTLY four fields:\n"
        "1. \"failure_symptom\": The empirical discrepancy observed during execution (e.g., compile error, row count mismatch, missing/extra rows).\n"
        "2. \"root_cause_analysis\": The technical relational database diagnosis (e.g., missing join predicate, improper aggregation, wrong column selection, incorrect filter).\n"
        "3. \"prompt_deficiency\": The exact location and nature of the omission, ambiguity, or misleading pattern in the active Target Prompt (in Operational Directives or Exemplars).\n"
        "4. \"directional_mutation_directive\": The concrete semantic instruction directing the Optimizer LLM on how to revise target prompt directives or exemplars in the opposite semantic direction of the diagnosed error.\n\n"
        "IMPORTANT RULES:\n"
        "- Ground your diagnosis strictly in the relational database schema and SQL syntax rules.\n"
        "- Do NOT provide superficial or generic feedback such as 'query failed' or 'improve prompt'.\n"
        "- Be specific about table and column names, relational operators, and prompt rules.\n"
        "- Output JSON only, enclosed in ```json ... ``` code fences."
    )

    def format_prompt(
        self,
        question: str,
        schema_context: str,
        failed_sql: str,
        error_or_diff: str,
        target_prompt: Union[SemanticPrompt, str],
    ) -> str:
        if isinstance(target_prompt, SemanticPrompt):
            lines = [f"Directives:\n{target_prompt.operational_directives.strip()}"]
            if target_prompt.exemplars:
                lines.append("Demonstrations:")
                for idx, ex in enumerate(target_prompt.exemplars, 1):
                    ex_lines = [f"Example {idx}:", f"Question: {ex.question.strip()}", f"SQL: {ex.sql.strip()}"]
                    if ex.explanation:
                        ex_lines.append(f"Explanation: {ex.explanation.strip()}")
                    lines.append("\n".join(ex_lines))
            prompt_text = "\n\n".join(lines)
        else:
            prompt_text = str(target_prompt)

        sections: list[str] = [
            "### Critic Diagnostic Task: Phase 1 (Semantic SQL Generation Failure)",
            self.SYSTEM_INSTRUCTIONS,
            "### Natural Language Question",
            question.strip(),
            "### Database Schema Catalog",
            schema_context.strip(),
            "### Failed Candidate SQL Query",
            failed_sql.strip(),
            "### Execution Feedback & Failure Signal",
            error_or_diff.strip(),
            "### Active Semantic Target Prompt Under Evaluation",
            prompt_text.strip(),
            "### Diagnostic Gradient JSON Specification",
            "Generate the diagnostic gradient in the following JSON format:\n"
            "```json\n"
            "{\n"
            '  "failure_symptom": "<detailed empirical symptom>",\n'
            '  "root_cause_analysis": "<relational root cause analysis>",\n'
            '  "prompt_deficiency": "<prompt deficiency in directives or exemplars>",\n'
            '  "directional_mutation_directive": "<actionable directive for prompt mutation>"\n'
            "}\n"
            "```",
        ]
        return "\n\n".join(sections).strip()


class PhysicalCriticPromptFormatter:
    """Formats diagnostic critique prompts for Phase 2 Physical Plan optimization regressions."""

    SYSTEM_INSTRUCTIONS = (
        "You are the Critic LLM (powered by Gemma 4 E4B) in an automated database physical query planning loop.\n"
        "Your task is to analyze physical plan regressions—such as Adaptive Timeout Guard cutoffs,\n"
        "latency slowdowns relative to native PostgreSQL baseline T_default, excessive buffer page reads,\n"
        "or ignored/rejected pg_hint_plan hints—and emit a structured, four-field diagnostic textual gradient.\n\n"
        "Your output MUST be a valid JSON object with EXACTLY four fields:\n"
        "1. \"performance_symptom\": The empirical performance regression observed during execution (e.g., timeout at 1.2x T_default, slowdown factor, buffer read spike, hint ignored by planner).\n"
        "2. \"root_cause_analysis\": The technical relational database diagnosis (e.g., cardinality misestimation triggering slow NestedLoop, HashJoin spilling to disk, wrong join order, invalid table alias).\n"
        "3. \"prompt_deficiency\": The exact location and nature of the omission, bad heuristic, or misleading demonstration in the active Physical Target Prompt.\n"
        "4. \"directional_mutation_directive\": The concrete semantic instruction directing the Optimizer LLM on how to revise physical planning directives or exemplars in the opposite semantic direction of the regression.\n\n"
        "IMPORTANT RULES:\n"
        "- Ground your diagnosis strictly in database execution plan tree operators, index access methods, and cardinality statistics.\n"
        "- Do NOT provide superficial or generic feedback such as 'plan slow' or 'improve hints'.\n"
        "- Identify exact plan node bottlenecks (e.g., SeqScan on unindexed relation, Cartesian product, memory spill).\n"
        "- Output JSON only, enclosed in ```json ... ``` code fences."
    )

    def format_prompt(
        self,
        sql: str,
        grounding_context: str,
        baseline_plan: str,
        actual_plan: str,
        latency_info: str,
        buffer_info: str,
        verification_status: str,
        target_prompt: Union[PhysicalPrompt, str],
    ) -> str:
        if isinstance(target_prompt, PhysicalPrompt):
            lines = [f"Directives:\n{target_prompt.operational_directives.strip()}"]
            if target_prompt.exemplars:
                lines.append("Demonstrations:")
                for idx, ex in enumerate(target_prompt.exemplars, 1):
                    ex_lines = [f"Example {idx}:", f"Target Query: {ex.sql.strip()}"]
                    if ex.baseline_plan_summary:
                        ex_lines.append(f"Baseline Plan Summary: {ex.baseline_plan_summary.strip()}")
                    ex_lines.append(f"Hints: {ex.hints.strip()}")
                    if ex.explanation:
                        ex_lines.append(f"Explanation: {ex.explanation.strip()}")
                    lines.append("\n".join(ex_lines))
            prompt_text = "\n\n".join(lines)
        else:
            prompt_text = str(target_prompt)

        sections: list[str] = [
            "### Critic Diagnostic Task: Phase 2 (Physical Plan Optimization Regression)",
            self.SYSTEM_INSTRUCTIONS,
            "### Target SQL Query",
            sql.strip(),
            "### Relational Grounding Context & Statistics",
            grounding_context.strip(),
            "### Baseline Execution Plan (Unhinted DBMS Default)",
            baseline_plan.strip(),
            "### Actual Executed Plan (Hint-Guided Execution)",
            actual_plan.strip(),
            "### Runtime Latency Telemetry",
            latency_info.strip(),
            "### Buffer Page Statistics",
            buffer_info.strip(),
            "### Hint-Application Verification Status",
            verification_status.strip(),
            "### Active Physical Target Prompt Under Evaluation",
            prompt_text.strip(),
            "### Diagnostic Gradient JSON Specification",
            "Generate the diagnostic gradient in the following JSON format:\n"
            "```json\n"
            "{\n"
            '  "performance_symptom": "<detailed empirical performance symptom>",\n'
            '  "root_cause_analysis": "<relational query plan root cause analysis>",\n'
            '  "prompt_deficiency": "<prompt deficiency in directives or exemplars>",\n'
            '  "directional_mutation_directive": "<actionable directive for physical prompt mutation>"\n'
            "}\n"
            "```",
        ]
        return "\n\n".join(sections).strip()
