"""Semantic SQL Generator with PICARD Level 3 logit filtering and execution-based validation."""

from __future__ import annotations
from abc import ABC, abstractmethod
import logging
import re
from typing import Any, Callable, Optional, Sequence, Union
from sql_query_planning.catalog.models import SchemaCatalog
from sql_query_planning.catalog.serializer import CatalogContextSerializer
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import QueryResult
from sql_query_planning.generator.accuracy import ExecutionAccuracyEvaluator
from sql_query_planning.generator.models import (
    ExecutionAccuracyResult,
    SemanticGenerationResult,
    SemanticPrompt,
)
from sql_query_planning.generator.picard import PicardLevel3LogitFilter
from sql_query_planning.generator.prompt import create_default_semantic_prompt

logger = logging.getLogger(__name__)


class ModelBackend(ABC):
    """Abstract model interface for autoregressive SQL generation with logit filtering."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        logit_filter: Optional[PicardLevel3LogitFilter] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[str, int, int]:
        """Generates SQL text. Returns (generated_text, masked_tokens_count, total_tokens_count)."""
        pass


class MockModelBackend(ModelBackend):
    """Deterministic model backend for unit testing and offline environments."""

    def __init__(
        self,
        responses: Optional[list[str]] = None,
        token_sequences: Optional[list[list[tuple[str, float]]]] = None,
    ):
        self.responses = list(responses or [])
        self.token_sequences = token_sequences
        self._call_count = 0

    def generate(
        self,
        prompt: str,
        logit_filter: Optional[PicardLevel3LogitFilter] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[str, int, int]:
        # If explicit token candidate sequences were provided
        if self.token_sequences is not None:
            generated_tokens: list[str] = []
            prefix = ""
            masked_count = 0
            total_count = 0

            for step_candidates in self.token_sequences:
                total_count += len(step_candidates)
                tokens = [cand for cand, _ in step_candidates]
                logits = [logit for _, logit in step_candidates]

                if logit_filter is not None:
                    filtered_logits = logit_filter.filter_logits(prefix, tokens, logits)
                else:
                    filtered_logits = logits

                # Pick candidate with highest non-masked logit
                best_idx = None
                best_val = -float("inf")
                for idx, logit_val in enumerate(filtered_logits):
                    if logit_val == -float("inf") and logits[idx] > -float("inf"):
                        masked_count += 1
                    if logit_val > best_val:
                        best_val = logit_val
                        best_idx = idx

                if best_idx is not None:
                    chosen_token = tokens[best_idx]
                    generated_tokens.append(chosen_token)
                    prefix += chosen_token
                else:
                    # All masked
                    break

            return "".join(generated_tokens), masked_count, total_count

        # Otherwise return canned responses
        if self.responses:
            idx = min(self._call_count, len(self.responses) - 1)
            resp = self.responses[idx]
            self._call_count += 1
            return resp, 0, len(resp.split())

        return "SELECT 1;", 0, 2


class LocalQwenModelBackend(ModelBackend):
    """Local HuggingFace model backend for Qwen2.5-Coder-3B-Instruct."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-Coder-3B-Instruct",
        device: Optional[str] = None,
    ):
        self.model_name = model_name_or_path
        self.device = device
        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as err:
            raise ImportError(
                "transformers and torch must be installed to use LocalQwenModelBackend."
            ) from err

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )
        if device != "cuda":
            self._model.to(device)

    def generate(
        self,
        prompt: str,
        logit_filter: Optional[PicardLevel3LogitFilter] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[str, int, int]:
        self._load_model()
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self._model.device)

        logits_processor = []
        if logit_filter is not None:
            logit_filter.tokenizer = self._tokenizer
            logits_processor.append(logit_filter)

        with torch.no_grad():
            outputs = self._model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else 1.0,
                logits_processor=logits_processor if logits_processor else None,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][input_ids.shape[-1] :]
        generated_text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return generated_text, 0, len(new_tokens)


class SemanticSQLGenerator:
    """Semantic SQL Generation engine using Qwen2.5-Coder-3B-Instruct with PICARD Level 3 filtering."""

    def __init__(
        self,
        model_backend: Optional[ModelBackend] = None,
        executor: Optional[DatabaseExecutor] = None,
        default_prompt: Optional[SemanticPrompt] = None,
        accuracy_evaluator: Optional[ExecutionAccuracyEvaluator] = None,
        context_serializer: Optional[CatalogContextSerializer] = None,
    ):
        self.model_backend = model_backend or MockModelBackend()
        self.executor = executor
        self.default_prompt = default_prompt or create_default_semantic_prompt()
        self.accuracy_evaluator = accuracy_evaluator or ExecutionAccuracyEvaluator()
        self.context_serializer = context_serializer

    @staticmethod
    def clean_sql(raw_text: str) -> str:
        """Extracts and sanitizes SQL query from model output, stripping markdown fences and commentary."""
        text = raw_text.strip()
        # Check for ```sql ... ``` or ``` ... ```
        fence_match = re.search(r"```(?:sql)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if fence_match:
            text = fence_match.group(1).strip()

        # Find first SELECT or WITH
        start_match = re.search(r"\b(SELECT|WITH)\b", text, re.IGNORECASE)
        if start_match:
            text = text[start_match.start() :]

        # Cut off at first terminating semicolon
        semi_idx = text.find(";")
        if semi_idx != -1:
            text = text[: semi_idx + 1]
        else:
            # Append semicolon if missing
            text = text.strip() + ";"

        return text.strip()

    def generate(
        self,
        question: str,
        catalog: SchemaCatalog,
        prompt: Optional[SemanticPrompt] = None,
    ) -> SemanticGenerationResult:
        """Generates a constrained SQL query for the given question and schema catalog."""
        active_prompt = prompt or self.default_prompt
        serializer = self.context_serializer or CatalogContextSerializer(catalog=catalog)
        schema_context = serializer.serialize_schema_section()

        formatted_prompt = active_prompt.format_prompt(
            question=question,
            schema_context=schema_context,
        )

        logit_filter = PicardLevel3LogitFilter(catalog=catalog)
        raw_output, masked_count, total_count = self.model_backend.generate(
            prompt=formatted_prompt,
            logit_filter=logit_filter,
        )

        clean_query = self.clean_sql(raw_output)
        is_valid, validation_reason = logit_filter.check_prefix(clean_query)

        return SemanticGenerationResult(
            generated_sql=clean_query,
            raw_output=raw_output,
            is_valid_syntax=is_valid,
            is_valid_schema=is_valid,
            masked_tokens_count=masked_count,
            generation_tokens_count=total_count,
        )

    def generate_and_validate(
        self,
        question: str,
        catalog: SchemaCatalog,
        gold_sql: Optional[str] = None,
        prompt: Optional[SemanticPrompt] = None,
    ) -> SemanticGenerationResult:
        """Generates SQL and validates via sandboxed database execution and Execution Accuracy (EX) evaluation."""
        result = self.generate(question=question, catalog=catalog, prompt=prompt)

        # Mandatory execution-based validation
        if self.executor is not None:
            try:
                exec_result = self.executor.execute(result.generated_sql)
                result.execution_result = exec_result
                if exec_result.error:
                    result.is_executable = False
                    result.execution_error = exec_result.error
                    result.execution_accuracy = 0.0
                else:
                    result.is_executable = True
            except Exception as e:
                logger.error("Execution-based validation caught exception: %s", e)
                result.is_executable = False
                result.execution_error = str(e)
                result.execution_accuracy = 0.0

            # Execution Accuracy (EX) evaluation against gold query
            if gold_sql:
                try:
                    gold_result = self.executor.execute(gold_sql)
                    result.gold_result = gold_result
                    if result.is_executable and not gold_result.error and result.execution_result:
                        acc_res = self.accuracy_evaluator.evaluate(result.execution_result, gold_result)
                        result.accuracy_details = acc_res
                        result.execution_accuracy = 1.0 if acc_res.is_match else 0.0
                    else:
                        result.execution_accuracy = 0.0
                        if gold_result.error:
                            result.accuracy_details = ExecutionAccuracyResult(
                                is_match=False,
                                reason=f"Gold SQL execution failed: {gold_result.error}",
                            )
                        else:
                            result.accuracy_details = ExecutionAccuracyResult(
                                is_match=False,
                                reason=f"Candidate execution failed: {result.execution_error}",
                            )
                except Exception as e:
                    logger.error("Gold SQL execution failed: %s", e)
                    result.execution_accuracy = 0.0
                    result.accuracy_details = ExecutionAccuracyResult(
                        is_match=False,
                        reason=f"Gold execution exception: {str(e)}",
                    )

        return result
