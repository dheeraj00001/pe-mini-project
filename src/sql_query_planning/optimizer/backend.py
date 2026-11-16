"""Model backend interfaces for Gemma 4 E4B Physical Plan Optimizer."""

from __future__ import annotations
from abc import ABC, abstractmethod
import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class GemmaModelBackend(ABC):
    """Abstract interface for reasoning model generating physical plan optimizer hints."""

    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        """Generates optimizer hints from grounding context and baseline plan."""
        pass


class MockGemmaModelBackend(GemmaModelBackend):
    """Deterministic mock model backend for unit testing and offline environments."""

    def __init__(
        self,
        responses: Optional[list[str]] = None,
        generator_fn: Optional[Callable[[str], str]] = None,
    ):
        self.responses = list(responses or [])
        self.generator_fn = generator_fn
        self._call_count = 0

    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        if self.generator_fn is not None:
            return self.generator_fn(prompt)

        if self.responses:
            idx = min(self._call_count, len(self.responses) - 1)
            resp = self.responses[idx]
            self._call_count += 1
            return resp

        return "/*+ */"


class LocalGemmaModelBackend(GemmaModelBackend):
    """Local HuggingFace model backend for Gemma 4 E4B."""

    def __init__(
        self,
        model_name_or_path: str = "google/gemma-4-e4b",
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
                "transformers and torch must be installed to use LocalGemmaModelBackend."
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

    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        self._load_model()
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                input_ids,
                max_new_tokens=256,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else 1.0,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][input_ids.shape[-1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)
