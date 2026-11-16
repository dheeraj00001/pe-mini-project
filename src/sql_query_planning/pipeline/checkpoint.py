from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Union

from sql_query_planning.pipeline.exceptions import PipelineError
from sql_query_planning.pipeline.models import (
    PipelineCheckpoint,
    PipelineTraceEvent,
)

logger = logging.getLogger(__name__)


class PipelineCheckpointManager:
    """Manages serialization and deserialization of pipeline checkpoints and structured trace events."""

    @staticmethod
    def save_checkpoint(
        checkpoint: PipelineCheckpoint, checkpoint_path: Union[str, Path]
    ) -> Path:
        """Serializes and saves a PipelineCheckpoint to a JSON file."""
        target_path = Path(checkpoint_path)
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            payload = checkpoint.model_dump_json(indent=2)
            target_path.write_text(payload, encoding="utf-8")
            logger.info("Saved pipeline checkpoint to %s", target_path)
            return target_path
        except Exception as err:
            raise PipelineError(f"Failed to save checkpoint to {target_path}: {err}") from err

    @staticmethod
    def load_checkpoint(checkpoint_path: Union[str, Path]) -> PipelineCheckpoint:
        """Loads and deserializes a PipelineCheckpoint from a JSON file."""
        target_path = Path(checkpoint_path)
        if not target_path.exists():
            raise PipelineError(f"Checkpoint file does not exist: {target_path}")

        try:
            content = target_path.read_text(encoding="utf-8")
            return PipelineCheckpoint.model_validate_json(content)
        except Exception as err:
            raise PipelineError(f"Failed to load checkpoint from {target_path}: {err}") from err

    @staticmethod
    def record_event(
        trace_file: Union[str, Path], event: PipelineTraceEvent
    ) -> None:
        """Appends a structured PipelineTraceEvent to a JSONL trace file."""
        target_path = Path(trace_file)
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            line = event.model_dump_json() + "\n"
            with target_path.open("a", encoding="utf-8") as f:
                f.write(line)
        except Exception as err:
            raise PipelineError(f"Failed to record trace event to {target_path}: {err}") from err

    @staticmethod
    def read_trace_events(trace_file: Union[str, Path]) -> list[PipelineTraceEvent]:
        """Reads and deserializes all PipelineTraceEvents from a JSONL trace file."""
        target_path = Path(trace_file)
        if not target_path.exists():
            return []

        events: list[PipelineTraceEvent] = []
        try:
            with target_path.open("r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, start=1):
                    line_str = line.strip()
                    if not line_str:
                        continue
                    event = PipelineTraceEvent.model_validate_json(line_str)
                    events.append(event)
            return events
        except Exception as err:
            raise PipelineError(f"Failed to read trace events from {target_path}: {err}") from err
