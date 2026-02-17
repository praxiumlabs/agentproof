"""AgentProof replay — deterministic replay from recorded JSONL traces.

Loads previously recorded agent execution traces and reconstructs
AgentRun objects for assertion testing. Enables "record once, test forever"
workflows where you capture a real agent run and then write behavioral
tests against the recorded trace.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from .types import (
    AgentRun,
    CostBreakdown,
    LLMCall,
    Step,
    StepType,
    ToolCall,
)


def load_trace(path: Union[str, Path]) -> AgentRun:
    """Load an AgentRun from a JSONL trace file.

    Args:
        path: Path to a JSONL file produced by @agentproof.record.

    Returns:
        A fully reconstructed AgentRun ready for assertions.

    Raises:
        FileNotFoundError: If the trace file doesn't exist.
        ValueError: If the trace file is empty or malformed.
    """
    filepath = Path(path)

    if not filepath.exists():
        raise FileNotFoundError(f"Trace file not found: {filepath}")

    lines = filepath.read_text(encoding="utf-8").strip().splitlines()

    if not lines:
        raise ValueError(f"Trace file is empty: {filepath}")

    # First line is the run metadata
    run_data = json.loads(lines[0])

    if run_data.get("type") != "run":
        raise ValueError(
            f"Expected first line to be type 'run', got '{run_data.get('type')}'"
        )

    # Parse steps from remaining lines
    steps: list[Step] = []
    for i, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        step_data = json.loads(line)
        if step_data.get("type") == "step":
            steps.append(_parse_step(step_data))

    # Reconstruct the AgentRun
    run = AgentRun(
        run_id=run_data.get("run_id", ""),
        agent_name=run_data.get("agent_name"),
        framework=run_data.get("framework"),
        started_at=_parse_datetime(run_data.get("started_at")),
        ended_at=_parse_datetime(run_data.get("ended_at")),
        steps=steps,
        input_data=run_data.get("input_data"),
        output_data=run_data.get("output_data"),
        total_cost=_parse_cost(run_data.get("total_cost")),
        metadata=run_data.get("metadata", {}),
        error=run_data.get("error"),
        tags=run_data.get("tags", []),
    )

    return run


def load_traces(directory: Union[str, Path], pattern: str = "*.jsonl") -> list[AgentRun]:
    """Load all trace files from a directory.

    Args:
        directory: Directory containing JSONL trace files.
        pattern: Glob pattern for trace files. Default "*.jsonl".

    Returns:
        List of AgentRun objects, sorted by start time.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    runs = []
    for filepath in sorted(dir_path.glob(pattern)):
        try:
            runs.append(load_trace(filepath))
        except (ValueError, json.JSONDecodeError):
            continue  # Skip malformed files

    return runs


def replay_from_fixture(fixture_name: str, fixtures_dir: str = "tests/fixtures") -> AgentRun:
    """Load a trace from a named test fixture.

    Convenience function for test files:
        run = replay_from_fixture("booking_agent_success")

    Args:
        fixture_name: Name of the fixture (without .jsonl extension).
        fixtures_dir: Directory containing fixture files.

    Returns:
        Reconstructed AgentRun.
    """
    path = Path(fixtures_dir) / f"{fixture_name}.jsonl"
    return load_trace(path)


def run_to_jsonl(run: AgentRun) -> str:
    """Serialize an AgentRun to JSONL string format.

    Useful for creating test fixtures programmatically.
    """
    lines = []

    # Run metadata
    meta = {
        "type": "run",
        "run_id": run.run_id,
        "agent_name": run.agent_name,
        "framework": run.framework,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "input_data": run.input_data,
        "output_data": run.output_data,
        "error": run.error,
        "tags": run.tags,
        "metadata": run.metadata,
        "total_cost": run.total_cost.model_dump() if run.total_cost else None,
    }
    lines.append(json.dumps(meta, default=str))

    # Steps
    for step in run.steps:
        step_data = {
            "type": "step",
            "step_id": step.step_id,
            "step_type": step.step_type.value,
            "name": step.name,
            "timestamp": step.timestamp.isoformat(),
            "duration_ms": step.duration_ms,
            "tool_calls": [tc.model_dump() for tc in step.tool_calls],
            "llm_calls": [lc.model_dump() for lc in step.llm_calls],
            "input_data": step.input_data,
            "output_data": step.output_data,
            "cost": step.cost.model_dump() if step.cost else None,
            "metadata": step.metadata,
            "error": step.error,
        }
        lines.append(json.dumps(step_data, default=str))

    return "\n".join(lines) + "\n"


def save_trace(run: AgentRun, path: Union[str, Path]) -> Path:
    """Save an AgentRun to a JSONL file.

    Args:
        run: The AgentRun to save.
        path: Output file path.

    Returns:
        The path to the written file.
    """
    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(run_to_jsonl(run), encoding="utf-8")
    return filepath


# ---- Internal parsing helpers ----


def _parse_datetime(value: Optional[str]) -> datetime:
    """Parse an ISO datetime string, with fallback to now."""
    if value is None:
        return datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return datetime.now(timezone.utc)


def _parse_cost(data: Optional[dict]) -> Optional[CostBreakdown]:
    """Parse a cost breakdown dict."""
    if data is None:
        return None
    return CostBreakdown(
        prompt_cost_usd=data.get("prompt_cost_usd", 0.0),
        completion_cost_usd=data.get("completion_cost_usd", 0.0),
        total_cost_usd=data.get("total_cost_usd", 0.0),
        model=data.get("model"),
    )


def _parse_step(data: dict) -> Step:
    """Parse a step dict from JSONL into a Step object."""
    tool_calls = [
        ToolCall(**tc) for tc in data.get("tool_calls", [])
    ]

    llm_calls = []
    for lc_data in data.get("llm_calls", []):
        llm_calls.append(LLMCall(**lc_data))

    step_type_str = data.get("step_type", "other")
    try:
        step_type = StepType(step_type_str)
    except ValueError:
        step_type = StepType.OTHER

    return Step(
        step_id=data.get("step_id", ""),
        step_type=step_type,
        name=data.get("name"),
        timestamp=_parse_datetime(data.get("timestamp")),
        duration_ms=data.get("duration_ms"),
        tool_calls=tool_calls,
        llm_calls=llm_calls,
        input_data=data.get("input_data"),
        output_data=data.get("output_data"),
        cost=_parse_cost(data.get("cost")),
        metadata=data.get("metadata", {}),
        error=data.get("error"),
    )
