"""AgentProof recorder — captures agent execution traces.

The @agentproof.record decorator wraps an agent function to capture
its execution trace as an AgentRun, saved to JSONL files.
"""

from __future__ import annotations

import functools
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .cost import enrich_run_costs
from .types import AgentRun, LLMCall, Step, StepType, ToolCall


# Global trace storage for the current recording session
_current_run: Optional[AgentRun] = None
_recording: bool = False


def get_current_run() -> Optional[AgentRun]:
    """Get the currently recording AgentRun, if any."""
    return _current_run


def is_recording() -> bool:
    """Check if a recording session is active."""
    return _recording


def record(
    func: Optional[Callable] = None,
    *,
    agent_name: Optional[str] = None,
    output_dir: Optional[str] = None,
    save_trace: bool = True,
    enrich_costs: bool = True,
) -> Callable:
    """Decorator to record an agent function's execution trace.

    Usage:
        @agentproof.record
        def my_agent(prompt: str) -> str:
            ...

        @agentproof.record(agent_name="my-agent", output_dir="./traces")
        def my_agent(prompt: str) -> str:
            ...

    The decorated function returns the original return value.
    Access the recorded trace via `my_agent.last_run`.
    """

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            global _current_run, _recording

            name = agent_name or fn.__name__

            run = AgentRun(
                agent_name=name,
                started_at=datetime.now(timezone.utc),
                input_data={"args": _safe_serialize(args), "kwargs": _safe_serialize(kwargs)},
            )

            _current_run = run
            _recording = True

            start_time = time.perf_counter()
            error_msg = None

            try:
                result = fn(*args, **kwargs)
                run.output_data = _safe_serialize(result)
                return result
            except Exception as e:
                error_msg = f"{type(e).__name__}: {e}"
                run.error = error_msg
                raise
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                run.ended_at = datetime.now(timezone.utc)

                if enrich_costs:
                    enrich_run_costs(run)

                _recording = False
                _current_run = None

                # Store last run on the wrapper for test access
                wrapper.last_run = run  # type: ignore[attr-defined]

                if save_trace and output_dir:
                    _save_trace(run, output_dir)

        wrapper.last_run = None  # type: ignore[attr-defined]
        return wrapper

    if func is not None:
        # Called without arguments: @record
        return decorator(func)
    # Called with arguments: @record(...)
    return decorator


def add_step(step: Step) -> None:
    """Add a step to the currently recording run.

    Call this within a @record-decorated function to manually
    log execution steps.
    """
    if _current_run is not None:
        _current_run.steps.append(step)


def add_tool_call(
    name: str,
    arguments: dict[str, Any] | None = None,
    result: Any = None,
    duration_ms: float | None = None,
    error: str | None = None,
) -> None:
    """Convenience function to add a tool call to the current run.

    Creates a new step with a single tool call if no step exists,
    or appends to the last step.
    """
    tool_call = ToolCall(
        name=name,
        arguments=arguments or {},
        result=_safe_serialize(result),
        duration_ms=duration_ms,
        error=error,
    )

    if _current_run is None:
        return

    # Add to last step if it exists and is a tool_call step
    if _current_run.steps and _current_run.steps[-1].step_type == StepType.TOOL_CALL:
        _current_run.steps[-1].tool_calls.append(tool_call)
    else:
        step = Step(
            step_type=StepType.TOOL_CALL,
            name=f"tool:{name}",
            tool_calls=[tool_call],
        )
        _current_run.steps.append(step)


def add_llm_call(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    provider: str | None = None,
    prompt: str | None = None,
    response: str | None = None,
    latency_ms: float | None = None,
) -> None:
    """Convenience function to add an LLM call to the current run."""
    llm_call = LLMCall(
        model=model,
        provider=provider,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt=prompt,
        response=response,
        latency_ms=latency_ms,
    )

    if _current_run is None:
        return

    # Add to last step if it exists and is an llm_call step
    if _current_run.steps and _current_run.steps[-1].step_type == StepType.LLM_CALL:
        _current_run.steps[-1].llm_calls.append(llm_call)
    else:
        step = Step(
            step_type=StepType.LLM_CALL,
            name=f"llm:{model}",
            llm_calls=[llm_call],
        )
        _current_run.steps.append(step)


def _save_trace(run: AgentRun, output_dir: str) -> Path:
    """Save an AgentRun trace to a JSONL file."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    filename = f"{run.agent_name or 'agent'}_{run.run_id[:8]}.jsonl"
    filepath = out_path / filename

    with open(filepath, "w", encoding="utf-8") as f:
        # Write run metadata as first line
        meta = {
            "type": "run",
            "run_id": run.run_id,
            "agent_name": run.agent_name,
            "framework": run.framework,
            "started_at": run.started_at.isoformat(),
            "ended_at": run.ended_at.isoformat() if run.ended_at else None,
            "input_data": run.input_data,
            "output_data": run.output_data,
            "error": run.error,
            "tags": run.tags,
            "metadata": run.metadata,
            "total_cost": run.total_cost.model_dump() if run.total_cost else None,
        }
        f.write(json.dumps(meta, default=str) + "\n")

        # Write each step as a separate line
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
            f.write(json.dumps(step_data, default=str) + "\n")

    return filepath


def _safe_serialize(obj: Any) -> Any:
    """Safely convert an object to a JSON-serializable form."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v) for k, v in obj.items()}
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)
