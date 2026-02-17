"""OpenTelemetry adapter — converts OTEL spans to AgentRun.

Requires: pip install agentproof[otel]

Works with any OpenTelemetry-instrumented agent framework.
"""

from __future__ import annotations

from typing import Any

from ..types import AgentRun, LLMCall, Step, StepType, ToolCall


def from_otel_spans(
    spans: list[dict[str, Any]],
    agent_name: str | None = None,
) -> AgentRun:
    """Convert a list of OpenTelemetry span dicts to an AgentRun.

    Expected span format (from OTLP JSON export):
    {
        "name": "span-name",
        "kind": "SPAN_KIND_INTERNAL",
        "attributes": {"key": "value"},
        "startTimeUnixNano": 1234567890,
        "endTimeUnixNano": 1234567891,
        "status": {"code": "STATUS_CODE_OK"},
    }

    Args:
        spans: List of OTEL span dicts.
        agent_name: Optional name override.

    Returns:
        An AgentRun populated from the spans.
    """
    steps: list[Step] = []

    # Sort spans by start time
    sorted_spans = sorted(
        spans, key=lambda s: s.get("startTimeUnixNano", 0)
    )

    for span in sorted_spans:
        attrs = span.get("attributes", {})
        # Handle both flat and nested attribute formats
        if isinstance(attrs, list):
            attrs = {a["key"]: a.get("value", {}).get("stringValue", "") for a in attrs}

        span_name = span.get("name", "unknown")
        step_type = _classify_span(span_name, attrs)

        step = Step(
            step_type=step_type,
            name=span_name,
            metadata={"otel_span_id": span.get("spanId", "")},
        )

        # Calculate duration
        start_ns = span.get("startTimeUnixNano", 0)
        end_ns = span.get("endTimeUnixNano", 0)
        if start_ns and end_ns:
            step.duration_ms = (end_ns - start_ns) / 1_000_000

        # Extract tool calls
        if step_type == StepType.TOOL_CALL:
            tool_name = attrs.get("tool.name", span_name)
            step.tool_calls.append(
                ToolCall(
                    name=tool_name,
                    arguments=_extract_dict(attrs, "tool.input"),
                    result=attrs.get("tool.output"),
                )
            )

        # Extract LLM calls
        if step_type == StepType.LLM_CALL:
            model = (
                attrs.get("gen_ai.request.model")
                or attrs.get("llm.model")
                or attrs.get("gen_ai.response.model")
                or "unknown"
            )
            step.llm_calls.append(
                LLMCall(
                    model=model,
                    provider=attrs.get("gen_ai.system", attrs.get("llm.provider")),
                    prompt_tokens=_int_attr(attrs, "gen_ai.usage.prompt_tokens"),
                    completion_tokens=_int_attr(attrs, "gen_ai.usage.completion_tokens"),
                    total_tokens=_int_attr(attrs, "gen_ai.usage.total_tokens"),
                    prompt=attrs.get("gen_ai.prompt"),
                    response=attrs.get("gen_ai.completion"),
                )
            )

        # Extract error
        status = span.get("status", {})
        if status.get("code") == "STATUS_CODE_ERROR":
            step.error = status.get("message", "Error")

        steps.append(step)

    # Determine output from last span
    output_data = None
    if steps:
        last = steps[-1]
        if last.llm_calls and last.llm_calls[-1].response:
            output_data = last.llm_calls[-1].response

    return AgentRun(
        agent_name=agent_name or "otel-agent",
        framework="otel",
        steps=steps,
        output_data=output_data,
    )


def _classify_span(name: str, attrs: dict[str, Any]) -> StepType:
    """Classify an OTEL span into a StepType."""
    name_lower = name.lower()

    # Check semantic convention attributes first
    if any(k.startswith("gen_ai.") or k.startswith("llm.") for k in attrs):
        return StepType.LLM_CALL
    if any(k.startswith("tool.") for k in attrs):
        return StepType.TOOL_CALL

    # Fall back to name-based classification
    if any(kw in name_lower for kw in ("llm", "chat", "completion", "generate")):
        return StepType.LLM_CALL
    if any(kw in name_lower for kw in ("tool", "function", "action")):
        return StepType.TOOL_CALL
    if any(kw in name_lower for kw in ("retriev", "search", "embed", "vector")):
        return StepType.RETRIEVAL
    if any(kw in name_lower for kw in ("plan", "think", "reason")):
        return StepType.PLANNING

    return StepType.OTHER


def _extract_dict(attrs: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Extract a nested dict from flat OTEL attributes by prefix."""
    result = {}
    for key, value in attrs.items():
        if key.startswith(prefix + "."):
            sub_key = key[len(prefix) + 1:]
            result[sub_key] = value
        elif key == prefix:
            if isinstance(value, dict):
                return value
            return {"raw": value}
    return result


def _int_attr(attrs: dict[str, Any], key: str) -> int:
    """Get an integer attribute, defaulting to 0."""
    val = attrs.get(key, 0)
    try:
        return int(val)
    except (ValueError, TypeError):
        return 0
