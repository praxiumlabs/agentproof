"""OpenAI Agents SDK adapter — converts OpenAI agent runs to AgentRun.

Requires: pip install agentproof[openai]
"""

from __future__ import annotations

from typing import Any

from ..types import AgentRun, LLMCall, Step, StepType, ToolCall


def from_openai_response(
    response: Any,
    agent_name: str | None = None,
) -> AgentRun:
    """Convert an OpenAI Agents SDK response to an AgentRun.

    Works with the OpenAI Agents SDK (openai-agents) response format.

    Args:
        response: The response from Runner.run() or similar.
        agent_name: Optional name override.

    Returns:
        An AgentRun populated from the OpenAI agent execution.
    """
    steps: list[Step] = []

    # Handle RunResult from openai-agents SDK
    run_items = getattr(response, "new_items", [])

    for item in run_items:
        item_type = type(item).__name__

        if item_type == "ToolCallItem" or hasattr(item, "tool_call"):
            tool_call_data = getattr(item, "tool_call", item)
            step = Step(
                step_type=StepType.TOOL_CALL,
                name=f"tool:{getattr(tool_call_data, 'name', 'unknown')}",
                tool_calls=[
                    ToolCall(
                        name=getattr(tool_call_data, "name", "unknown"),
                        arguments=_parse_arguments(
                            getattr(tool_call_data, "arguments", "{}")
                        ),
                        result=getattr(item, "output", None),
                    )
                ],
            )
            steps.append(step)

        elif item_type == "MessageOutputItem" or hasattr(item, "content"):
            content = getattr(item, "content", [])
            text_parts = []
            for part in (content if isinstance(content, list) else [content]):
                text = getattr(part, "text", str(part))
                text_parts.append(text)

            step = Step(
                step_type=StepType.LLM_CALL,
                name="llm:response",
                output_data="\n".join(text_parts),
            )
            steps.append(step)

    # Extract final output
    final_output = getattr(response, "final_output", None)
    if final_output is None:
        # Try to get from last message
        last_output = getattr(response, "output", None)
        if last_output:
            final_output = str(last_output)

    # Extract usage if available
    usage = getattr(response, "usage", None)
    if usage:
        llm_step = Step(
            step_type=StepType.LLM_CALL,
            name="llm:openai",
            llm_calls=[
                LLMCall(
                    model=getattr(response, "model", "gpt-4o"),
                    provider="openai",
                    prompt_tokens=getattr(usage, "prompt_tokens", 0),
                    completion_tokens=getattr(usage, "completion_tokens", 0),
                    total_tokens=getattr(usage, "total_tokens", 0),
                )
            ],
        )
        steps.append(llm_step)

    return AgentRun(
        agent_name=agent_name or "openai-agent",
        framework="openai",
        steps=steps,
        output_data=final_output,
    )


def from_openai_messages(
    messages: list[dict[str, Any]],
    model: str = "gpt-4o",
    agent_name: str | None = None,
) -> AgentRun:
    """Convert OpenAI chat completion messages to an AgentRun.

    Works with the standard OpenAI chat completions API format.

    Args:
        messages: List of message dicts from chat completion.
        model: Model name used.
        agent_name: Optional name override.

    Returns:
        An AgentRun populated from the messages.
    """
    steps: list[Step] = []

    for msg in messages:
        role = msg.get("role", "")

        if role == "assistant":
            tool_calls_data = msg.get("tool_calls", [])
            content = msg.get("content", "")

            if tool_calls_data:
                for tc in tool_calls_data:
                    func = tc.get("function", {})
                    step = Step(
                        step_type=StepType.TOOL_CALL,
                        name=f"tool:{func.get('name', 'unknown')}",
                        tool_calls=[
                            ToolCall(
                                name=func.get("name", "unknown"),
                                arguments=_parse_arguments(
                                    func.get("arguments", "{}")
                                ),
                            )
                        ],
                    )
                    steps.append(step)

            if content:
                step = Step(
                    step_type=StepType.LLM_CALL,
                    name=f"llm:{model}",
                    output_data=content,
                    llm_calls=[
                        LLMCall(model=model, provider="openai")
                    ],
                )
                steps.append(step)

        elif role == "tool":
            # Tool response — attach to the most recent tool call step
            if steps and steps[-1].step_type == StepType.TOOL_CALL:
                if steps[-1].tool_calls:
                    steps[-1].tool_calls[-1].result = msg.get("content", "")

    final_output = None
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            final_output = msg["content"]
            break

    return AgentRun(
        agent_name=agent_name or "openai-agent",
        framework="openai",
        steps=steps,
        output_data=final_output,
    )


def _parse_arguments(args: Any) -> dict[str, Any]:
    """Parse tool call arguments from various formats."""
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            import json
            return json.loads(args)
        except (json.JSONDecodeError, ValueError):
            return {"raw": args}
    return {}
