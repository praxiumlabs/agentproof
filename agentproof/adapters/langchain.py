"""LangChain adapter — converts LangChain traces to AgentRun.

Requires: pip install agentproof[langchain]
"""

from __future__ import annotations

from typing import Any

from ..types import AgentRun, LLMCall, Step, StepType, ToolCall


def from_langchain_run(
    run_output: Any,
    agent_name: str | None = None,
) -> AgentRun:
    """Convert a LangChain AgentExecutor result to an AgentRun.

    Supports LangChain's callback-based tracing format.

    Args:
        run_output: The output from AgentExecutor.invoke() or similar.
            Can be a dict with 'intermediate_steps' and 'output',
            or a LangChain RunLog/RunTree object.
        agent_name: Optional name for the agent.

    Returns:
        An AgentRun populated from the LangChain execution.
    """
    steps: list[Step] = []

    if isinstance(run_output, dict):
        # Standard AgentExecutor output format
        intermediate = run_output.get("intermediate_steps", [])
        final_output = run_output.get("output", "")

        for action, observation in intermediate:
            # Each intermediate step is (AgentAction, observation)
            tool_name = getattr(action, "tool", str(action))
            tool_input = getattr(action, "tool_input", {})

            if isinstance(tool_input, str):
                tool_input = {"input": tool_input}

            step = Step(
                step_type=StepType.TOOL_CALL,
                name=f"tool:{tool_name}",
                tool_calls=[
                    ToolCall(
                        name=tool_name,
                        arguments=tool_input if isinstance(tool_input, dict) else {},
                        result=str(observation),
                    )
                ],
            )
            steps.append(step)

        return AgentRun(
            agent_name=agent_name or "langchain-agent",
            framework="langchain",
            steps=steps,
            output_data=final_output,
        )

    # Fallback for other LangChain output types
    return AgentRun(
        agent_name=agent_name or "langchain-agent",
        framework="langchain",
        steps=steps,
        output_data=str(run_output),
    )


def from_langchain_callbacks(
    callbacks_output: list[dict[str, Any]],
    agent_name: str | None = None,
) -> AgentRun:
    """Convert LangChain callback events to an AgentRun.

    Args:
        callbacks_output: List of callback event dicts with keys like
            'event', 'name', 'data', etc.
        agent_name: Optional name for the agent.

    Returns:
        An AgentRun populated from callback events.
    """
    steps: list[Step] = []
    output_data = None

    for event in callbacks_output:
        event_type = event.get("event", "")
        name = event.get("name", "")
        data = event.get("data", {})

        if event_type == "on_tool_start":
            step = Step(
                step_type=StepType.TOOL_CALL,
                name=f"tool:{name}",
                tool_calls=[
                    ToolCall(
                        name=name,
                        arguments=data.get("input", {}),
                    )
                ],
            )
            steps.append(step)
        elif event_type == "on_tool_end" and steps:
            last = steps[-1]
            if last.tool_calls:
                last.tool_calls[-1].result = data.get("output", "")
        elif event_type == "on_llm_start":
            step = Step(
                step_type=StepType.LLM_CALL,
                name=f"llm:{name}",
                llm_calls=[
                    LLMCall(
                        model=name,
                        provider="langchain",
                    )
                ],
            )
            steps.append(step)
        elif event_type == "on_llm_end" and steps:
            last = steps[-1]
            if last.llm_calls:
                token_usage = data.get("token_usage", {})
                last.llm_calls[-1].prompt_tokens = token_usage.get("prompt_tokens", 0)
                last.llm_calls[-1].completion_tokens = token_usage.get("completion_tokens", 0)
                last.llm_calls[-1].total_tokens = token_usage.get("total_tokens", 0)
        elif event_type == "on_chain_end":
            output_data = data.get("output", output_data)

    return AgentRun(
        agent_name=agent_name or "langchain-agent",
        framework="langchain",
        steps=steps,
        output_data=output_data,
    )
