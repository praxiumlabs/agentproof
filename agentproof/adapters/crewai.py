"""CrewAI adapter — converts CrewAI task results to AgentRun.

Requires: pip install agentproof[crewai]
"""

from __future__ import annotations

from typing import Any

from ..types import AgentRun, LLMCall, Step, StepType, ToolCall


def from_crewai_result(
    result: Any,
    agent_name: str | None = None,
) -> AgentRun:
    """Convert a CrewAI Crew.kickoff() result to an AgentRun.

    Args:
        result: The CrewOutput from crew.kickoff().
        agent_name: Optional name override.

    Returns:
        An AgentRun populated from the CrewAI execution.
    """
    steps: list[Step] = []
    output_data = None

    # CrewOutput has .tasks_output (list of TaskOutput)
    tasks_output = getattr(result, "tasks_output", [])

    for task_output in tasks_output:
        task_name = getattr(task_output, "description", "task")
        raw_output = getattr(task_output, "raw", str(task_output))

        # Extract agent info
        agent = getattr(task_output, "agent", None)
        agent_role = getattr(agent, "role", "agent") if agent else "agent"

        step = Step(
            step_type=StepType.OTHER,
            name=f"task:{agent_role}",
            output_data=raw_output,
            metadata={"task_description": str(task_name)[:200]},
        )

        # Check for tool usage in the task
        tools_used = getattr(task_output, "tools_used", [])
        if tools_used:
            for tool_name in tools_used:
                step.tool_calls.append(
                    ToolCall(name=str(tool_name), arguments={})
                )
            step.step_type = StepType.TOOL_CALL

        steps.append(step)

    # Final output
    output_data = getattr(result, "raw", str(result))

    # Token usage if available
    token_usage = getattr(result, "token_usage", None)

    if token_usage:
        llm_step = Step(
            step_type=StepType.LLM_CALL,
            name="llm:crewai",
            llm_calls=[
                LLMCall(
                    model=getattr(token_usage, "model", "unknown"),
                    provider="crewai",
                    prompt_tokens=getattr(token_usage, "prompt_tokens", 0),
                    completion_tokens=getattr(token_usage, "completion_tokens", 0),
                    total_tokens=getattr(token_usage, "total_tokens", 0),
                )
            ],
        )
        steps.append(llm_step)

    return AgentRun(
        agent_name=agent_name or "crewai-crew",
        framework="crewai",
        steps=steps,
        output_data=output_data,
    )


def from_crewai_tasks(
    tasks: list[dict[str, Any]],
    agent_name: str | None = None,
) -> AgentRun:
    """Convert a list of CrewAI task dicts to an AgentRun.

    Useful when you have raw task data rather than CrewOutput objects.

    Args:
        tasks: List of dicts with 'description', 'output', 'agent', 'tools_used'.
        agent_name: Optional name override.

    Returns:
        An AgentRun populated from the task data.
    """
    steps: list[Step] = []

    for task in tasks:
        step = Step(
            step_type=StepType.OTHER,
            name=f"task:{task.get('agent', 'agent')}",
            output_data=task.get("output"),
            metadata={"task_description": task.get("description", "")[:200]},
        )

        for tool_name in task.get("tools_used", []):
            step.tool_calls.append(
                ToolCall(name=str(tool_name), arguments={})
            )
            step.step_type = StepType.TOOL_CALL

        steps.append(step)

    return AgentRun(
        agent_name=agent_name or "crewai-crew",
        framework="crewai",
        steps=steps,
        output_data=tasks[-1].get("output") if tasks else None,
    )
