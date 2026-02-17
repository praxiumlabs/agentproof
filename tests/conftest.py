"""Shared test fixtures for AgentProof tests."""

import pytest

from agentproof import (
    AgentRun,
    CostBreakdown,
    LLMCall,
    Step,
    StepType,
    ToolCall,
    set_cost_db,
)


@pytest.fixture(autouse=True)
def reset_cost_db():
    """Ensure tests use a known cost database."""
    set_cost_db({
        "gpt-4o": {"provider": "openai", "prompt": 2.50, "completion": 10.00},
        "gpt-4o-mini": {"provider": "openai", "prompt": 0.15, "completion": 0.60},
        "claude-sonnet-4-5-20250929": {"provider": "anthropic", "prompt": 3.00, "completion": 15.00},
        "gpt-3.5-turbo": {"provider": "openai", "prompt": 0.50, "completion": 1.50},
    })
    yield
    # Reset to bundled DB after test
    set_cost_db({
        "gpt-4o": {"provider": "openai", "prompt": 2.50, "completion": 10.00},
        "gpt-4o-mini": {"provider": "openai", "prompt": 0.15, "completion": 0.60},
        "claude-sonnet-4-5-20250929": {"provider": "anthropic", "prompt": 3.00, "completion": 15.00},
        "gpt-3.5-turbo": {"provider": "openai", "prompt": 0.50, "completion": 1.50},
    })


@pytest.fixture
def simple_run() -> AgentRun:
    """A simple 3-step agent run for testing."""
    return AgentRun(
        agent_name="test-agent",
        steps=[
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:search",
                tool_calls=[
                    ToolCall(name="search", arguments={"query": "test"}, result="found it")
                ],
            ),
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:analyze",
                tool_calls=[
                    ToolCall(name="analyze", arguments={"data": "found it"}, result="analysis done")
                ],
            ),
            Step(
                step_type=StepType.LLM_CALL,
                name="llm:gpt-4o",
                llm_calls=[
                    LLMCall(
                        model="gpt-4o",
                        prompt_tokens=1000,
                        completion_tokens=500,
                        total_tokens=1500,
                    )
                ],
            ),
        ],
        output_data="The analysis shows that testing is important for software quality.",
    )


@pytest.fixture
def expensive_run() -> AgentRun:
    """An agent run with high token usage for cost testing."""
    return AgentRun(
        agent_name="expensive-agent",
        steps=[
            Step(
                step_type=StepType.LLM_CALL,
                name="llm:gpt-4o",
                llm_calls=[
                    LLMCall(
                        model="gpt-4o",
                        prompt_tokens=100_000,
                        completion_tokens=50_000,
                        total_tokens=150_000,
                    )
                ],
            ),
        ],
        output_data="Expensive output.",
    )


@pytest.fixture
def multi_tool_run() -> AgentRun:
    """An agent run with multiple tool calls for order testing."""
    return AgentRun(
        agent_name="multi-tool-agent",
        steps=[
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:search",
                tool_calls=[ToolCall(name="search", arguments={})],
            ),
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:fetch",
                tool_calls=[ToolCall(name="fetch", arguments={})],
            ),
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:analyze",
                tool_calls=[ToolCall(name="analyze", arguments={})],
            ),
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:summarize",
                tool_calls=[ToolCall(name="summarize", arguments={})],
            ),
            Step(
                step_type=StepType.LLM_CALL,
                name="llm:gpt-4o",
                llm_calls=[
                    LLMCall(model="gpt-4o", prompt_tokens=500, completion_tokens=200, total_tokens=700)
                ],
            ),
        ],
        output_data="Summary complete.",
    )
