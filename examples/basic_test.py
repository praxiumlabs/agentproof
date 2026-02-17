"""Basic AgentProof example — testing a simple agent."""

import agentproof
from agentproof import (
    AgentRun,
    Step,
    StepType,
    ToolCall,
    LLMCall,
    assert_tool_called,
    assert_tool_order,
    assert_max_cost,
    assert_max_steps,
    assert_no_hallucination,
)


def build_sample_run() -> AgentRun:
    """Build a sample agent run for testing."""
    return AgentRun(
        agent_name="research-agent",
        steps=[
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:search",
                tool_calls=[
                    ToolCall(name="search", arguments={"query": "Python testing frameworks"})
                ],
            ),
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:read_page",
                tool_calls=[
                    ToolCall(name="read_page", arguments={"url": "https://example.com"})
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
        output_data="The top Python testing frameworks are pytest, unittest, and nose2.",
    )


def test_agent_uses_search():
    run = build_sample_run()
    assert_tool_called(run, "search")


def test_agent_searches_before_reading():
    run = build_sample_run()
    assert_tool_order(run, ["search", "read_page"])


def test_agent_cost_under_budget():
    run = build_sample_run()
    assert_max_cost(run, max_usd=1.00)


def test_agent_efficiency():
    run = build_sample_run()
    assert_max_steps(run, max_steps=10)


def test_agent_output_grounded():
    run = build_sample_run()
    assert_no_hallucination(
        run,
        ground_truth="Python testing frameworks include pytest, unittest, and nose2.",
    )


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
