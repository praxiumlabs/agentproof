"""Example: Testing a LangChain agent with AgentProof.

This shows how to convert LangChain output to AgentRun for testing.
NOTE: Requires pip install agentproof[langchain]
"""

from agentproof import (
    AgentRun,
    assert_tool_called,
    assert_tool_order,
    assert_max_steps,
)
from agentproof.adapters.langchain import from_langchain_callbacks


def test_langchain_agent_with_callbacks():
    """Test using LangChain callback events."""

    # Simulated LangChain callback events
    # In real usage, capture these from AgentExecutor with callbacks
    events = [
        {
            "event": "on_tool_start",
            "name": "search",
            "data": {"input": {"query": "weather in NYC"}},
        },
        {
            "event": "on_tool_end",
            "name": "search",
            "data": {"output": "Currently 72°F and sunny in NYC"},
        },
        {
            "event": "on_llm_start",
            "name": "gpt-4o",
            "data": {},
        },
        {
            "event": "on_llm_end",
            "name": "gpt-4o",
            "data": {
                "token_usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 100,
                    "total_tokens": 600,
                }
            },
        },
        {
            "event": "on_chain_end",
            "name": "agent",
            "data": {"output": "The weather in NYC is 72°F and sunny."},
        },
    ]

    run = from_langchain_callbacks(events, agent_name="weather-agent")

    # Test the agent's behavior
    assert_tool_called(run, "search")
    assert_max_steps(run, 5)
    assert run.output_data == "The weather in NYC is 72°F and sunny."


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
