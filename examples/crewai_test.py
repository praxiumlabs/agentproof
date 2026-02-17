"""Example: Testing a CrewAI crew with AgentProof.

This shows how to convert CrewAI task data to AgentRun for testing.
NOTE: Requires pip install agentproof[crewai]
"""

from agentproof import (
    assert_tool_called,
    assert_max_steps,
)
from agentproof.adapters.crewai import from_crewai_tasks


def test_crewai_research_crew():
    """Test a simulated CrewAI research crew."""

    # Simulated CrewAI task results
    tasks = [
        {
            "agent": "researcher",
            "description": "Research the latest AI testing frameworks",
            "output": "Found 5 frameworks: pytest-ai, deepeval, braintrust, agentproof, ragas",
            "tools_used": ["search", "scrape"],
        },
        {
            "agent": "analyst",
            "description": "Compare and rank the frameworks",
            "output": "Top 3: 1. AgentProof (behavioral), 2. DeepEval (LLM-judge), 3. Braintrust (cloud)",
            "tools_used": ["analyze"],
        },
        {
            "agent": "writer",
            "description": "Write a summary report",
            "output": "AI Testing Framework Report: AgentProof leads in behavioral testing...",
            "tools_used": [],
        },
    ]

    run = from_crewai_tasks(tasks, agent_name="research-crew")

    # Test the crew's behavior
    assert_tool_called(run, "search")
    assert_tool_called(run, "analyze")
    assert_max_steps(run, 10)
    assert "AgentProof" in run.output_data


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
