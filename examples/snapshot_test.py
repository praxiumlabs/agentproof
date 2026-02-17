"""Example: Behavioral snapshot testing with AgentProof.

Like Jest snapshots but for agent behavior. Captures the "shape"
of an agent run and detects regressions.
"""

from pathlib import Path

from agentproof import (
    AgentRun,
    Step,
    StepType,
    ToolCall,
    LLMCall,
    assert_snapshot,
    create_snapshot,
)


def build_booking_run() -> AgentRun:
    """Simulate a booking agent run."""
    return AgentRun(
        agent_name="booking-agent",
        framework="custom",
        steps=[
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:search_flights",
                tool_calls=[
                    ToolCall(name="search_flights", arguments={"from": "SFO", "to": "JFK"})
                ],
            ),
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:compare_prices",
                tool_calls=[
                    ToolCall(name="compare_prices", arguments={"results": "..."})
                ],
            ),
            Step(
                step_type=StepType.LLM_CALL,
                name="llm:gpt-4o",
                llm_calls=[
                    LLMCall(model="gpt-4o", prompt_tokens=1500, completion_tokens=300, total_tokens=1800)
                ],
            ),
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:book_flight",
                tool_calls=[
                    ToolCall(name="book_flight", arguments={"flight_id": "AA123"})
                ],
            ),
        ],
        output_data="Booked flight AA123 from SFO to JFK.",
    )


def test_booking_snapshot(tmp_path: Path):
    """Test that booking agent behavior is stable."""
    run = build_booking_run()
    snapshot_path = tmp_path / "booking.json"

    # First run creates the snapshot
    assert_snapshot(run, snapshot_path)

    # Second run compares against it (should pass — same behavior)
    assert_snapshot(run, snapshot_path)


def test_inspect_snapshot():
    """Show what a snapshot looks like."""
    run = build_booking_run()
    snapshot = create_snapshot(run)

    print(f"Agent: {snapshot['agent_name']}")
    print(f"Total steps: {snapshot['total_steps']}")
    print(f"Tool sequence: {snapshot['tool_sequence']}")
    for step in snapshot['step_sequence']:
        print(f"  - {step['step_type']}: {step['name']}")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
