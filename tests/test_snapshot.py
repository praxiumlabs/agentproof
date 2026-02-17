"""Tests for AgentProof snapshot testing."""

import json

import pytest

from agentproof import (
    AgentRun,
    LLMCall,
    Step,
    StepType,
    ToolCall,
)
from agentproof.snapshot import (
    SnapshotMismatchError,
    assert_snapshot,
    create_snapshot,
)


@pytest.fixture
def agent_run() -> AgentRun:
    return AgentRun(
        agent_name="snapshot-test-agent",
        framework="custom",
        steps=[
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:search",
                tool_calls=[ToolCall(name="search", arguments={"q": "test"})],
            ),
            Step(
                step_type=StepType.LLM_CALL,
                name="llm:gpt-4o",
                llm_calls=[
                    LLMCall(model="gpt-4o", prompt_tokens=500, completion_tokens=200, total_tokens=700)
                ],
            ),
            Step(
                step_type=StepType.TOOL_CALL,
                name="tool:write",
                tool_calls=[ToolCall(name="write", arguments={"data": "result"})],
            ),
        ],
        output_data="Test complete.",
    )


class TestCreateSnapshot:
    def test_captures_structure(self, agent_run):
        snapshot = create_snapshot(agent_run)

        assert snapshot["agent_name"] == "snapshot-test-agent"
        assert snapshot["framework"] == "custom"
        assert snapshot["total_steps"] == 3
        assert snapshot["tool_sequence"] == ["search", "write"]
        assert snapshot["has_error"] is False
        assert "output_data" not in snapshot

    def test_step_sequence(self, agent_run):
        snapshot = create_snapshot(agent_run)

        seq = snapshot["step_sequence"]
        assert len(seq) == 3

        assert seq[0]["step_type"] == "tool_call"
        assert seq[0]["name"] == "tool:search"
        assert seq[0]["tool_calls"] == ["search"]
        assert seq[0]["llm_models"] == []

        assert seq[1]["step_type"] == "llm_call"
        assert seq[1]["llm_models"] == ["gpt-4o"]

    def test_include_output(self, agent_run):
        snapshot = create_snapshot(agent_run, include_output=True)
        assert snapshot["output_data"] == "Test complete."

    def test_error_state(self):
        run = AgentRun(
            agent_name="error-agent",
            error="Something failed",
            steps=[
                Step(step_type=StepType.OTHER, name="failing", error="bad step"),
            ],
        )
        snapshot = create_snapshot(run)
        assert snapshot["has_error"] is True
        assert snapshot["step_sequence"][0]["has_error"] is True


class TestAssertSnapshot:
    def test_creates_on_first_run(self, agent_run, tmp_path):
        snap_path = tmp_path / "test.json"
        assert not snap_path.exists()

        assert_snapshot(agent_run, snap_path)

        assert snap_path.exists()
        data = json.loads(snap_path.read_text())
        assert data["agent_name"] == "snapshot-test-agent"

    def test_matches_on_second_run(self, agent_run, tmp_path):
        snap_path = tmp_path / "test.json"

        assert_snapshot(agent_run, snap_path)  # Create
        assert_snapshot(agent_run, snap_path)  # Compare — should pass

    def test_detects_step_count_change(self, agent_run, tmp_path):
        snap_path = tmp_path / "test.json"
        assert_snapshot(agent_run, snap_path)

        # Modify the run
        agent_run.steps.append(
            Step(step_type=StepType.OTHER, name="extra-step")
        )

        with pytest.raises(SnapshotMismatchError, match="mismatch"):
            assert_snapshot(agent_run, snap_path)

    def test_detects_tool_sequence_change(self, tmp_path):
        run1 = AgentRun(
            agent_name="test",
            steps=[
                Step(
                    step_type=StepType.TOOL_CALL,
                    name="tool:a",
                    tool_calls=[ToolCall(name="a", arguments={})],
                ),
            ],
        )
        snap_path = tmp_path / "test.json"
        assert_snapshot(run1, snap_path)

        run2 = AgentRun(
            agent_name="test",
            steps=[
                Step(
                    step_type=StepType.TOOL_CALL,
                    name="tool:b",
                    tool_calls=[ToolCall(name="b", arguments={})],
                ),
            ],
        )
        with pytest.raises(SnapshotMismatchError):
            assert_snapshot(run2, snap_path)

    def test_update_mode(self, agent_run, tmp_path):
        snap_path = tmp_path / "test.json"
        assert_snapshot(agent_run, snap_path)

        # Modify and update
        agent_run.steps.append(
            Step(step_type=StepType.OTHER, name="new-step")
        )
        assert_snapshot(agent_run, snap_path, update=True)

        # Now it should pass
        assert_snapshot(agent_run, snap_path)

    def test_creates_parent_dirs(self, agent_run, tmp_path):
        snap_path = tmp_path / "nested" / "dir" / "test.json"
        assert_snapshot(agent_run, snap_path)
        assert snap_path.exists()


class TestSnapshotMismatchError:
    def test_has_expected_and_actual(self, agent_run, tmp_path):
        snap_path = tmp_path / "test.json"
        assert_snapshot(agent_run, snap_path)

        agent_run.steps.pop()

        try:
            assert_snapshot(agent_run, snap_path)
            assert False, "Should have raised"
        except SnapshotMismatchError as e:
            assert e.expected is not None
            assert e.actual is not None
            assert isinstance(e, AssertionError)
