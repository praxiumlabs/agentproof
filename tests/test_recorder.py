"""Tests for AgentProof recorder."""

import json
from pathlib import Path

import pytest

from agentproof.recorder import (
    add_llm_call,
    add_step,
    add_tool_call,
    get_current_run,
    is_recording,
    record,
)
from agentproof.types import Step, StepType


class TestRecordDecorator:
    def test_basic_recording(self):
        @record
        def my_agent(prompt: str) -> str:
            return f"Response to: {prompt}"

        result = my_agent("hello")
        assert result == "Response to: hello"
        assert my_agent.last_run is not None
        assert my_agent.last_run.agent_name == "my_agent"
        assert my_agent.last_run.output_data == "Response to: hello"

    def test_custom_agent_name(self):
        @record(agent_name="custom-name")
        def my_agent():
            return "done"

        my_agent()
        assert my_agent.last_run.agent_name == "custom-name"

    def test_records_input_data(self):
        @record
        def my_agent(x: int, y: str = "default"):
            return x

        my_agent(42, y="custom")
        run = my_agent.last_run
        assert run.input_data["args"] == [42]
        assert run.input_data["kwargs"] == {"y": "custom"}

    def test_records_error(self):
        @record
        def failing_agent():
            raise ValueError("Something went wrong")

        with pytest.raises(ValueError, match="Something went wrong"):
            failing_agent()

        run = failing_agent.last_run
        assert run.error is not None
        assert "ValueError" in run.error

    def test_sets_timestamps(self):
        @record
        def my_agent():
            return "done"

        my_agent()
        run = my_agent.last_run
        assert run.started_at is not None
        assert run.ended_at is not None
        assert run.ended_at >= run.started_at

    def test_not_recording_outside_decorator(self):
        assert not is_recording()
        assert get_current_run() is None

    def test_recording_state_during_execution(self):
        was_recording = False
        had_run = False

        @record
        def my_agent():
            nonlocal was_recording, had_run
            was_recording = is_recording()
            had_run = get_current_run() is not None
            return "done"

        my_agent()
        assert was_recording
        assert had_run
        assert not is_recording()

    def test_save_trace_to_dir(self, tmp_path):
        @record(output_dir=str(tmp_path))
        def my_agent():
            return "saved"

        my_agent()

        # Check that a JSONL file was created
        jsonl_files = list(tmp_path.glob("*.jsonl"))
        assert len(jsonl_files) == 1

        # Verify content
        content = jsonl_files[0].read_text()
        lines = content.strip().split("\n")
        assert len(lines) >= 1

        meta = json.loads(lines[0])
        assert meta["type"] == "run"
        assert meta["agent_name"] == "my_agent"


class TestManualStepAdding:
    def test_add_tool_call(self):
        @record
        def my_agent():
            add_tool_call("search", arguments={"query": "test"}, result="found")
            return "done"

        my_agent()
        run = my_agent.last_run
        assert len(run.steps) == 1
        assert run.steps[0].step_type == StepType.TOOL_CALL
        assert run.steps[0].tool_calls[0].name == "search"

    def test_add_llm_call(self):
        @record
        def my_agent():
            add_llm_call("gpt-4o", prompt_tokens=100, completion_tokens=50)
            return "done"

        my_agent()
        run = my_agent.last_run
        assert len(run.steps) == 1
        assert run.steps[0].step_type == StepType.LLM_CALL
        assert run.steps[0].llm_calls[0].model == "gpt-4o"
        assert run.steps[0].llm_calls[0].prompt_tokens == 100

    def test_add_step(self):
        @record
        def my_agent():
            step = Step(step_type=StepType.PLANNING, name="planning-phase")
            add_step(step)
            return "done"

        my_agent()
        run = my_agent.last_run
        assert len(run.steps) == 1
        assert run.steps[0].step_type == StepType.PLANNING

    def test_multiple_tool_calls_same_step(self):
        @record
        def my_agent():
            add_tool_call("search", arguments={"q": "a"})
            add_tool_call("search", arguments={"q": "b"})
            return "done"

        my_agent()
        run = my_agent.last_run
        # Both tool calls should be in the same step
        assert len(run.steps) == 1
        assert len(run.steps[0].tool_calls) == 2

    def test_mixed_steps(self):
        @record
        def my_agent():
            add_tool_call("search", arguments={"q": "test"})
            add_llm_call("gpt-4o", prompt_tokens=100, completion_tokens=50)
            add_tool_call("write", arguments={"data": "result"})
            return "done"

        my_agent()
        run = my_agent.last_run
        assert len(run.steps) == 3
        assert run.steps[0].step_type == StepType.TOOL_CALL
        assert run.steps[1].step_type == StepType.LLM_CALL
        assert run.steps[2].step_type == StepType.TOOL_CALL

    def test_add_outside_recording_is_noop(self):
        # Should not raise
        add_tool_call("search", arguments={"q": "test"})
        add_llm_call("gpt-4o", prompt_tokens=100, completion_tokens=50)


class TestCostEnrichment:
    def test_auto_enriches_costs(self):
        @record(enrich_costs=True)
        def my_agent():
            add_llm_call("gpt-4o", prompt_tokens=1000, completion_tokens=500)
            return "done"

        my_agent()
        run = my_agent.last_run
        assert run.total_cost is not None
        assert run.total_cost.total_cost_usd > 0

    def test_skip_cost_enrichment(self):
        @record(enrich_costs=False)
        def my_agent():
            add_llm_call("gpt-4o", prompt_tokens=1000, completion_tokens=500)
            return "done"

        my_agent()
        run = my_agent.last_run
        assert run.total_cost is None
