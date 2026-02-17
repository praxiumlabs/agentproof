"""Tests for AgentProof replay."""

import json
from pathlib import Path

import pytest

from agentproof import (
    AgentRun,
    LLMCall,
    Step,
    StepType,
    ToolCall,
)
from agentproof.replay import (
    load_trace,
    load_traces,
    run_to_jsonl,
    save_trace,
)


@pytest.fixture
def sample_run() -> AgentRun:
    return AgentRun(
        run_id="test-run-123",
        agent_name="replay-test-agent",
        framework="custom",
        steps=[
            Step(
                step_id="step-1",
                step_type=StepType.TOOL_CALL,
                name="tool:search",
                tool_calls=[
                    ToolCall(name="search", arguments={"q": "test"}, result="found")
                ],
            ),
            Step(
                step_id="step-2",
                step_type=StepType.LLM_CALL,
                name="llm:gpt-4o",
                llm_calls=[
                    LLMCall(
                        model="gpt-4o",
                        prompt_tokens=500,
                        completion_tokens=200,
                        total_tokens=700,
                    )
                ],
            ),
        ],
        output_data="Test output data",
        tags=["test", "replay"],
    )


class TestSaveAndLoadTrace:
    def test_roundtrip(self, sample_run, tmp_path):
        filepath = tmp_path / "test.jsonl"
        save_trace(sample_run, filepath)
        loaded = load_trace(filepath)

        assert loaded.run_id == sample_run.run_id
        assert loaded.agent_name == sample_run.agent_name
        assert loaded.framework == sample_run.framework
        assert loaded.output_data == sample_run.output_data
        assert loaded.tags == sample_run.tags
        assert len(loaded.steps) == 2

    def test_step_data_preserved(self, sample_run, tmp_path):
        filepath = tmp_path / "test.jsonl"
        save_trace(sample_run, filepath)
        loaded = load_trace(filepath)

        # Check tool call step
        step0 = loaded.steps[0]
        assert step0.step_type == StepType.TOOL_CALL
        assert step0.name == "tool:search"
        assert len(step0.tool_calls) == 1
        assert step0.tool_calls[0].name == "search"
        assert step0.tool_calls[0].arguments == {"q": "test"}

        # Check LLM call step
        step1 = loaded.steps[1]
        assert step1.step_type == StepType.LLM_CALL
        assert len(step1.llm_calls) == 1
        assert step1.llm_calls[0].model == "gpt-4o"
        assert step1.llm_calls[0].prompt_tokens == 500

    def test_creates_parent_dirs(self, sample_run, tmp_path):
        filepath = tmp_path / "nested" / "dir" / "trace.jsonl"
        save_trace(sample_run, filepath)
        assert filepath.exists()

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_trace("/nonexistent/path/trace.jsonl")

    def test_empty_file(self, tmp_path):
        filepath = tmp_path / "empty.jsonl"
        filepath.write_text("")
        with pytest.raises(ValueError, match="empty"):
            load_trace(filepath)

    def test_malformed_first_line(self, tmp_path):
        filepath = tmp_path / "bad.jsonl"
        filepath.write_text('{"type": "step"}\n')
        with pytest.raises(ValueError, match="Expected first line to be type 'run'"):
            load_trace(filepath)


class TestRunToJsonl:
    def test_produces_valid_jsonl(self, sample_run):
        jsonl = run_to_jsonl(sample_run)
        lines = jsonl.strip().split("\n")

        # Each line should be valid JSON
        for line in lines:
            json.loads(line)

        # First line should be run metadata
        meta = json.loads(lines[0])
        assert meta["type"] == "run"
        assert meta["run_id"] == "test-run-123"

        # Steps follow
        for line in lines[1:]:
            data = json.loads(line)
            assert data["type"] == "step"


class TestLoadTraces:
    def test_load_multiple(self, sample_run, tmp_path):
        save_trace(sample_run, tmp_path / "trace1.jsonl")

        run2 = AgentRun(
            run_id="run-2",
            agent_name="agent-2",
            output_data="second run",
        )
        save_trace(run2, tmp_path / "trace2.jsonl")

        runs = load_traces(tmp_path)
        assert len(runs) == 2

    def test_skips_malformed(self, sample_run, tmp_path):
        save_trace(sample_run, tmp_path / "good.jsonl")
        (tmp_path / "bad.jsonl").write_text("not valid json\n")

        runs = load_traces(tmp_path)
        assert len(runs) == 1

    def test_not_a_directory(self):
        with pytest.raises(NotADirectoryError):
            load_traces("/nonexistent/dir")

    def test_empty_directory(self, tmp_path):
        runs = load_traces(tmp_path)
        assert runs == []
