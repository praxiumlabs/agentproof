"""AgentProof pytest plugin.

Automatically discovered by pytest via the entry_points configuration
in pyproject.toml. Provides fixtures and configuration for agent testing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Generator

import pytest

from .recorder import record
from .replay import load_trace, save_trace
from .snapshot import assert_snapshot, create_snapshot
from .types import AgentRun, CostBreakdown, LLMCall, Step, StepType, ToolCall


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add agentproof-specific command line options."""
    group = parser.getgroup("agentproof", "AgentProof agent testing")
    group.addoption(
        "--agentproof-update-snapshots",
        action="store_true",
        default=False,
        dest="agentproof_update_snapshots",
        help="Update AgentProof behavioral snapshots instead of comparing.",
    )
    group.addoption(
        "--agentproof-trace-dir",
        action="store",
        default=None,
        dest="agentproof_trace_dir",
        help="Directory to save/load AgentProof traces.",
    )


@pytest.fixture
def agent_run() -> AgentRun:
    """Provide a fresh AgentRun for building test traces manually.

    Usage:
        def test_my_agent(agent_run):
            agent_run.agent_name = "test-agent"
            agent_run.steps.append(Step(...))
            assert_tool_called(agent_run, "search")
    """
    return AgentRun()


@pytest.fixture
def make_run() -> callable:
    """Factory fixture for creating AgentRun instances with common defaults.

    Usage:
        def test_my_agent(make_run):
            run = make_run(
                agent_name="booking-agent",
                tools=["search", "book", "confirm"],
                model="gpt-4o",
                prompt_tokens=1000,
                completion_tokens=500,
            )
            assert_tool_called(run, "search")
    """

    def _make_run(
        agent_name: str = "test-agent",
        tools: list[str] | None = None,
        model: str = "gpt-4o",
        prompt_tokens: int = 100,
        completion_tokens: int = 50,
        output_data: Any = None,
        error: str | None = None,
    ) -> AgentRun:
        steps = []

        if tools:
            for tool_name in tools:
                step = Step(
                    step_type=StepType.TOOL_CALL,
                    name=f"tool:{tool_name}",
                    tool_calls=[ToolCall(name=tool_name, arguments={})],
                )
                steps.append(step)

        # Add an LLM call step
        llm_step = Step(
            step_type=StepType.LLM_CALL,
            name=f"llm:{model}",
            llm_calls=[
                LLMCall(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                )
            ],
        )
        steps.append(llm_step)

        return AgentRun(
            agent_name=agent_name,
            steps=steps,
            output_data=output_data,
            error=error,
        )

    return _make_run


@pytest.fixture
def trace_file(tmp_path: Path) -> callable:
    """Fixture for creating temporary trace files for replay tests.

    Usage:
        def test_replay(trace_file):
            path = trace_file(run)
            loaded = load_trace(path)
    """

    def _save(run: AgentRun, name: str = "test_trace") -> Path:
        filepath = tmp_path / f"{name}.jsonl"
        save_trace(run, filepath)
        return filepath

    return _save


@pytest.fixture
def snapshot_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory for snapshot files.

    Usage:
        def test_snapshot(snapshot_dir, agent_run):
            assert_snapshot(agent_run, snapshot_dir / "my_test.json")
    """
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    return snap_dir


@pytest.fixture
def update_snapshots(request: pytest.FixtureRequest) -> bool:
    """Whether to update snapshots (from --agentproof-update-snapshots flag)."""
    return request.config.getoption("agentproof_update_snapshots", default=False)
