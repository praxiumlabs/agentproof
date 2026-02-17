"""AgentProof — pytest-based behavioral testing for AI agents.

Usage:
    import agentproof

    # Record an agent run
    @agentproof.record
    def my_agent(prompt):
        ...

    # Assert behavior
    agentproof.assert_tool_called(run, "search")
    agentproof.assert_tool_order(run, ["search", "analyze", "respond"])
    agentproof.assert_max_cost(run, 0.50)
    agentproof.assert_max_steps(run, 10)
    agentproof.assert_no_hallucination(run, ground_truth="...")
"""

__version__ = "0.1.0"

from .assertions import (
    AgentAssertionError,
    assert_max_cost,
    assert_max_steps,
    assert_no_hallucination,
    assert_tool_called,
    assert_tool_order,
)
from .cost import (
    calculate_llm_cost,
    calculate_run_cost,
    calculate_step_cost,
    enrich_run_costs,
    get_model_pricing,
    reload_cost_db,
    set_cost_db,
)
from .recorder import (
    add_llm_call,
    add_step,
    add_tool_call,
    get_current_run,
    is_recording,
    record,
)
from .replay import (
    load_trace,
    load_traces,
    replay_from_fixture,
    run_to_jsonl,
    save_trace,
)
from .snapshot import (
    SnapshotMismatchError,
    assert_snapshot,
    create_snapshot,
)
from .types import (
    AgentRun,
    CostBreakdown,
    LLMCall,
    Step,
    StepType,
    ToolCall,
)

__all__ = [
    # Version
    "__version__",
    # Types
    "AgentRun",
    "Step",
    "ToolCall",
    "LLMCall",
    "CostBreakdown",
    "StepType",
    # Assertions
    "assert_tool_called",
    "assert_tool_order",
    "assert_max_cost",
    "assert_max_steps",
    "assert_no_hallucination",
    "AgentAssertionError",
    # Cost
    "calculate_llm_cost",
    "calculate_run_cost",
    "calculate_step_cost",
    "enrich_run_costs",
    "get_model_pricing",
    "reload_cost_db",
    "set_cost_db",
    # Recorder
    "record",
    "add_step",
    "add_tool_call",
    "add_llm_call",
    "get_current_run",
    "is_recording",
    # Replay
    "load_trace",
    "load_traces",
    "replay_from_fixture",
    "run_to_jsonl",
    "save_trace",
    # Snapshot
    "assert_snapshot",
    "create_snapshot",
    "SnapshotMismatchError",
]
