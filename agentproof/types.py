"""AgentProof core data models.

Universal data models that all framework adapters convert into.
Built on Pydantic v2 for validation, serialization, and schema generation.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class StepType(str, Enum):
    """Classification of agent execution steps."""

    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    RETRIEVAL = "retrieval"
    PLANNING = "planning"
    HUMAN_INPUT = "human_input"
    OTHER = "other"


class ToolCall(BaseModel):
    """A single tool/function invocation within a step."""

    name: str = Field(..., description="Tool or function name")
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="Arguments passed to the tool"
    )
    result: Any = Field(default=None, description="Return value from the tool")
    duration_ms: Optional[float] = Field(
        default=None, description="Execution time in milliseconds"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if the tool call failed"
    )


class LLMCall(BaseModel):
    """Metadata for a single LLM API call."""

    model: str = Field(..., description="Model identifier (e.g. 'gpt-4o', 'claude-sonnet-4-5-20250929')")
    provider: Optional[str] = Field(
        default=None, description="Provider name (openai, anthropic, etc.)"
    )
    prompt_tokens: int = Field(default=0, description="Input token count")
    completion_tokens: int = Field(default=0, description="Output token count")
    total_tokens: int = Field(default=0, description="Total token count")
    prompt: Optional[str] = Field(
        default=None, description="The prompt/messages sent (optional, can be large)"
    )
    response: Optional[str] = Field(
        default=None, description="The model response text"
    )
    temperature: Optional[float] = Field(default=None)
    latency_ms: Optional[float] = Field(
        default=None, description="End-to-end latency in milliseconds"
    )


class CostBreakdown(BaseModel):
    """Cost information for a step or entire run."""

    prompt_cost_usd: float = Field(default=0.0, description="Cost for input tokens")
    completion_cost_usd: float = Field(
        default=0.0, description="Cost for output tokens"
    )
    total_cost_usd: float = Field(default=0.0, description="Total cost in USD")
    model: Optional[str] = Field(
        default=None, description="Model used for this cost calculation"
    )


class Step(BaseModel):
    """A single step in an agent's execution trace."""

    step_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this step",
    )
    step_type: StepType = Field(
        default=StepType.OTHER, description="Classification of this step"
    )
    name: Optional[str] = Field(
        default=None, description="Human-readable step name"
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="When this step occurred",
    )
    duration_ms: Optional[float] = Field(
        default=None, description="Step duration in milliseconds"
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list, description="Tool calls made during this step"
    )
    llm_calls: list[LLMCall] = Field(
        default_factory=list, description="LLM API calls made during this step"
    )
    input_data: Any = Field(default=None, description="Input to this step")
    output_data: Any = Field(default=None, description="Output from this step")
    cost: Optional[CostBreakdown] = Field(
        default=None, description="Cost breakdown for this step"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Arbitrary metadata"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if this step failed"
    )


class AgentRun(BaseModel):
    """Complete trace of a single agent execution.

    This is the central data model that all assertions operate on.
    Framework adapters convert their native formats into this model.
    """

    run_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this run",
    )
    agent_name: Optional[str] = Field(
        default=None, description="Name of the agent that produced this run"
    )
    framework: Optional[str] = Field(
        default=None,
        description="Framework used (langchain, crewai, openai, custom)",
    )
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="When the run started",
    )
    ended_at: Optional[datetime] = Field(
        default=None, description="When the run completed"
    )
    steps: list[Step] = Field(
        default_factory=list, description="Ordered list of execution steps"
    )
    input_data: Any = Field(
        default=None, description="The original input/prompt to the agent"
    )
    output_data: Any = Field(
        default=None, description="The final output from the agent"
    )
    total_cost: Optional[CostBreakdown] = Field(
        default=None, description="Aggregated cost for the entire run"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Arbitrary metadata"
    )
    error: Optional[str] = Field(
        default=None, description="Error if the run failed"
    )
    tags: list[str] = Field(
        default_factory=list, description="Tags for filtering and grouping runs"
    )

    @property
    def total_steps(self) -> int:
        """Number of steps in this run."""
        return len(self.steps)

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed across all steps."""
        total = 0
        for step in self.steps:
            for llm_call in step.llm_calls:
                total += llm_call.total_tokens
        return total

    @property
    def all_tool_calls(self) -> list[ToolCall]:
        """Flat list of all tool calls across all steps."""
        calls = []
        for step in self.steps:
            calls.extend(step.tool_calls)
        return calls

    @property
    def tool_names(self) -> list[str]:
        """Ordered list of tool names called during this run."""
        return [tc.name for tc in self.all_tool_calls]

    @property
    def duration_ms(self) -> Optional[float]:
        """Total run duration in milliseconds."""
        if self.ended_at and self.started_at:
            delta = self.ended_at - self.started_at
            return delta.total_seconds() * 1000
        return None

    def get_steps_by_type(self, step_type: StepType) -> list[Step]:
        """Filter steps by type."""
        return [s for s in self.steps if s.step_type == step_type]

    def get_step_by_name(self, name: str) -> Optional[Step]:
        """Find first step with the given name."""
        for step in self.steps:
            if step.name == name:
                return step
        return None
