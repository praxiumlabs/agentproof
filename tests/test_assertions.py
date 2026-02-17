"""Tests for AgentProof core assertions."""

import pytest

from agentproof import (
    AgentRun,
    LLMCall,
    Step,
    StepType,
    ToolCall,
)
from agentproof.assertions import (
    AgentAssertionError,
    assert_max_cost,
    assert_max_steps,
    assert_no_hallucination,
    assert_tool_called,
    assert_tool_order,
)


class TestAssertToolCalled:
    def test_tool_was_called(self, simple_run):
        assert_tool_called(simple_run, "search")

    def test_tool_not_called_raises(self, simple_run):
        with pytest.raises(AgentAssertionError, match="never called"):
            assert_tool_called(simple_run, "nonexistent_tool")

    def test_tool_called_exact_times(self, simple_run):
        assert_tool_called(simple_run, "search", times=1)

    def test_tool_called_wrong_times_raises(self, simple_run):
        with pytest.raises(AgentAssertionError, match="called 1 time"):
            assert_tool_called(simple_run, "search", times=3)

    def test_tool_called_zero_times_passes(self, simple_run):
        # Asserting times=0 for a tool that was never called should pass
        assert_tool_called(simple_run, "nonexistent", times=0)

    def test_tool_called_zero_times_fails(self, simple_run):
        # Asserting times=0 for a tool that WAS called should fail
        with pytest.raises(AgentAssertionError, match="called 1 time"):
            assert_tool_called(simple_run, "search", times=0)

    def test_multiple_tools(self, multi_tool_run):
        assert_tool_called(multi_tool_run, "search")
        assert_tool_called(multi_tool_run, "fetch")
        assert_tool_called(multi_tool_run, "analyze")
        assert_tool_called(multi_tool_run, "summarize")

    def test_empty_run(self):
        run = AgentRun(agent_name="empty")
        with pytest.raises(AgentAssertionError):
            assert_tool_called(run, "anything")


class TestAssertToolOrder:
    def test_correct_order(self, multi_tool_run):
        assert_tool_order(multi_tool_run, ["search", "fetch", "analyze"])

    def test_partial_order(self, multi_tool_run):
        assert_tool_order(multi_tool_run, ["search", "summarize"])

    def test_wrong_order_raises(self, multi_tool_run):
        with pytest.raises(AgentAssertionError, match="not called in expected order"):
            assert_tool_order(multi_tool_run, ["summarize", "search"])

    def test_missing_tool_raises(self, multi_tool_run):
        with pytest.raises(AgentAssertionError, match="Missing or out of order"):
            assert_tool_order(multi_tool_run, ["search", "nonexistent"])

    def test_empty_order(self, simple_run):
        # Empty expected order should always pass
        assert_tool_order(simple_run, [])

    def test_single_tool_order(self, simple_run):
        assert_tool_order(simple_run, ["search"])


class TestAssertMaxCost:
    def test_under_budget(self, simple_run):
        assert_max_cost(simple_run, max_usd=1.00)

    def test_over_budget_raises(self, expensive_run):
        with pytest.raises(AgentAssertionError, match="exceeds budget"):
            assert_max_cost(expensive_run, max_usd=0.01)

    def test_exact_budget(self):
        # gpt-4o: 1000 prompt tokens * 2.50/1M = $0.0025
        # gpt-4o: 500 completion tokens * 10.00/1M = $0.005
        # Total: $0.0075
        run = AgentRun(
            agent_name="test",
            steps=[
                Step(
                    step_type=StepType.LLM_CALL,
                    name="llm:gpt-4o",
                    llm_calls=[
                        LLMCall(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
                    ],
                ),
            ],
        )
        assert_max_cost(run, max_usd=0.0075)

    def test_zero_cost(self):
        run = AgentRun(agent_name="free", steps=[])
        assert_max_cost(run, max_usd=0.0)

    def test_uses_precomputed_cost(self):
        from agentproof import CostBreakdown
        run = AgentRun(
            agent_name="test",
            total_cost=CostBreakdown(total_cost_usd=0.50),
        )
        assert_max_cost(run, max_usd=1.00)

        with pytest.raises(AgentAssertionError):
            assert_max_cost(run, max_usd=0.25)


class TestAssertMaxSteps:
    def test_under_limit(self, simple_run):
        assert_max_steps(simple_run, max_steps=10)

    def test_at_limit(self, simple_run):
        assert_max_steps(simple_run, max_steps=3)

    def test_over_limit_raises(self, simple_run):
        with pytest.raises(AgentAssertionError, match="exceeding maximum"):
            assert_max_steps(simple_run, max_steps=2)

    def test_empty_run(self):
        run = AgentRun(agent_name="empty")
        assert_max_steps(run, max_steps=0)

    def test_many_steps(self):
        steps = [
            Step(step_type=StepType.OTHER, name=f"step-{i}")
            for i in range(20)
        ]
        run = AgentRun(agent_name="busy", steps=steps)

        assert_max_steps(run, max_steps=20)
        with pytest.raises(AgentAssertionError):
            assert_max_steps(run, max_steps=19)


class TestAssertNoHallucination:
    def test_grounded_output(self, simple_run):
        assert_no_hallucination(
            simple_run,
            ground_truth="The analysis shows that testing is important for software quality.",
            threshold=0.5,
        )

    def test_hallucinated_output_raises(self):
        run = AgentRun(
            agent_name="hallucinator",
            output_data="The quantum flux capacitor enables time travel at 88mph.",
        )
        with pytest.raises(AgentAssertionError, match="hallucination"):
            assert_no_hallucination(
                run,
                ground_truth="The weather today is sunny with a high of 75 degrees.",
                threshold=0.8,
            )

    def test_dict_ground_truth(self):
        run = AgentRun(
            agent_name="test",
            output_data="capital Paris country France continent Europe",
        )
        assert_no_hallucination(
            run,
            ground_truth={"capital": "Paris", "country": "France", "continent": "Europe"},
            threshold=0.3,
        )

    def test_no_output_raises(self):
        run = AgentRun(agent_name="silent")
        with pytest.raises(AgentAssertionError, match="no output_data"):
            assert_no_hallucination(run, ground_truth="anything")

    def test_empty_ground_truth_raises(self):
        run = AgentRun(agent_name="test", output_data="some output")
        with pytest.raises(AgentAssertionError, match="Ground truth is empty"):
            assert_no_hallucination(run, ground_truth="")

    def test_custom_threshold(self):
        run = AgentRun(
            agent_name="test",
            output_data="Python is a programming language used for web development.",
        )
        # Low threshold — should pass
        assert_no_hallucination(
            run,
            ground_truth="Python programming language web",
            threshold=0.3,
        )

    def test_identical_text(self):
        text = "The quick brown fox jumps over the lazy dog."
        run = AgentRun(agent_name="test", output_data=text)
        assert_no_hallucination(run, ground_truth=text, threshold=0.99)


class TestAgentAssertionError:
    def test_error_has_run(self, simple_run):
        try:
            assert_tool_called(simple_run, "nonexistent")
        except AgentAssertionError as e:
            assert e.run is simple_run
            assert "nonexistent" in e.details.get("tool_name", "")

    def test_error_is_assertion_error(self, simple_run):
        with pytest.raises(AssertionError):
            assert_tool_called(simple_run, "nonexistent")
