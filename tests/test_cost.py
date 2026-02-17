"""Tests for AgentProof cost database and calculation engine."""

import pytest

from agentproof import (
    AgentRun,
    LLMCall,
    Step,
    StepType,
    set_cost_db,
)
from agentproof.cost import (
    calculate_llm_cost,
    calculate_run_cost,
    calculate_step_cost,
    enrich_run_costs,
    get_model_pricing,
)


class TestGetModelPricing:
    def test_exact_match(self):
        pricing = get_model_pricing("gpt-4o")
        assert pricing is not None
        assert pricing["provider"] == "openai"
        assert pricing["prompt"] == 2.50
        assert pricing["completion"] == 10.00

    def test_unknown_model(self):
        pricing = get_model_pricing("totally-unknown-model-xyz")
        assert pricing is None

    def test_prefix_matching(self):
        """If we add a versioned model, it should match the base."""
        set_cost_db({
            "gpt-4o": {"provider": "openai", "prompt": 2.50, "completion": 10.00},
        })
        pricing = get_model_pricing("gpt-4o-2024-11-20")
        assert pricing is not None
        assert pricing["prompt"] == 2.50


class TestCalculateLLMCost:
    def test_basic_cost(self):
        llm_call = LLMCall(
            model="gpt-4o",
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
            total_tokens=2_000_000,
        )
        cost = calculate_llm_cost(llm_call)
        assert cost.prompt_cost_usd == 2.50
        assert cost.completion_cost_usd == 10.00
        assert cost.total_cost_usd == 12.50

    def test_small_cost(self):
        llm_call = LLMCall(
            model="gpt-4o",
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
        )
        cost = calculate_llm_cost(llm_call)
        assert cost.prompt_cost_usd == pytest.approx(0.0025)
        assert cost.completion_cost_usd == pytest.approx(0.005)
        assert cost.total_cost_usd == pytest.approx(0.0075)

    def test_unknown_model_zero_cost(self):
        llm_call = LLMCall(
            model="unknown-model",
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
        )
        cost = calculate_llm_cost(llm_call)
        assert cost.total_cost_usd == 0.0

    def test_zero_tokens(self):
        llm_call = LLMCall(model="gpt-4o", prompt_tokens=0, completion_tokens=0, total_tokens=0)
        cost = calculate_llm_cost(llm_call)
        assert cost.total_cost_usd == 0.0


class TestCalculateStepCost:
    def test_single_llm_call(self):
        step = Step(
            step_type=StepType.LLM_CALL,
            name="test",
            llm_calls=[
                LLMCall(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
            ],
        )
        cost = calculate_step_cost(step)
        assert cost.total_cost_usd == pytest.approx(0.0075)

    def test_multiple_llm_calls(self):
        step = Step(
            step_type=StepType.LLM_CALL,
            name="test",
            llm_calls=[
                LLMCall(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
                LLMCall(model="gpt-4o-mini", prompt_tokens=2000, completion_tokens=1000, total_tokens=3000),
            ],
        )
        cost = calculate_step_cost(step)
        # gpt-4o: 0.0025 + 0.005 = 0.0075
        # gpt-4o-mini: 0.0003 + 0.0006 = 0.0009
        assert cost.total_cost_usd == pytest.approx(0.0084)

    def test_no_llm_calls(self):
        step = Step(step_type=StepType.TOOL_CALL, name="test")
        cost = calculate_step_cost(step)
        assert cost.total_cost_usd == 0.0


class TestCalculateRunCost:
    def test_multi_step_cost(self):
        run = AgentRun(
            agent_name="test",
            steps=[
                Step(
                    step_type=StepType.LLM_CALL,
                    name="step1",
                    llm_calls=[
                        LLMCall(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
                    ],
                ),
                Step(
                    step_type=StepType.LLM_CALL,
                    name="step2",
                    llm_calls=[
                        LLMCall(model="gpt-4o-mini", prompt_tokens=2000, completion_tokens=1000, total_tokens=3000)
                    ],
                ),
            ],
        )
        cost = calculate_run_cost(run)
        assert cost.total_cost_usd == pytest.approx(0.0084)

    def test_empty_run(self):
        run = AgentRun(agent_name="empty")
        cost = calculate_run_cost(run)
        assert cost.total_cost_usd == 0.0


class TestEnrichRunCosts:
    def test_enriches_step_costs(self):
        run = AgentRun(
            agent_name="test",
            steps=[
                Step(
                    step_type=StepType.LLM_CALL,
                    name="step1",
                    llm_calls=[
                        LLMCall(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
                    ],
                ),
            ],
        )
        assert run.steps[0].cost is None
        assert run.total_cost is None

        enriched = enrich_run_costs(run)

        assert enriched.steps[0].cost is not None
        assert enriched.steps[0].cost.total_cost_usd == pytest.approx(0.0075)
        assert enriched.total_cost is not None
        assert enriched.total_cost.total_cost_usd == pytest.approx(0.0075)

    def test_does_not_overwrite_existing_cost(self):
        from agentproof import CostBreakdown
        existing_cost = CostBreakdown(total_cost_usd=999.0)
        run = AgentRun(
            agent_name="test",
            steps=[
                Step(
                    step_type=StepType.LLM_CALL,
                    name="step1",
                    cost=existing_cost,
                    llm_calls=[
                        LLMCall(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
                    ],
                ),
            ],
        )
        enrich_run_costs(run)
        # Step cost should NOT be overwritten
        assert run.steps[0].cost.total_cost_usd == 999.0


class TestCustomCostDB:
    def test_set_custom_db(self):
        set_cost_db({
            "my-model": {"provider": "custom", "prompt": 100.0, "completion": 200.0},
        })

        pricing = get_model_pricing("my-model")
        assert pricing is not None
        assert pricing["prompt"] == 100.0

        llm_call = LLMCall(
            model="my-model",
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
            total_tokens=2_000_000,
        )
        cost = calculate_llm_cost(llm_call)
        assert cost.prompt_cost_usd == 100.0
        assert cost.completion_cost_usd == 200.0
