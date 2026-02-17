"""Example: Cost budget testing with AgentProof.

Shows how to enforce cost budgets on agent runs using the
bundled model pricing database.
"""

from agentproof import (
    AgentRun,
    Step,
    StepType,
    LLMCall,
    assert_max_cost,
    calculate_run_cost,
    get_model_pricing,
    set_cost_db,
)


def test_cost_under_budget():
    """Test that a multi-model agent stays under budget."""

    run = AgentRun(
        agent_name="multi-model-agent",
        steps=[
            Step(
                step_type=StepType.LLM_CALL,
                name="llm:gpt-4o-mini",
                llm_calls=[
                    LLMCall(
                        model="gpt-4o-mini",
                        prompt_tokens=2000,
                        completion_tokens=500,
                        total_tokens=2500,
                    )
                ],
            ),
            Step(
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
    )

    # Check the cost
    cost = calculate_run_cost(run)
    print(f"Total cost: ${cost.total_cost_usd:.6f}")
    print(f"  Prompt cost: ${cost.prompt_cost_usd:.6f}")
    print(f"  Completion cost: ${cost.completion_cost_usd:.6f}")

    # Assert it's under budget
    assert_max_cost(run, max_usd=0.10)


def test_model_pricing_lookup():
    """Show how to look up model pricing."""
    pricing = get_model_pricing("gpt-4o")
    if pricing:
        print(f"GPT-4o pricing: ${pricing['prompt']}/1M prompt, ${pricing['completion']}/1M completion")


def test_custom_cost_db():
    """Show how to use a custom cost database for testing."""
    # Inject custom pricing
    set_cost_db({
        "my-custom-model": {
            "provider": "custom",
            "prompt": 1.00,
            "completion": 3.00,
        }
    })

    run = AgentRun(
        agent_name="custom-agent",
        steps=[
            Step(
                step_type=StepType.LLM_CALL,
                name="llm:my-custom-model",
                llm_calls=[
                    LLMCall(
                        model="my-custom-model",
                        prompt_tokens=1000,
                        completion_tokens=500,
                        total_tokens=1500,
                    )
                ],
            ),
        ],
    )

    cost = calculate_run_cost(run)
    assert cost.total_cost_usd == (1000 / 1_000_000 * 1.00) + (500 / 1_000_000 * 3.00)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
