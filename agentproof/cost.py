"""AgentProof cost database and calculation engine.

Bundled YAML cost database with 200+ LLM models and their token pricing.
Calculates per-step and total costs in USD from token counts.
"""

from __future__ import annotations

import importlib.resources
from pathlib import Path
from typing import Any, Optional

from .types import AgentRun, CostBreakdown, LLMCall, Step

# Bundled cost database — dict of model_id -> pricing info
# Prices are in USD per 1M tokens (industry standard unit)
_COST_DB: dict[str, dict[str, Any]] = {}
_DB_LOADED = False


def _get_default_db_path() -> Path:
    """Get the path to the bundled cost database YAML file."""
    return Path(__file__).parent / "data" / "models.yaml"


def _load_cost_db(path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Load the cost database from a YAML file.

    Falls back to the bundled database if no path is provided.
    Uses a simple YAML parser to avoid PyYAML dependency.
    """
    global _COST_DB, _DB_LOADED

    if _DB_LOADED and path is None:
        return _COST_DB

    db_path = path or _get_default_db_path()

    if not db_path.exists():
        # Return empty dict if no DB file found (tests can inject data)
        _COST_DB = {}
        _DB_LOADED = True
        return _COST_DB

    _COST_DB = _parse_simple_yaml(db_path)
    _DB_LOADED = True
    return _COST_DB


def _parse_simple_yaml(path: Path) -> dict[str, dict[str, Any]]:
    """Parse the simple YAML cost database without requiring PyYAML.

    The format is intentionally simple:
    ```
    model-name:
      provider: openai
      prompt: 2.50
      completion: 10.00
    ```
    """
    result: dict[str, dict[str, Any]] = {}
    current_model: Optional[str] = None

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()

            # Skip empty lines and comments
            if not stripped or stripped.startswith("#"):
                continue

            # Top-level key (model name) — no leading whitespace, ends with ':'
            if not line[0].isspace() and stripped.endswith(":"):
                current_model = stripped[:-1].strip()
                result[current_model] = {}
            elif current_model is not None and ":" in stripped:
                # Nested key-value pair
                key, _, value = stripped.partition(":")
                key = key.strip()
                value = value.strip()

                # Try to parse as float
                try:
                    result[current_model][key] = float(value)
                except ValueError:
                    result[current_model][key] = value

    return result


def get_model_pricing(model: str) -> Optional[dict[str, Any]]:
    """Look up pricing for a model.

    Tries exact match first, then prefix matching for versioned models.
    For example, 'gpt-4o-2024-08-06' will match 'gpt-4o' if no exact match.
    """
    db = _load_cost_db()

    # Exact match
    if model in db:
        return db[model]

    # Prefix matching — find the longest prefix that matches
    best_match: Optional[str] = None
    best_len = 0
    for key in db:
        if model.startswith(key) and len(key) > best_len:
            best_match = key
            best_len = len(key)

    if best_match:
        return db[best_match]

    return None


def calculate_llm_cost(llm_call: LLMCall) -> CostBreakdown:
    """Calculate the cost of a single LLM call.

    Prices are per 1M tokens in the database.
    """
    pricing = get_model_pricing(llm_call.model)

    if pricing is None:
        return CostBreakdown(
            prompt_cost_usd=0.0,
            completion_cost_usd=0.0,
            total_cost_usd=0.0,
            model=llm_call.model,
        )

    prompt_price = pricing.get("prompt", 0.0)
    completion_price = pricing.get("completion", 0.0)

    prompt_cost = (llm_call.prompt_tokens / 1_000_000) * prompt_price
    completion_cost = (llm_call.completion_tokens / 1_000_000) * completion_price

    return CostBreakdown(
        prompt_cost_usd=round(prompt_cost, 10),
        completion_cost_usd=round(completion_cost, 10),
        total_cost_usd=round(prompt_cost + completion_cost, 10),
        model=llm_call.model,
    )


def calculate_step_cost(step: Step) -> CostBreakdown:
    """Calculate the total cost of all LLM calls in a step."""
    total_prompt = 0.0
    total_completion = 0.0

    for llm_call in step.llm_calls:
        cost = calculate_llm_cost(llm_call)
        total_prompt += cost.prompt_cost_usd
        total_completion += cost.completion_cost_usd

    return CostBreakdown(
        prompt_cost_usd=round(total_prompt, 10),
        completion_cost_usd=round(total_completion, 10),
        total_cost_usd=round(total_prompt + total_completion, 10),
    )


def calculate_run_cost(run: AgentRun) -> CostBreakdown:
    """Calculate the total cost of an entire agent run.

    Sums costs across all steps, computing from token counts
    if step-level costs aren't already set.
    """
    total_prompt = 0.0
    total_completion = 0.0

    for step in run.steps:
        step_cost = calculate_step_cost(step)
        total_prompt += step_cost.prompt_cost_usd
        total_completion += step_cost.completion_cost_usd

    return CostBreakdown(
        prompt_cost_usd=round(total_prompt, 10),
        completion_cost_usd=round(total_completion, 10),
        total_cost_usd=round(total_prompt + total_completion, 10),
    )


def enrich_run_costs(run: AgentRun) -> AgentRun:
    """Add cost breakdowns to every step and the run total.

    Mutates the run in place and returns it for chaining.
    """
    for step in run.steps:
        if step.cost is None:
            step.cost = calculate_step_cost(step)

    run.total_cost = calculate_run_cost(run)
    return run


def reload_cost_db(path: Optional[Path] = None) -> None:
    """Force reload the cost database (useful after updating models.yaml)."""
    global _DB_LOADED
    _DB_LOADED = False
    _load_cost_db(path)


def set_cost_db(db: dict[str, dict[str, Any]]) -> None:
    """Inject a cost database directly (for testing)."""
    global _COST_DB, _DB_LOADED
    _COST_DB = db
    _DB_LOADED = True
