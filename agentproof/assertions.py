"""AgentProof core assertions.

Five behavioral assertions for testing AI agent execution traces.
Each raises AssertionError with a descriptive message on failure.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Union

from .cost import calculate_run_cost
from .types import AgentRun


class AgentAssertionError(AssertionError):
    """Raised when an agent behavioral assertion fails.

    Extends AssertionError so it works naturally with pytest.
    """

    def __init__(self, message: str, run: AgentRun, details: dict | None = None):
        self.run = run
        self.details = details or {}
        super().__init__(message)


def assert_tool_called(
    run: AgentRun, tool_name: str, times: int | None = None
) -> None:
    """Assert that a specific tool was called during the agent run.

    Args:
        run: The agent execution trace to check.
        tool_name: Name of the tool that should have been called.
        times: If provided, assert the tool was called exactly this many times.

    Raises:
        AgentAssertionError: If the tool was not called or count doesn't match.
    """
    all_tool_names = run.tool_names
    actual_count = all_tool_names.count(tool_name)

    if times is not None:
        if actual_count != times:
            raise AgentAssertionError(
                f"Expected tool '{tool_name}' to be called {times} time(s), "
                f"but it was called {actual_count} time(s). "
                f"Tools called: {all_tool_names}",
                run=run,
                details={
                    "tool_name": tool_name,
                    "expected_count": times,
                    "actual_count": actual_count,
                    "all_tools": all_tool_names,
                },
            )
    elif actual_count == 0:
        raise AgentAssertionError(
            f"Expected tool '{tool_name}' to be called at least once, "
            f"but it was never called. Tools called: {all_tool_names}",
            run=run,
            details={
                "tool_name": tool_name,
                "actual_count": 0,
                "all_tools": all_tool_names,
            },
        )


def assert_tool_order(run: AgentRun, expected_order: list[str]) -> None:
    """Assert that tools were called in the specified order.

    Checks that the expected tools appear in order within the actual tool
    call sequence (not necessarily contiguous — other tools may appear between).

    Args:
        run: The agent execution trace to check.
        expected_order: List of tool names in the expected order.

    Raises:
        AgentAssertionError: If tools were not called in the expected order.
    """
    if not expected_order:
        return

    actual_tools = run.tool_names

    # Check that each expected tool appears after the previous one
    search_from = 0
    missing_or_out_of_order = []

    for expected_tool in expected_order:
        found = False
        for i in range(search_from, len(actual_tools)):
            if actual_tools[i] == expected_tool:
                search_from = i + 1
                found = True
                break
        if not found:
            missing_or_out_of_order.append(expected_tool)

    if missing_or_out_of_order:
        raise AgentAssertionError(
            f"Tools not called in expected order. "
            f"Expected order: {expected_order}. "
            f"Actual order: {actual_tools}. "
            f"Missing or out of order: {missing_or_out_of_order}",
            run=run,
            details={
                "expected_order": expected_order,
                "actual_order": actual_tools,
                "missing_or_out_of_order": missing_or_out_of_order,
            },
        )


def assert_max_cost(run: AgentRun, max_usd: float) -> None:
    """Assert that the total run cost does not exceed a budget.

    Calculates cost from token counts using the bundled cost database
    if cost isn't already computed on the run.

    Args:
        run: The agent execution trace to check.
        max_usd: Maximum allowed cost in US dollars.

    Raises:
        AgentAssertionError: If the run cost exceeds max_usd.
    """
    if run.total_cost is not None:
        actual_cost = run.total_cost.total_cost_usd
    else:
        cost_breakdown = calculate_run_cost(run)
        actual_cost = cost_breakdown.total_cost_usd

    if actual_cost > max_usd:
        raise AgentAssertionError(
            f"Agent run cost ${actual_cost:.6f} exceeds budget of ${max_usd:.6f}. "
            f"Over budget by ${actual_cost - max_usd:.6f}.",
            run=run,
            details={
                "actual_cost_usd": actual_cost,
                "max_cost_usd": max_usd,
                "overage_usd": actual_cost - max_usd,
            },
        )


def assert_max_steps(run: AgentRun, max_steps: int) -> None:
    """Assert that the agent did not exceed a maximum number of steps.

    Useful for catching infinite loops, runaway agents, or inefficient
    execution paths.

    Args:
        run: The agent execution trace to check.
        max_steps: Maximum allowed number of steps.

    Raises:
        AgentAssertionError: If the run has more steps than allowed.
    """
    actual_steps = run.total_steps

    if actual_steps > max_steps:
        raise AgentAssertionError(
            f"Agent took {actual_steps} steps, exceeding maximum of {max_steps}. "
            f"Step names: {[s.name for s in run.steps]}",
            run=run,
            details={
                "actual_steps": actual_steps,
                "max_steps": max_steps,
                "step_names": [s.name for s in run.steps],
            },
        )


def assert_no_hallucination(
    run: AgentRun,
    ground_truth: Union[str, dict],
    threshold: float = 0.8,
) -> None:
    """Assert that the agent output is grounded in the provided truth.

    Uses TF-IDF cosine similarity to compare the agent's output against
    ground truth — no external API calls required.

    Args:
        run: The agent execution trace to check.
        ground_truth: Reference text or dict to compare against.
            If dict, it's converted to "key: value" pairs.
        threshold: Minimum similarity score (0.0-1.0). Default 0.8.

    Raises:
        AgentAssertionError: If similarity falls below the threshold.
    """
    # Extract output text
    output = _extract_text(run.output_data)
    if not output:
        raise AgentAssertionError(
            "Agent run has no output_data to check for hallucination.",
            run=run,
            details={"output_data": run.output_data},
        )

    # Convert ground truth to text
    truth_text = _extract_text(ground_truth)
    if not truth_text:
        raise AgentAssertionError(
            "Ground truth is empty — cannot check for hallucination.",
            run=run,
            details={"ground_truth": ground_truth},
        )

    # Calculate similarity using TF-IDF cosine similarity
    similarity = _tfidf_cosine_similarity(output, truth_text)

    if similarity < threshold:
        raise AgentAssertionError(
            f"Potential hallucination detected. "
            f"Similarity score {similarity:.4f} is below threshold {threshold:.4f}. "
            f"Output may not be grounded in the provided truth.",
            run=run,
            details={
                "similarity": similarity,
                "threshold": threshold,
                "output_preview": output[:200],
                "truth_preview": truth_text[:200],
            },
        )


def _extract_text(data: object) -> str:
    """Extract text from various data types."""
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        parts = []
        for key, value in data.items():
            parts.append(f"{key}: {value}")
        return "\n".join(parts)
    if isinstance(data, list):
        return "\n".join(str(item) for item in data)
    return str(data)


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    # Lowercase and split on non-alphanumeric characters
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    # Filter very short tokens
    return [t for t in tokens if len(t) > 1]


def _tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    """Calculate TF-IDF cosine similarity between two texts.

    A pure-Python implementation with no external dependencies.
    """
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)

    if not tokens_a or not tokens_b:
        return 0.0

    # Build term frequencies
    tf_a = Counter(tokens_a)
    tf_b = Counter(tokens_b)

    # Build vocabulary
    vocab = set(tf_a.keys()) | set(tf_b.keys())

    if not vocab:
        return 0.0

    # IDF: treat the two documents as a 2-document corpus
    idf: dict[str, float] = {}
    for term in vocab:
        doc_count = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        idf[term] = math.log(2.0 / doc_count) + 1.0  # smooth IDF

    # TF-IDF vectors
    vec_a: dict[str, float] = {}
    vec_b: dict[str, float] = {}

    for term in vocab:
        vec_a[term] = tf_a.get(term, 0) * idf[term]
        vec_b[term] = tf_b.get(term, 0) * idf[term]

    # Cosine similarity
    dot_product = sum(vec_a[t] * vec_b[t] for t in vocab)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)
