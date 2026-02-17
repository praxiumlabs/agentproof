# Assertions Reference

AgentProof provides 5 core behavioral assertions. All raise `AgentAssertionError` (extends `AssertionError`) on failure, so they work naturally with pytest.

## assert_tool_called

Assert that a specific tool was called during the agent run.

```python
from agentproof import assert_tool_called

# Tool was called at least once
assert_tool_called(run, "search")

# Tool was called exactly 3 times
assert_tool_called(run, "search", times=3)
```

**Failure message:**
```
AgentAssertionError: Expected tool 'search' to be called at least once,
but it was never called. Tools called: ['read', 'write']
```

## assert_tool_order

Assert that tools were called in the specified order. Other tools may appear between the expected ones.

```python
from agentproof import assert_tool_order

# search must come before analyze, which must come before respond
assert_tool_order(run, ["search", "analyze", "respond"])
```

**Failure message:**
```
AgentAssertionError: Tools not called in expected order.
Expected order: ['search', 'analyze', 'respond'].
Actual order: ['analyze', 'search', 'respond'].
Missing or out of order: ['analyze']
```

## assert_max_cost

Assert that the total run cost does not exceed a budget. Uses the bundled cost database (200+ models) to calculate costs from token counts.

```python
from agentproof import assert_max_cost

# Must cost less than $0.50
assert_max_cost(run, max_usd=0.50)
```

**Failure message:**
```
AgentAssertionError: Agent run cost $0.750000 exceeds budget of $0.500000.
Over budget by $0.250000.
```

## assert_max_steps

Assert that the agent did not exceed a maximum number of steps. Catches infinite loops, runaway agents, or inefficient execution.

```python
from agentproof import assert_max_steps

# Must complete in 10 steps or fewer
assert_max_steps(run, max_steps=10)
```

**Failure message:**
```
AgentAssertionError: Agent took 15 steps, exceeding maximum of 10.
Step names: ['search', 'read', 'search', ...]
```

## assert_no_hallucination

Assert that the agent output is grounded in provided ground truth. Uses TF-IDF cosine similarity — no external API calls needed.

```python
from agentproof import assert_no_hallucination

# Output should be at least 80% similar to ground truth
assert_no_hallucination(run, ground_truth="The capital of France is Paris.")

# Custom threshold
assert_no_hallucination(run, ground_truth={"capital": "Paris"}, threshold=0.7)
```

**Failure message:**
```
AgentAssertionError: Potential hallucination detected.
Similarity score 0.3421 is below threshold 0.8000.
Output may not be grounded in the provided truth.
```

## Custom Assertions

You can write custom assertions using the `AgentRun` model:

```python
def assert_no_errors(run):
    errors = [s for s in run.steps if s.error]
    assert not errors, f"Agent had {len(errors)} errors: {[s.error for s in errors]}"

def assert_used_cheaper_model(run):
    for step in run.steps:
        for llm in step.llm_calls:
            assert llm.model != "gpt-4", f"Step '{step.name}' used expensive gpt-4"
```
