# Snapshot Testing

AgentProof snapshot testing captures the behavioral "shape" of an agent run and detects regressions — like Jest snapshots but for agent behavior.

## How It Works

A snapshot captures:
- Agent name and framework
- Number of steps
- Sequence of step types and names
- Tool call sequence
- Whether errors occurred

It does **not** capture specific data values, timestamps, or IDs — making snapshots stable across runs with different inputs.

## Basic Usage

```python
from agentproof import assert_snapshot

def test_agent_behavior(snapshot_dir):
    run = my_agent("book a flight")
    assert_snapshot(run, snapshot_dir / "booking.json")
```

**First run:** Creates the snapshot file.
**Subsequent runs:** Compares against the saved snapshot. Fails if behavior changed.

## Updating Snapshots

When behavior intentionally changes:

```bash
pytest --agentproof-update-snapshots
```

Or programmatically:

```python
assert_snapshot(run, "snapshots/booking.json", update=True)
```

## Snapshot Format

```json
{
  "agent_name": "booking-agent",
  "framework": "langchain",
  "total_steps": 4,
  "step_sequence": [
    {
      "step_type": "tool_call",
      "name": "tool:search_flights",
      "tool_calls": ["search_flights"],
      "llm_models": [],
      "has_error": false
    },
    {
      "step_type": "llm_call",
      "name": "llm:gpt-4o",
      "tool_calls": [],
      "llm_models": ["gpt-4o"],
      "has_error": false
    }
  ],
  "tool_sequence": ["search_flights", "book_flight"],
  "has_error": false
}
```

## Including Output

By default, snapshots don't include output data. To include it:

```python
assert_snapshot(run, path, include_output=True)
```

## Inspecting Snapshots

```python
from agentproof import create_snapshot

snapshot = create_snapshot(run)
print(snapshot["tool_sequence"])  # ['search', 'analyze', 'respond']
print(snapshot["total_steps"])    # 3
```

## CI Integration

Add snapshot files to version control:

```bash
git add tests/snapshots/
```

When snapshots fail in CI, the error shows exactly what changed:

```
SnapshotMismatchError: Snapshot mismatch at tests/snapshots/booking.json:
  - 'total_steps' changed: 3 -> 4
  - 'tool_sequence' length changed: 2 -> 3
```
