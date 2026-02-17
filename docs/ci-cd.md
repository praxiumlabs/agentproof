# CI/CD Integration

Run AgentProof tests in your CI pipeline to catch behavioral regressions before they reach production.

## GitHub Actions

### Using the AgentProof Action

```yaml
name: Agent Tests
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: praxiumlabs/agentproof@v1
        with:
          test-path: tests/
          python-version: "3.12"
```

### Manual Setup

```yaml
name: Agent Tests
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: |
          pip install agentproof
          pip install -r requirements.txt
      - run: pytest tests/ -v
```

## Replay-Based CI

Test against recorded traces without making API calls:

```yaml
- run: pytest tests/test_replay.py -v
```

```python
# tests/test_replay.py
from agentproof import load_trace, assert_tool_called, assert_max_cost

def test_booking_replay():
    run = load_trace("tests/fixtures/booking_success.jsonl")
    assert_tool_called(run, "book_flight")
    assert_max_cost(run, 0.50)
```

## Snapshot CI

Snapshot files should be committed to version control:

```bash
git add tests/snapshots/
```

To update snapshots in CI (e.g., after intentional changes):

```yaml
- run: pytest tests/ --agentproof-update-snapshots
```

## Cost Budget Gates

Block deploys that exceed cost budgets:

```python
def test_cost_gate():
    run = load_trace("tests/fixtures/production_run.jsonl")
    assert_max_cost(run, 1.00)  # Fail if any run costs > $1
```

## Multi-Python Testing

```yaml
strategy:
  matrix:
    python-version: ["3.10", "3.11", "3.12", "3.13"]

steps:
  - uses: actions/setup-python@v5
    with:
      python-version: ${{ matrix.python-version }}
  - run: pip install agentproof && pytest
```
