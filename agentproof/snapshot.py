"""AgentProof snapshot testing — behavioral snapshots for agent traces.

Like Jest snapshots but for agent execution behavior. Captures the
"shape" of an agent run (tool sequence, step types, output structure)
and compares against saved snapshots. Detects behavioral regressions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .types import AgentRun


class SnapshotMismatchError(AssertionError):
    """Raised when an agent run doesn't match its saved snapshot."""

    def __init__(
        self,
        message: str,
        expected: dict[str, Any],
        actual: dict[str, Any],
    ):
        self.expected = expected
        self.actual = actual
        super().__init__(message)


def create_snapshot(run: AgentRun, include_output: bool = False) -> dict[str, Any]:
    """Create a behavioral snapshot from an AgentRun.

    Captures the "shape" of the run — the sequence of operations,
    not the specific data. This makes snapshots stable across runs
    with different inputs.

    Args:
        run: The agent run to snapshot.
        include_output: Whether to include output_data in the snapshot.

    Returns:
        A dict representing the behavioral snapshot.
    """
    snapshot: dict[str, Any] = {
        "agent_name": run.agent_name,
        "framework": run.framework,
        "total_steps": run.total_steps,
        "step_sequence": [
            {
                "step_type": step.step_type.value,
                "name": step.name,
                "tool_calls": [tc.name for tc in step.tool_calls],
                "llm_models": [lc.model for lc in step.llm_calls],
                "has_error": step.error is not None,
            }
            for step in run.steps
        ],
        "tool_sequence": run.tool_names,
        "has_error": run.error is not None,
    }

    if include_output and run.output_data is not None:
        snapshot["output_data"] = run.output_data

    return snapshot


def assert_snapshot(
    run: AgentRun,
    snapshot_path: str | Path,
    *,
    update: bool = False,
    include_output: bool = False,
) -> None:
    """Assert that an agent run matches its saved behavioral snapshot.

    On first run (no snapshot file exists), creates the snapshot.
    On subsequent runs, compares against the saved snapshot.

    Args:
        run: The agent run to check.
        snapshot_path: Path to the snapshot JSON file.
        update: If True, update the snapshot instead of comparing.
        include_output: Whether to include output_data in snapshot.

    Raises:
        SnapshotMismatchError: If the run doesn't match the snapshot.
    """
    filepath = Path(snapshot_path)
    actual = create_snapshot(run, include_output=include_output)

    if update or not filepath.exists():
        # Create or update snapshot
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(
            json.dumps(actual, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return

    # Load and compare
    saved_text = filepath.read_text(encoding="utf-8")
    expected = json.loads(saved_text)

    diffs = _diff_snapshots(expected, actual)

    if diffs:
        diff_report = "\n".join(f"  - {d}" for d in diffs)
        raise SnapshotMismatchError(
            f"Snapshot mismatch at {filepath}:\n{diff_report}\n\n"
            f"Run with update=True to update the snapshot.",
            expected=expected,
            actual=actual,
        )


def _diff_snapshots(
    expected: dict[str, Any],
    actual: dict[str, Any],
    prefix: str = "",
) -> list[str]:
    """Find differences between two snapshot dicts."""
    diffs: list[str] = []

    all_keys = set(expected.keys()) | set(actual.keys())

    for key in sorted(all_keys):
        path = f"{prefix}.{key}" if prefix else key

        if key not in expected:
            diffs.append(f"New key '{path}': {actual[key]!r}")
        elif key not in actual:
            diffs.append(f"Missing key '{path}': was {expected[key]!r}")
        elif expected[key] != actual[key]:
            if isinstance(expected[key], dict) and isinstance(actual[key], dict):
                diffs.extend(_diff_snapshots(expected[key], actual[key], path))
            elif isinstance(expected[key], list) and isinstance(actual[key], list):
                if len(expected[key]) != len(actual[key]):
                    diffs.append(
                        f"'{path}' length changed: "
                        f"{len(expected[key])} -> {len(actual[key])}"
                    )
                else:
                    for i, (e, a) in enumerate(zip(expected[key], actual[key])):
                        if e != a:
                            if isinstance(e, dict) and isinstance(a, dict):
                                diffs.extend(
                                    _diff_snapshots(e, a, f"{path}[{i}]")
                                )
                            else:
                                diffs.append(
                                    f"'{path}[{i}]' changed: {e!r} -> {a!r}"
                                )
            else:
                diffs.append(
                    f"'{path}' changed: {expected[key]!r} -> {actual[key]!r}"
                )

    return diffs
