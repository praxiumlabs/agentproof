#!/bin/bash
set -e

echo "=== AgentProof CI Runner ==="

# Install agentproof
pip install agentproof

# Install extra deps if provided
if [ -n "$INPUT_EXTRA_DEPS" ]; then
    pip install $INPUT_EXTRA_DEPS
fi

# Install project deps
if [ -f requirements.txt ]; then
    pip install -r requirements.txt
fi

# Build pytest args
ARGS="${INPUT_TEST_PATH:-tests/} -v --tb=short"

if [ "$INPUT_UPDATE_SNAPSHOTS" = "true" ]; then
    ARGS="$ARGS --agentproof-update-snapshots"
fi

echo "Running: pytest $ARGS"
pytest $ARGS
