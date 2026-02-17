# Quickstart

Get started with AgentProof in under 5 minutes.

## Installation

```bash
pip install agentproof
```

For framework-specific support:

```bash
pip install agentproof[langchain]   # LangChain
pip install agentproof[crewai]      # CrewAI
pip install agentproof[openai]      # OpenAI Agents SDK
pip install agentproof[otel]        # Any OTEL-instrumented framework
pip install agentproof[all]         # Everything
```

## Your First Test

### 1. Build an AgentRun

AgentProof tests operate on `AgentRun` objects — universal traces of agent execution.

```python
from agentproof import AgentRun, Step, StepType, ToolCall, LLMCall

run = AgentRun(
    agent_name="my-agent",
    steps=[
        Step(
            step_type=StepType.TOOL_CALL,
            name="tool:search",
            tool_calls=[ToolCall(name="search", arguments={"q": "test"})],
        ),
        Step(
            step_type=StepType.LLM_CALL,
            name="llm:gpt-4o",
            llm_calls=[
                LLMCall(model="gpt-4o", prompt_tokens=500, completion_tokens=100, total_tokens=600)
            ],
        ),
    ],
    output_data="Search results for 'test'...",
)
```

### 2. Write Assertions

```python
from agentproof import assert_tool_called, assert_max_cost, assert_max_steps

def test_my_agent():
    assert_tool_called(run, "search")
    assert_max_cost(run, 0.50)
    assert_max_steps(run, 10)
```

### 3. Run with pytest

```bash
pytest -v
```

## Using the Recorder

For real agents, use the `@agentproof.record` decorator:

```python
import agentproof

@agentproof.record(agent_name="my-agent", output_dir="./traces")
def my_agent(prompt: str) -> str:
    agentproof.add_tool_call("search", arguments={"query": prompt})
    agentproof.add_llm_call("gpt-4o", prompt_tokens=500, completion_tokens=200)
    return "result"

result = my_agent("hello")
run = my_agent.last_run  # Access the recorded trace
```

## Using Framework Adapters

```python
# LangChain
from agentproof.adapters.langchain import from_langchain_run
run = from_langchain_run(agent_executor.invoke({"input": "..."}))

# CrewAI
from agentproof.adapters.crewai import from_crewai_result
run = from_crewai_result(crew.kickoff())
```

## Next Steps

- [Assertions Reference](assertions.md) — All 5 core assertions
- [Adapters Guide](adapters.md) — Framework integration details
- [Snapshot Testing](snapshots.md) — Behavioral regression testing
- [CI/CD Setup](ci-cd.md) — GitHub Actions integration
