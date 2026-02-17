# Framework Adapters

AgentProof works with any agent framework through adapters that convert framework-native formats into the universal `AgentRun` model.

## LangChain

```bash
pip install agentproof[langchain]
```

### From AgentExecutor output

```python
from agentproof.adapters.langchain import from_langchain_run

result = agent_executor.invoke({"input": "Find cheap flights to NYC"})
run = from_langchain_run(result, agent_name="flight-agent")

assert_tool_called(run, "search_flights")
```

### From callback events

```python
from agentproof.adapters.langchain import from_langchain_callbacks

events = [...]  # Captured from LangChain callbacks
run = from_langchain_callbacks(events)
```

## CrewAI

```bash
pip install agentproof[crewai]
```

### From Crew.kickoff() result

```python
from agentproof.adapters.crewai import from_crewai_result

result = crew.kickoff()
run = from_crewai_result(result, agent_name="research-crew")

assert_tool_called(run, "search")
```

### From task data

```python
from agentproof.adapters.crewai import from_crewai_tasks

tasks = [
    {"agent": "researcher", "output": "...", "tools_used": ["search"]},
    {"agent": "writer", "output": "...", "tools_used": []},
]
run = from_crewai_tasks(tasks)
```

## OpenAI Agents SDK

```bash
pip install agentproof[openai]
```

### From Runner.run() response

```python
from agentproof.adapters.openai_agents import from_openai_response

response = await Runner.run(agent, "Book a flight")
run = from_openai_response(response)

assert_tool_called(run, "book_flight")
```

### From chat completion messages

```python
from agentproof.adapters.openai_agents import from_openai_messages

messages = [
    {"role": "assistant", "tool_calls": [...]},
    {"role": "tool", "content": "..."},
    {"role": "assistant", "content": "Done!"},
]
run = from_openai_messages(messages, model="gpt-4o")
```

## OpenTelemetry (Generic)

```bash
pip install agentproof[otel]
```

Works with any OTEL-instrumented framework.

```python
from agentproof.adapters.otel import from_otel_spans

spans = [
    {
        "name": "llm.chat",
        "attributes": {
            "gen_ai.request.model": "gpt-4o",
            "gen_ai.usage.prompt_tokens": 500,
            "gen_ai.usage.completion_tokens": 200,
        },
        "startTimeUnixNano": 1700000000000000000,
        "endTimeUnixNano": 1700000001000000000,
    }
]
run = from_otel_spans(spans)
```

## Writing Custom Adapters

Create your own adapter by converting to `AgentRun`:

```python
from agentproof import AgentRun, Step, StepType, ToolCall

def from_my_framework(data) -> AgentRun:
    steps = []
    for action in data.actions:
        step = Step(
            step_type=StepType.TOOL_CALL,
            name=f"tool:{action.name}",
            tool_calls=[ToolCall(name=action.name, arguments=action.args)],
        )
        steps.append(step)

    return AgentRun(
        agent_name="my-agent",
        framework="my-framework",
        steps=steps,
        output_data=data.result,
    )
```
