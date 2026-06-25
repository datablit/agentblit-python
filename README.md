# AgentBlit Python SDK

Build LLM agents with:
- AgentBlit remote tools
- optional local Python tools
- streaming output
- approval-gated actions
- short-term memory with automatic summarization

## Install

```bash
cd agentblit-python
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## Quick Start

```python
import asyncio
from agentblit import Agent, tool

@tool(description="Add two integers.")
def add(a: int, b: int) -> int:
    return a + b

async def main() -> None:
    agent = Agent(
        api_key="YOUR_LLM_KEY",
        agentblit_api_key="YOUR_AGENTBLIT_KEY",
        custom_tools=[add],
    )

    async for chunk in agent.run("What is 200 + 30? Use tools if needed."):
        print(chunk, end="")
    print()

asyncio.run(main())
```

## Multimodal Input (OpenAI Content Parts)

`agent.run(...)` accepts:
- a plain string (existing behavior), or
- OpenAI-style content parts (`text`, `image_url`, `file`), or
- an object with a `content` field containing either of the above.

```python
input_parts = [
    {"type": "text", "text": "What is shown in this image?"},
    {
        "type": "image_url",
        "image_url": {"url": "https://example.com/sample.png", "detail": "auto"},
    },
]

async for chunk in agent.run(input_parts):
    # Output stream stays text chunks.
    print(chunk, end="")
print()
```

---

## 1) Agent Initialization Configs

`Agent(...)` accepts:

| Key | Type | Required | Default | Values / Format | Use Case |
|---|---|---|---|---|---|
| `api_key` | `str` | Yes | - | LLM provider API key | Send model requests |
| `agentblit_api_key` | `str` | Yes | - | AgentBlit API key (`X-API-Key`) | Load agent config + remote tools + analytics events |
| `agentblit_url` | `str` | No | `https://console.agentblit.com` | Valid base URL | Self-hosted or staging AgentBlit |
| `max_history` | `int` | No | `5` | Integer `>= 1` | Keep recent messages before summarization |
| `max_tool_rounds` | `int` | No | `25` | Integer `>= 1` | Limit LLM-tool loop iterations |
| `debug` | `bool` | No | `False` | `True` or `False` | Enable verbose SDK logs |
| `timeout` | `float` (seconds) | No | `30.0` | Positive number | Control HTTP timeout for LLM + AgentBlit |
| `approval_callback` | `async (tool_name, args_dict) -> bool` | No | - | Async function | Approve/reject `needs_approval` tools |
| `custom_tools` | `list` | No | `[]` | Local `@tool` callables | Register app-specific local tools |

---

## 2) All SDK Features

- Vendor routing for `openai`, `anthropic`, `gemini`, and `openrouter`
- Remote AgentBlit agent config and tools (`GET /api/1.0/agent`, `POST /api/1.0/tools/call`)
- Local tools via `@tool`, `custom_tools`, and `agent.register_tool(...)`
- Approval-gated tools (`needs_approval`) with callback support
- OpenAI-native multimodal inputs (`text`, `image_url`, `file`)
- Streaming text responses with `async for chunk in agent.run(...)`
- Multi-round tool calling in one `run()`
- Memory summarization using `max_history`
- Default system guidance to use tools and available long-term memory tools (`retrieveRelevantMemory`, `updateMemory`) when needed
- Automatic analytics batching (`agent_init`, `user_prompt`, `llm_call`, `tool_call`, `tools_updated`, `agent_loop_error`)
- Custom analytics via `agent.track(event_type, properties)`

---

## 3) Examples

### Example 1: Basic Streaming Agent

```python
agent = Agent(
    api_key="YOUR_LLM_KEY",
    agentblit_api_key="YOUR_AGENTBLIT_KEY",
)
```

Model, system prompt, agent id, and remote tools are loaded from AgentBlit on the first `run()`.

### Example 2: Approval-Gated Tool

```python
async def approval_callback(tool_name: str, args_dict: dict) -> bool:
    print("Approve tool call?", tool_name, args_dict)
    return tool_name != "delete_production_data"

agent = Agent(
    api_key="YOUR_LLM_KEY",
    agentblit_api_key="YOUR_AGENTBLIT_KEY",
    approval_callback=approval_callback,
)
```

## Repo Examples

- [`examples/basic_agent.py`](examples/basic_agent.py) - interactive terminal chat with remote tools.
- [`examples/custom_tools.py`](examples/custom_tools.py) - local `@tool` functions + AgentBlit tools.
- [`examples/multimodal_input.py`](examples/multimodal_input.py) - OpenAI-style multimodal input with text stream output.
