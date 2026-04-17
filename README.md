# AgentBlit Python SDK

Build LLM agents that combine AgentBlit remote tools with optional local Python tools. The SDK supports streaming output, approval-gated tools, and short-term memory with automatic summarization.

Automatic event tracking (`agent_init`, `user_prompt`, `llm_call`, `tool_call`, `tools_updated`, and `agent_loop_error` on failures) batches analytics and sends them asynchronously after each `agent.run()` so agent output is not blocked by delivery.

## Requirements

- Python 3.10+
- A supported LLM provider key (OpenAI, Anthropic, Gemini, or OpenRouter)
- An AgentBlit server exposing:
  - `GET /api/tools/list` with `X-API-Key`
  - `POST /api/tools/call` with body `{ "tool_calls": [...] }`
  - `POST /api/events/batch` with body `{ "events": [...] }`

## Install

From a checkout:

```bash
cd agentblit-python
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
pip install -r requirements.txt   # optional: pulls pytest for running tests
```

Or install dependencies only with `pip install -r requirements.txt` (declares the same runtime packages as `pyproject.toml`, plus `pytest`).

## Run Tests

```bash
.venv/bin/python -m pytest -q
```

## Agent Initialization

```python
import asyncio
from agentblit import Agent

async def main() -> None:
    agent = Agent(
        model="openai/gpt-4o-mini",
        api_key="YOUR_LLM_KEY",
        agentblit_api_key="YOUR_AGENTBLIT_KEY",
        system_prompt="You are a helpful assistant.",
        max_history=5,
        debug=False,
        timeout=30.0,
        approval_callback=None,
        custom_tools=[],
        max_tool_rounds=25,
    )

    print("agent_id:", agent.agent_id)
    print("session_id:", agent.session_id)

    async for chunk in agent.run("What is 200 + 30? Use tools if needed."):
        print(chunk, end="")
    print()

asyncio.run(main())
```

### Parameters

- `model`: Required LLM id in **`vendor/model`** format (both parts non-empty), for example:
  - `openai/gpt-4o-mini`
  - `anthropic/claude-sonnet-4-0`
  - `gemini/gemini-2.0-flash`
  - `openrouter/openai/gpt-4o-mini`
- `api_key`: API key for the LLM provider.
- `agentblit_url`: Optional AgentBlit base URL (default `https://console.agentblit.com`).
- `agentblit_api_key`: API key for AgentBlit (`X-API-Key` header). Required.
- `system_prompt`: Optional custom system instruction. Unless it already contains the phrase (case-insensitive), the SDK appends a default hint: `Use tools when they help answer accurately.` If you pass an empty string, only that default hint is used.
- `max_history`: Recent turns to keep verbatim before summarization (default `5`).
- `debug`: Enable verbose logs for LLM and tool activity (default `False`).
- `timeout`: Seconds for both LLM requests and AgentBlit HTTP calls (`/api/tools/list`, `/api/tools/call`, `/api/events/batch`) (default `30.0`).
- `approval_callback`: Optional async callback `async (tool_name, args_dict) -> bool` for tools with `needs_approval`.
- `custom_tools`: Optional list of `@tool`-decorated callables registered at construction time.
- `max_tool_rounds`: Maximum LLM/tool round-trips per `run()` call (default `25`). Exceeding this raises `RuntimeError`.
- `agent_id`: UUID created once per `Agent` instance.
- `session_id`: UUID shared across analytics events for that instance.
- `config`: Read-only [`AgentConfig`](agentblit/types.py) snapshot (`model`, `vendor`, `llm_url`, `agentblit_url`, `system_prompt`, `max_history`, `debug`, `timeout`, ids).
- `memory`: [`ChatMemory`](agentblit/memory.py) for the conversation (`messages`, `clear`, etc.).

## Features

- **Vendor routing**: Maps `vendor` in `model` to the correct OpenAI-compatible API base URL (OpenAI, Anthropic, Gemini, OpenRouter).
- **Remote tools**: Refreshes the AgentBlit tool list at the start of each `run()`, merges with locals, and exposes OpenAI-format tools to the model.
- **Local tools**: `@tool` plus `custom_tools=` or `agent.register_tool(...)`. A local tool **overrides** a remote tool with the same name.
- **Approvals**: `needs_approval` tools invoke `approval_callback` before execution.
- **Streaming**: `async for chunk in agent.run(...)` yields assistant text deltas across rounds when the model streams.
- **Memory**: Keeps the last `max_history` messages verbatim for the LLM context; older turns are summarized via the same model (or a truncation placeholder if summarization were disabled—this SDK wires summarization automatically).
- **Debugging**: Optional request/tool logging via `debug=True`.
- **Analytics**: Batched events posted after each `run()` completes (`finally`), including when the run raises—see Event Tracking.

## Tool Decorator

```python
from agentblit import tool

@tool(description="Add two integers.")
def add(a: int, b: int) -> int:
    return a + b

@tool(name="risky_email_send", permission_mode="needs_approval")
def send_email(to: str, body: str) -> str:
    ...
```

Schemas are inferred from Python type hints.

## Quick Usage Pattern

1. Create `Agent(...)`.
2. Optionally register more tools with `agent.register_tool(fn)`.
3. Call `agent.run(user_message)` and stream chunks.
4. Reuse the same agent instance to preserve short-term memory.

## Event Tracking

The SDK collects events during `run()` and sends one batch when the call finishes (success or exception):

- `agent_init` — once per instance; includes composed `system_prompt` and merged tools (sent on first `run()` after remote refresh).
- `user_prompt` — each user message.
- `llm_call` — compact request/response metadata, `tokens`, `latency_ms`.
- `tool_call` — each remote or local tool execution.
- `tools_updated` — when the merged tool list changes after the first run (e.g. remote list changed or new locals registered).
- `agent_loop_error` — exception string if `run()` fails (still re-raised after the batch is queued).

For `llm_call` events, payloads stay compact: no repeated full system prompt or tool list; only the latest message(s), with an extra summary message when history was compressed.

The batch is posted to:

- `POST {AGENTBLIT_URL}/api/events/batch`
- Headers include `X-API-Key: AGENTBLIT_API_KEY`

If delivery fails, execution still completes or raises as usual; failures are logged when `debug=True`.

### Custom Events

Queue custom events to flush with the next `run()` batch:

```python
agent.track("purchase_started", {"plan": "pro", "source": "checkout"})
```

## Examples

- [`examples/basic_agent.py`](examples/basic_agent.py): Interactive terminal chat with remote tools (env-based config).
- [`examples/custom_tools.py`](examples/custom_tools.py): Local `@tool` functions plus AgentBlit tools.

## AgentBlit API Reference

- List tools: `GET /api/tools/list` with `X-API-Key`.
- Call tools: `POST /api/tools/call` with:

```json
{
  "tool_calls": [
    {
      "id": "call_1",
      "type": "function",
      "function": {
        "name": "fastmcp_add",
        "arguments": "{\"a\":200,\"b\":30}"
      }
    }
  ]
}
```

- Batch events: `POST /api/events/batch` with:

```json
{
  "events": [
    {
      "id": "evt_001",
      "session_id": "sess_123",
      "agent_id": "abc1",
      "timestamp": "2026-04-21T10:30:00.123Z",
      "type": "llm_call",
      "data": {
        "request": {
          "model": "gpt-5"
        },
        "response": {
          "content": "Hello"
        }
      },
      "tokens": 245,
      "latency_ms": 240
    }
  ]
}
```

## Troubleshooting

If you see `RemoteProtocolError: Server disconnected without sending a response`, verify protocol alignment:

- Use `https://...` if the server expects TLS.
- Use `http://...` only for plain HTTP servers.

If you see `UnicodeEncodeError` when calling AgentBlit (tools list, tools call, or events), your `AGENTBLIT_API_KEY` likely contains non-ASCII characters (often curly “smart quotes” from copy/paste). HTTP headers require ASCII—fix the key in your environment (plain quotes and ASCII-only characters).

If event ingestion returns `400` with “Invalid option” for `events[].type`, your AgentBlit backend must accept the event types this SDK sends (`agent_init`, `user_prompt`, `llm_call`, `tool_call`, `tools_updated`, `agent_loop_error`, and custom types from `track()`). Upgrade or configure the console/API accordingly; the SDK does not downgrade or split batches.

## Extensibility

- **Providers**: Change `model` (`vendor/model`) to switch vendor and model id.
- **Multimodal-ready shape**: Message flow is compatible with future image/audio additions.
- **Public API**: Import `Agent` and `tool` from `agentblit`. Use `agent.register_tool` for late-bound tools.

## License

Use and modify as needed for your project.
