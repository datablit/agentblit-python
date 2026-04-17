"""
Example: register local Python functions as tools alongside AgentBlit tools.

Environment variables: same as basic_agent.py (OPENAI_API_KEY, AGENTBLIT_*, etc.).
"""

from __future__ import annotations

import asyncio
import os
import sys

from agentblit import Agent, tool


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        print(
            f"Missing environment variable {name}.\n"
            f"  export {name}=your-key-here",
            file=sys.stderr,
        )
        sys.exit(1)
    return value


@tool(description="Return a friendly greeting for a name.")
def greet(name: str) -> str:
    return f"Hello, {name}!"


@tool(
    name="double",
    description="Double an integer.",
    permission_mode="always_allow",
)
def double_value(x: int) -> int:
    return x * 2


async def main() -> None:
    openai_key = _require_env("OPENAI_API_KEY")
    agentblit_key = _require_env("AGENTBLIT_API_KEY")

    agent = Agent(
        model=os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"),
        api_key=openai_key,
        agentblit_url=os.environ.get(
            "AGENTBLIT_URL", "https://console.agentblit.com"
        ),
        agentblit_api_key=agentblit_key,
        system_prompt="You are concise.",
        max_history=5,
        debug=True,
        custom_tools=[greet, double_value],
    )

    # Or register after construction:
    # agent.register_tool(greet)

    prompt = os.environ.get(
        "AGENTBLIT_PROMPT",
        "Use the greet tool for the name Ada, then double 21 with double.",
    )
    async for chunk in agent.run(prompt):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
