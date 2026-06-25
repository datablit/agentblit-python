"""
Example: pass OpenAI-style multimodal input content parts to agent.run().

Environment variables:
  LLM_API_KEY          — required
  AGENTBLIT_API_KEY    — required
  AGENTBLIT_IMAGE_URL  — required image URL for the multimodal example
  LLM_MODEL            — optional (default openai/gpt-4o-mini)
"""

from __future__ import annotations

import asyncio
import os
import sys

from agentblit import Agent


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        print(
            f"Missing environment variable {name}.\n"
            f"  export {name}=your-value",
            file=sys.stderr,
        )
        sys.exit(1)
    return value


async def main() -> None:
    llm_key = _require_env("LLM_API_KEY")
    agentblit_key = _require_env("AGENTBLIT_API_KEY")
    image_url = _require_env("AGENTBLIT_IMAGE_URL")

    agent = Agent(
        api_key=llm_key,
        agentblit_api_key=agentblit_key,
    )

    user_input = [
        {"type": "text", "text": "Describe this image in two concise bullet points."},
        {"type": "image_url", "image_url": {"url": image_url, "detail": "auto"}},
    ]

    async for chunk in agent.run(user_input):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
