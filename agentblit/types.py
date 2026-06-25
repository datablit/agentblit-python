"""Core types for the AgentBlit SDK."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Optional, TypedDict


@dataclass
class ToolDefinition:
    """A tool exposed to the LLM (remote AgentBlit or custom)."""

    name: str
    description: str
    input_schema: dict[str, Any]
    permission_mode: str = "always_allow"  # always_allow | needs_approval
    output_schema: Optional[dict[str, Any]] = None
    # If set, tool is executed locally instead of via AgentBlit API
    handler: Optional[Callable[..., Any]] = None


@dataclass
class AgentBlitAgentConfig:
    """Agent configuration returned by AgentBlit ``GET /api/1.0/agent``."""

    id: str
    name: str
    model: str
    system_prompt: str


@dataclass
class AgentConfig:
    """Configuration snapshot for Agent (optional introspection / tests)."""

    model: str
    vendor: str
    llm_url: str
    agentblit_url: str
    system_prompt: str
    max_history: int
    debug: bool
    timeout: float
    agent_id: str
    session_id: str


# Approval: async (tool_name, arguments_dict) -> bool
ApprovalCallback = Callable[[str, dict[str, Any]], Awaitable[bool]]

# Summarize older messages for memory compression
SummarizeFn = Callable[[list[dict[str, Any]]], Awaitable[str]]


class OpenAITextContentPart(TypedDict):
    type: Literal["text"]
    text: str


class OpenAIImageURLPayload(TypedDict, total=False):
    url: str
    detail: str


class OpenAIImageURLContentPart(TypedDict):
    type: Literal["image_url"]
    image_url: OpenAIImageURLPayload


class OpenAIFilePayload(TypedDict, total=False):
    file_id: str
    file_data: str
    filename: str


class OpenAIFileContentPart(TypedDict):
    type: Literal["file"]
    file: OpenAIFilePayload


OpenAIInputContentPart = (
    OpenAITextContentPart | OpenAIImageURLContentPart | OpenAIFileContentPart
)
ChatMessageContent = str | list[OpenAIInputContentPart] | None


class AgentRunInputMessage(TypedDict):
    content: str | list[OpenAIInputContentPart]


AgentRunInput = str | list[OpenAIInputContentPart] | AgentRunInputMessage
