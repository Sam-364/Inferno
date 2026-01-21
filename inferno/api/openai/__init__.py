"""OpenAI-compatible API endpoints."""

from inferno.api.openai.protocol import (
    CompletionRequest,
    CompletionResponse,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorResponse,
)

__all__ = [
    "CompletionRequest",
    "CompletionResponse",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ErrorResponse",
]
