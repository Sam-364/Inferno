"""Server-Sent Events (SSE) streaming support."""

from typing import AsyncIterator, Any, Optional
from dataclasses import dataclass
import json


@dataclass
class ServerSentEvent:
    """A Server-Sent Event."""

    data: str
    event: Optional[str] = None
    id: Optional[str] = None
    retry: Optional[int] = None

    def encode(self) -> str:
        """Encode the event as SSE format."""
        lines = []

        if self.id is not None:
            lines.append(f"id: {self.id}")

        if self.event is not None:
            lines.append(f"event: {self.event}")

        if self.retry is not None:
            lines.append(f"retry: {self.retry}")

        for line in self.data.split("\n"):
            lines.append(f"data: {line}")

        return "\n".join(lines) + "\n\n"


async def create_stream_response(
    stream: AsyncIterator[Any],
    event_type: Optional[str] = None,
) -> AsyncIterator[str]:
    """Create SSE stream from async iterator.

    Args:
        stream: Async iterator of data objects.
        event_type: Optional event type for all events.

    Yields:
        SSE-formatted strings.
    """
    async for item in stream:
        if isinstance(item, str):
            data = item
        elif hasattr(item, "model_dump_json"):
            data = item.model_dump_json()
        else:
            data = json.dumps(item)

        event = ServerSentEvent(
            data=data,
            event=event_type,
        )
        yield event.encode()

    # Send done signal
    yield ServerSentEvent(data="[DONE]").encode()


class StreamingResponseWrapper:
    """Wrapper for streaming responses with cleanup."""

    def __init__(
        self,
        stream: AsyncIterator[str],
        cleanup_callback=None,
    ):
        self.stream = stream
        self.cleanup_callback = cleanup_callback

    async def __aiter__(self):
        try:
            async for chunk in self.stream:
                yield chunk
        finally:
            if self.cleanup_callback:
                await self.cleanup_callback()
