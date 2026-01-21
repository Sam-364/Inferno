"""OpenAI-compatible chat completions endpoint."""

from typing import Optional, Union, AsyncIterator, List
import uuid
import time

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from inferno.api.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChoice,
    ChatCompletionStreamResponse,
    ChatCompletionStreamChoice,
    ChatMessage,
    UsageInfo,
)
from inferno.sampling.params import SamplingParams
from inferno.core.async_engine import AsyncInfernoEngine
from inferno.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


def _create_sampling_params(request: ChatCompletionRequest) -> SamplingParams:
    """Create SamplingParams from request."""
    return SamplingParams(
        n=request.n,
        temperature=request.temperature,
        top_p=request.top_p,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
        stop=request.stop,
        max_tokens=request.max_tokens,
        logprobs=request.top_logprobs,
        seed=request.seed,
    )


def _format_chat_prompt(
    messages: List[ChatMessage],
    tokenizer,
) -> str:
    """Format chat messages into a prompt string."""
    # Try to use chat template if available
    message_dicts = [
        {"role": m.role, "content": m.content or ""}
        for m in messages
    ]

    try:
        return tokenizer.apply_chat_template(
            message_dicts,
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception:
        # Fallback to simple formatting
        prompt = ""
        for msg in messages:
            role = msg.role.capitalize()
            content = msg.content or ""
            prompt += f"{role}: {content}\n"
        prompt += "Assistant: "
        return prompt


async def _generate_chat_completion(
    engine: AsyncInfernoEngine,
    request: ChatCompletionRequest,
) -> ChatCompletionResponse:
    """Generate chat completion (non-streaming)."""
    sampling_params = _create_sampling_params(request)

    # Format prompt
    prompt = _format_chat_prompt(request.messages, engine.tokenizer)

    request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

    output = await engine.generate(
        prompt=prompt,
        sampling_params=sampling_params,
        request_id=request_id,
    )

    # Create choices
    choices = []
    for i, completion in enumerate(output.outputs):
        choice = ChatCompletionChoice(
            index=i,
            message=ChatMessage(
                role="assistant",
                content=completion.text,
            ),
            finish_reason=completion.finish_reason,
        )
        choices.append(choice)

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        model=request.model,
        choices=choices,
        usage=UsageInfo(
            prompt_tokens=output.num_prompt_tokens,
            completion_tokens=output.num_generated_tokens,
            total_tokens=output.num_prompt_tokens + output.num_generated_tokens,
        ),
    )


async def _generate_chat_completion_stream(
    engine: AsyncInfernoEngine,
    request: ChatCompletionRequest,
) -> AsyncIterator[str]:
    """Generate streaming chat completion."""
    sampling_params = _create_sampling_params(request)

    # Format prompt
    prompt = _format_chat_prompt(request.messages, engine.tokenizer)

    request_id = f"chatcmpl-{uuid.uuid4().hex}"

    # Send initial chunk with role
    initial_chunk = ChatCompletionStreamResponse(
        id=request_id,
        model=request.model,
        choices=[
            ChatCompletionStreamChoice(
                index=0,
                delta=ChatMessage(role="assistant", content=""),
                finish_reason=None,
            )
        ],
    )
    yield f"data: {initial_chunk.model_dump_json()}\n\n"

    # Stream generated content
    prev_text = ""
    async for output in engine.generate_stream(
        prompt=prompt,
        sampling_params=sampling_params,
        request_id=request_id,
    ):
        for completion in output.outputs:
            # Get new text since last chunk
            new_text = completion.text[len(prev_text):]
            prev_text = completion.text

            if new_text or output.finished:
                chunk = ChatCompletionStreamResponse(
                    id=request_id,
                    model=request.model,
                    choices=[
                        ChatCompletionStreamChoice(
                            index=0,
                            delta=ChatMessage(role="assistant", content=new_text),
                            finish_reason=completion.finish_reason if output.finished else None,
                        )
                    ],
                )
                yield f"data: {chunk.model_dump_json()}\n\n"

    yield "data: [DONE]\n\n"


def create_chat_router(engine: AsyncInfernoEngine) -> APIRouter:
    """Create chat router with engine."""

    @router.post("/v1/chat/completions", response_model=None)
    async def create_chat_completion(
        request: ChatCompletionRequest,
    ):
        """Create chat completion."""
        try:
            if request.stream:
                return StreamingResponse(
                    _generate_chat_completion_stream(engine, request),
                    media_type="text/event-stream",
                )
            else:
                return await _generate_chat_completion(engine, request)
        except Exception as e:
            logger.error(f"Error in chat completion: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    return router
