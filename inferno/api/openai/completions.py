"""OpenAI-compatible completions endpoint."""

from typing import Optional, Union, AsyncIterator
import uuid
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from inferno.api.openai.protocol import (
    CompletionRequest,
    CompletionResponse,
    CompletionChoice,
    CompletionStreamResponse,
    UsageInfo,
    ErrorResponse,
)
from inferno.sampling.params import SamplingParams
from inferno.core.async_engine import AsyncInfernoEngine
from inferno.api.streaming import create_stream_response, ServerSentEvent
from inferno.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


def _create_sampling_params(request: CompletionRequest) -> SamplingParams:
    """Create SamplingParams from request."""
    return SamplingParams(
        n=request.n,
        best_of=request.best_of,
        temperature=request.temperature,
        top_p=request.top_p,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
        stop=request.stop,
        max_tokens=request.max_tokens,
        logprobs=request.logprobs,
        seed=request.seed,
    )


async def _generate_completion(
    engine: AsyncInfernoEngine,
    request: CompletionRequest,
) -> CompletionResponse:
    """Generate completion (non-streaming)."""
    # Handle multiple prompts
    prompts = request.prompt
    if isinstance(prompts, str):
        prompts = [prompts]

    sampling_params = _create_sampling_params(request)

    # Generate for all prompts
    all_choices = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for i, prompt in enumerate(prompts):
        request_id = f"cmpl-{uuid.uuid4().hex[:8]}"

        output = await engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        )

        # Create choice(s)
        for j, completion in enumerate(output.outputs):
            text = completion.text
            if request.echo:
                text = prompt + text

            choice = CompletionChoice(
                index=i * request.n + j,
                text=text,
                finish_reason=completion.finish_reason,
                logprobs=None,  # TODO: implement logprobs
            )
            all_choices.append(choice)

        total_prompt_tokens += output.num_prompt_tokens
        total_completion_tokens += output.num_generated_tokens

    return CompletionResponse(
        id=f"cmpl-{uuid.uuid4().hex}",
        model=request.model,
        choices=all_choices,
        usage=UsageInfo(
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            total_tokens=total_prompt_tokens + total_completion_tokens,
        ),
    )


async def _generate_completion_stream(
    engine: AsyncInfernoEngine,
    request: CompletionRequest,
) -> AsyncIterator[str]:
    """Generate streaming completion."""
    prompt = request.prompt
    if isinstance(prompt, list):
        prompt = prompt[0]  # Only first prompt for streaming

    sampling_params = _create_sampling_params(request)
    request_id = f"cmpl-{uuid.uuid4().hex}"

    # Send initial chunk with echo if requested
    if request.echo:
        chunk = CompletionStreamResponse(
            id=request_id,
            model=request.model,
            choices=[
                CompletionChoice(
                    index=0,
                    text=prompt,
                    finish_reason=None,
                )
            ],
        )
        yield f"data: {chunk.model_dump_json()}\n\n"

    # Stream generated tokens
    async for output in engine.generate_stream(
        prompt=prompt,
        sampling_params=sampling_params,
        request_id=request_id,
    ):
        for completion in output.outputs:
            chunk = CompletionStreamResponse(
                id=request_id,
                model=request.model,
                choices=[
                    CompletionChoice(
                        index=0,
                        text=completion.text,
                        finish_reason=completion.finish_reason if output.finished else None,
                    )
                ],
            )
            yield f"data: {chunk.model_dump_json()}\n\n"

    yield "data: [DONE]\n\n"


def create_completions_router(engine: AsyncInfernoEngine) -> APIRouter:
    """Create completions router with engine."""

    @router.post("/v1/completions", response_model=None)
    async def create_completion(
        request: CompletionRequest,
    ):
        """Create text completion."""
        try:
            if request.stream:
                return StreamingResponse(
                    _generate_completion_stream(engine, request),
                    media_type="text/event-stream",
                )
            else:
                return await _generate_completion(engine, request)
        except Exception as e:
            logger.error(f"Error in completion: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    return router
