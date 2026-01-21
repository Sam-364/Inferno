"""FastAPI server for Inferno.

Provides OpenAI-compatible REST API for LLM inference.
"""

from typing import Optional, List
import argparse
import asyncio
import uvicorn

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from inferno.core.config import EngineConfig
from inferno.core.async_engine import AsyncInfernoEngine
from inferno.api.openai.protocol import (
    ModelCard,
    ModelList,
    ErrorResponse,
)
from inferno.api.openai.completions import create_completions_router
from inferno.api.openai.chat import create_chat_router
from inferno.utils.logger import get_logger, configure_logging

logger = get_logger(__name__)


def create_app(
    engine: AsyncInfernoEngine,
    model_name: Optional[str] = None,
) -> FastAPI:
    """Create FastAPI application.

    Args:
        engine: Async inference engine.
        model_name: Model name to report.

    Returns:
        FastAPI application.
    """
    app = FastAPI(
        title="Inferno API",
        description="OpenAI-compatible API for LLM inference",
        version="0.1.0",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Store engine in app state
    app.state.engine = engine
    app.state.model_name = model_name or "inferno-model"

    # Error handler
    @app.exception_handler(Exception)
    async def exception_handler(request: Request, exc: Exception):
        logger.error(f"Request failed: {exc}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                message=str(exc),
                type="internal_error",
            ).model_dump(),
        )

    # Health check
    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    @app.get("/v1/health")
    async def health_v1():
        return {"status": "healthy"}

    # Models endpoint
    @app.get("/v1/models")
    async def list_models() -> ModelList:
        return ModelList(
            data=[
                ModelCard(
                    id=app.state.model_name,
                    owned_by="inferno",
                )
            ]
        )

    @app.get("/v1/models/{model_id}")
    async def get_model(model_id: str) -> ModelCard:
        if model_id != app.state.model_name:
            raise HTTPException(status_code=404, detail="Model not found")
        return ModelCard(
            id=app.state.model_name,
            owned_by="inferno",
        )

    # Include API routers
    completions_router = create_completions_router(engine)
    chat_router = create_chat_router(engine)

    app.include_router(completions_router)
    app.include_router(chat_router)

    @app.on_event("startup")
    async def startup():
        logger.info("Starting Inferno API server...")
        await engine.initialize()
        logger.info("Engine initialized, server ready")

    @app.on_event("shutdown")
    async def shutdown():
        logger.info("Shutting down Inferno API server...")
        await engine.shutdown()

    return app


async def serve(
    model_name_or_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    dtype: str = "auto",
    trust_remote_code: bool = False,
    gpu_memory_utilization: float = 0.9,
    max_model_len: Optional[int] = None,
    tensor_parallel_size: int = 1,
    **kwargs,
) -> None:
    """Start the API server.

    Args:
        model_name_or_path: Model to serve.
        host: Host to bind to.
        port: Port to bind to.
        dtype: Data type for model.
        trust_remote_code: Whether to trust remote code.
        gpu_memory_utilization: GPU memory utilization.
        max_model_len: Maximum model length.
        tensor_parallel_size: Tensor parallelism size.
        **kwargs: Additional engine config.
    """
    configure_logging()

    logger.info(f"Loading model: {model_name_or_path}")

    # Create engine
    engine = AsyncInfernoEngine.from_model(
        model_name_or_path=model_name_or_path,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        **kwargs,
    )

    # Create app
    app = create_app(engine, model_name=model_name_or_path)

    # Run server
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    await server.serve()


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Inferno API Server")

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name or path",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Data type for model weights",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code from HuggingFace",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU memory utilization for KV cache",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum model sequence length",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallelism size",
    )

    args = parser.parse_args()

    asyncio.run(serve(
        model_name_or_path=args.model,
        host=args.host,
        port=args.port,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
    ))


if __name__ == "__main__":
    main()
