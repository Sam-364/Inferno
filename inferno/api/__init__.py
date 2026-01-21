"""API module for Inferno.

Provides OpenAI-compatible REST API endpoints for serving LLMs.
"""

from inferno.api.server import create_app, serve

__all__ = ["create_app", "serve"]
