"""Shared FastAPI application factory for A2A agent services."""

from contextlib import asynccontextmanager
from typing import Protocol

from a2a.server.request_handlers import RequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
    create_rest_routes,
)
from a2a.types import AgentCard
from fastapi import FastAPI


class CloseableExecutor(Protocol):
    """Protocol for A2A agent executors that expose an async close() hook."""

    async def close(self) -> None:
        """Release resources owned by the executor."""
        ...


def create_a2a_app(
    agent_card: AgentCard,
    request_handler: RequestHandler,
    agent_executor: CloseableExecutor | None = None,
) -> FastAPI:
    """Create a FastAPI app with mounted A2A routes and shutdown lifecycle."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            try:
                aclose = getattr(request_handler, "aclose", None)
                if callable(aclose):
                    await aclose()
            finally:
                if agent_executor is not None:
                    await agent_executor.close()

    agent_card_routes = create_agent_card_routes(agent_card)
    jsonrpc_routes = create_jsonrpc_routes(request_handler, rpc_url="/a2a/jsonrpc")
    rest_routes = create_rest_routes(request_handler, path_prefix="/a2a/rest")

    app = FastAPI(lifespan=lifespan)
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=agent_card_routes,
        jsonrpc_routes=jsonrpc_routes,
        rest_routes=rest_routes,
    )
    return app
