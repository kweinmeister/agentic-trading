"""Tests for the shared A2A FastAPI application factory."""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from common.utils.a2a_app import create_a2a_app


def test_create_a2a_app_registers_routes() -> None:
    """create_a2a_app mounts Agent Card, JSON-RPC, and REST routes."""
    with (
        patch("common.utils.a2a_app.create_agent_card_routes") as mock_card_routes,
        patch("common.utils.a2a_app.create_jsonrpc_routes") as mock_rpc_routes,
        patch("common.utils.a2a_app.create_rest_routes") as mock_rest_routes,
    ):
        mock_card_routes.return_value = [
            APIRoute(path="/.well-known/agent-card.json", endpoint=lambda: None),
        ]
        mock_rpc_routes.return_value = [
            APIRoute(path="/a2a/jsonrpc", endpoint=lambda: None),
        ]
        mock_rest_routes.return_value = [
            APIRoute(path="/a2a/rest/run", endpoint=lambda: None),
        ]

        app = create_a2a_app(MagicMock(), MagicMock())
        paths = {route.path for route in app.routes if hasattr(route, "path")}
        assert "/.well-known/agent-card.json" in paths
        assert "/a2a/jsonrpc" in paths
        assert "/a2a/rest/run" in paths


def test_create_a2a_app_lifespan_closes_executor() -> None:
    """Lifespan shutdown awaits agent_executor.close() when provided."""
    mock_executor = MagicMock()
    mock_executor.close = AsyncMock()

    with (
        patch("common.utils.a2a_app.create_agent_card_routes", return_value=[]),
        patch("common.utils.a2a_app.create_jsonrpc_routes", return_value=[]),
        patch("common.utils.a2a_app.create_rest_routes", return_value=[]),
    ):
        app = create_a2a_app(MagicMock(), MagicMock(), agent_executor=mock_executor)
        with TestClient(app):
            mock_executor.close.assert_not_called()
        mock_executor.close.assert_awaited_once()


def test_create_a2a_app_lifespan_without_executor() -> None:
    """Lifespan startup and shutdown succeed when agent_executor is None."""
    with (
        patch("common.utils.a2a_app.create_agent_card_routes", return_value=[]),
        patch("common.utils.a2a_app.create_jsonrpc_routes", return_value=[]),
        patch("common.utils.a2a_app.create_rest_routes", return_value=[]),
    ):
        app = create_a2a_app(MagicMock(), MagicMock(), agent_executor=None)
        with TestClient(app):
            pass
