"""Tests for the shared A2A FastAPI application factory."""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from common.utils.a2a_app import create_a2a_app


def test_create_a2a_app_registers_routes_and_openapi() -> None:
    """create_a2a_app mounts Agent Card, JSON-RPC, and REST routes via add_a2a_routes_to_fastapi."""
    mock_card = MagicMock()
    mock_handler = MagicMock()
    with (
        patch("common.utils.a2a_app.create_agent_card_routes") as mock_card_routes,
        patch("common.utils.a2a_app.create_jsonrpc_routes") as mock_rpc_routes,
        patch("common.utils.a2a_app.create_rest_routes") as mock_rest_routes,
    ):
        mock_card_routes.return_value = [
            APIRoute(path="/.well-known/agent-card.json", endpoint=lambda: None),
        ]
        mock_rpc_routes.return_value = [
            APIRoute(path="/a2a/jsonrpc", endpoint=lambda: None, methods=["POST"]),
        ]
        mock_rest_routes.return_value = [
            APIRoute(path="/a2a/rest/run", endpoint=lambda: None, methods=["POST"]),
        ]

        app = create_a2a_app(mock_card, mock_handler)
        paths = {route.path for route in app.routes if hasattr(route, "path")}
        assert "/.well-known/agent-card.json" in paths
        assert "/a2a/jsonrpc" in paths
        assert "/a2a/rest/run" in paths
        mock_card_routes.assert_called_once_with(mock_card)
        mock_rpc_routes.assert_called_once_with(mock_handler, rpc_url="/a2a/jsonrpc")
        mock_rest_routes.assert_called_once_with(mock_handler, path_prefix="/a2a/rest")

        openapi_paths = app.openapi()["paths"]
        assert "/.well-known/agent-card.json" in openapi_paths
        assert "/a2a/jsonrpc" in openapi_paths
        assert "/a2a/rest/run" in openapi_paths


def test_create_a2a_app_lifespan_closes_handler_then_executor(mock_a2a_routes) -> None:
    """Lifespan shutdown drains request_handler.aclose() before awaiting agent_executor.close()."""
    call_order: list[str] = []
    mock_handler = MagicMock()
    mock_handler.aclose = AsyncMock(side_effect=lambda: call_order.append("handler"))
    mock_executor = MagicMock()
    mock_executor.close = AsyncMock(side_effect=lambda: call_order.append("executor"))

    app = create_a2a_app(MagicMock(), mock_handler, agent_executor=mock_executor)
    with TestClient(app):
        mock_handler.aclose.assert_not_called()
        mock_executor.close.assert_not_called()
    assert call_order == ["handler", "executor"]


def test_create_a2a_app_lifespan_closes_executor_when_handler_aclose_fails(
    mock_a2a_routes,
) -> None:
    """agent_executor.close() still runs even if request_handler.aclose() raises."""
    mock_handler = MagicMock()
    mock_handler.aclose = AsyncMock(side_effect=RuntimeError("drain boom"))
    mock_executor = MagicMock()
    mock_executor.close = AsyncMock()

    app = create_a2a_app(MagicMock(), mock_handler, agent_executor=mock_executor)
    try:
        with TestClient(app):
            pass
    except RuntimeError:
        pass
    mock_executor.close.assert_awaited_once()


def test_create_a2a_app_lifespan_without_executor(mock_a2a_routes) -> None:
    """Lifespan startup and shutdown succeed cleanly when agent_executor is None."""
    mock_handler = MagicMock()
    mock_handler.aclose = AsyncMock()
    app = create_a2a_app(MagicMock(), mock_handler, agent_executor=None)
    with TestClient(app) as test_client:
        resp = test_client.get("/nonexistent")
        assert resp.status_code == 404
    mock_handler.aclose.assert_awaited_once()
