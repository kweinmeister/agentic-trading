"""Tests for the shared A2A FastAPI application factory."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from a2a.server.request_handlers import DefaultRequestHandler, RequestHandler
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from common.utils.a2a_app import create_a2a_app
from common.utils.task_store import BoundedInMemoryTaskStore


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
    with pytest.raises(RuntimeError, match="drain boom"), TestClient(app):
        pass
    mock_executor.close.assert_awaited_once()


@pytest.mark.parametrize(
    "has_aclose",
    [
        pytest.param(True, id="handler-with-aclose"),
        pytest.param(False, id="handler-without-aclose"),
    ],
)
def test_create_a2a_app_lifespan_without_executor(
    mock_a2a_routes,
    has_aclose: bool,
) -> None:
    """Lifespan succeeds when agent_executor is None, with or without handler.aclose()."""
    if has_aclose:
        handler = MagicMock()
        handler.aclose = AsyncMock()
    else:
        handler = MagicMock(spec=RequestHandler)

    app = create_a2a_app(MagicMock(), handler, agent_executor=None)
    with TestClient(app) as test_client:
        resp = test_client.get("/nonexistent")
        assert resp.status_code == 404
    if has_aclose:
        handler.aclose.assert_awaited_once()


def test_create_a2a_app_real_handler_serves_agent_card_and_openapi(
    test_agent_card,
) -> None:
    """Seam test: real DefaultRequestHandler + add_a2a_routes_to_fastapi serve AgentCard and OpenAPI."""
    mock_executor = MagicMock()
    mock_executor.close = AsyncMock()
    handler = DefaultRequestHandler(
        agent_executor=mock_executor,
        task_store=BoundedInMemoryTaskStore(),
        agent_card=test_agent_card,
    )

    app = create_a2a_app(test_agent_card, handler, agent_executor=mock_executor)
    with TestClient(app) as test_client:
        card_resp = test_client.get("/.well-known/agent-card.json")
        assert card_resp.status_code == 200
        assert card_resp.json()["name"] == test_agent_card.name

        openapi_resp = test_client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        openapi_paths = openapi_resp.json()["paths"]
        assert "/.well-known/agent-card.json" in openapi_paths
        assert "/a2a/jsonrpc" in openapi_paths
    mock_executor.close.assert_awaited_once()
