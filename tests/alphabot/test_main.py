"""Tests for the AlphaBot CLI."""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from alphabot.__main__ import create_app
from alphabot.__main__ import main as alphabot_main
from alphabot.agent_executor import AlphaBotAgentExecutor
from common.utils.task_store import BoundedInMemoryTaskStore


@pytest.fixture
def mock_alphabot_routes():
    """Patch shared A2A route factories with empty route lists for lifespan tests."""
    with (
        patch("common.utils.a2a_app.create_agent_card_routes", return_value=[]),
        patch("common.utils.a2a_app.create_jsonrpc_routes", return_value=[]),
        patch("common.utils.a2a_app.create_rest_routes", return_value=[]),
    ):
        yield


def test_alphabot_main_uses_env_var_for_url() -> None:
    """Tests that alphabot.__main__ uses the ALPHABOT_SERVICE_URL env var when set."""
    runner = CliRunner()
    public_url = "https://my-alphabot-service.com"

    with (
        patch.dict(os.environ, {"ALPHABOT_SERVICE_URL": public_url}),
        patch("alphabot.__main__.DefaultRequestHandler") as mock_handler,
        patch("uvicorn.Server"),
    ):
        result = runner.invoke(alphabot_main, ["--port", "8080"])

        assert result.exit_code == 0
        mock_handler.assert_called_once()

        # Check the agent_card argument passed to the constructor
        _, kwargs = mock_handler.call_args
        agent_card = kwargs.get("agent_card")
        assert agent_card is not None
        assert len(agent_card.supported_interfaces) > 0
        assert agent_card.supported_interfaces[0].url == f"{public_url}/a2a/jsonrpc"


def test_alphabot_main_falls_back_to_host_port() -> None:
    """Tests that alphabot.__main__ falls back to host/port when the env var is not set."""
    runner = CliRunner()
    host = "127.0.0.1"
    port = 8088

    # Ensure the environment variable is not set
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("alphabot.__main__.DefaultRequestHandler") as mock_handler,
        patch("uvicorn.Server"),
    ):
        result = runner.invoke(
            alphabot_main,
            ["--host", host, "--port", str(port)],
        )

        assert result.exit_code == 0
        mock_handler.assert_called_once()

        # Check the agent_card argument
        _, kwargs = mock_handler.call_args
        agent_card = kwargs.get("agent_card")
        assert agent_card is not None
        assert len(agent_card.supported_interfaces) > 0
        assert (
            agent_card.supported_interfaces[0].url
            == f"http://{host}:{port}/a2a/jsonrpc"
        )


def test_alphabot_agent_card_wiring() -> None:
    """Tests that alphabot's AgentCard is constructed with all expected metadata, capabilities and skills."""
    runner = CliRunner()
    with (
        patch("alphabot.__main__.DefaultRequestHandler") as mock_handler,
        patch("uvicorn.Server"),
    ):
        result = runner.invoke(alphabot_main, ["--port", "8080"])
        assert result.exit_code == 0

        _, kwargs = mock_handler.call_args
        agent_card = kwargs.get("agent_card")
        assert agent_card is not None
        assert agent_card.name == "AlphaBot Agent"
        assert agent_card.version == "1.0.0"
        assert agent_card.capabilities.streaming is False
        assert agent_card.capabilities.push_notifications is False
        assert len(agent_card.skills) == 1
        skill = agent_card.skills[0]
        assert skill.id == "provide_trade_signal"
        assert skill.name == "Provide Trade Signal"
        assert agent_card.default_input_modes == ["data"]
        assert agent_card.default_output_modes == ["data"]

        # Check supported interfaces
        bindings = [
            interface.protocol_binding for interface in agent_card.supported_interfaces
        ]
        assert "JSONRPC" in bindings
        assert "HTTP+JSON" in bindings


def test_alphabot_fastapi_app_routes() -> None:
    """Tests that the create_app factory correctly registers the JSON-RPC, REST, and Agent Card routes."""
    mock_card = MagicMock()
    mock_handler = MagicMock()
    # Mocking necessary methods that create_routes might call
    mock_card.model_dump_json.return_value = "{}"

    with (
        patch("common.utils.a2a_app.create_agent_card_routes") as mock_card_routes,
        patch("common.utils.a2a_app.create_jsonrpc_routes") as mock_rpc_routes,
        patch("common.utils.a2a_app.create_rest_routes") as mock_rest_routes,
    ):
        from fastapi.routing import APIRoute

        # Stub route objects
        mock_card_routes.return_value = [
            APIRoute(path="/.well-known/agent-card.json", endpoint=lambda: None),
        ]
        mock_rpc_routes.return_value = [
            APIRoute(path="/a2a/jsonrpc", endpoint=lambda: None),
        ]
        mock_rest_routes.return_value = [
            APIRoute(path="/a2a/rest/run", endpoint=lambda: None),
        ]

        app = create_app(mock_card, mock_handler)

        paths = {route.path for route in app.routes if hasattr(route, "path")}
        assert "/.well-known/agent-card.json" in paths
        assert "/a2a/jsonrpc" in paths
        assert "/a2a/rest/run" in paths


def test_alphabot_fastapi_lifespan_closes_executor(mock_alphabot_routes) -> None:
    """Tests that FastAPI lifespan shutdown calls agent_executor.close()."""
    mock_executor = MagicMock()
    mock_executor.close = AsyncMock()

    app = create_app(MagicMock(), MagicMock(), agent_executor=mock_executor)
    with TestClient(app):
        mock_executor.close.assert_not_called()
    mock_executor.close.assert_awaited_once()


def test_alphabot_main_wires_bounded_task_store_and_executor() -> None:
    """main() wires BoundedInMemoryTaskStore and passes agent_executor to create_app."""
    runner = CliRunner()
    with (
        patch("alphabot.__main__.DefaultRequestHandler") as mock_handler,
        patch("alphabot.__main__.create_app") as mock_create_app,
        patch("uvicorn.Server"),
    ):
        result = runner.invoke(alphabot_main, ["--port", "8080"])

        assert result.exit_code == 0
        _, handler_kwargs = mock_handler.call_args
        assert isinstance(handler_kwargs["task_store"], BoundedInMemoryTaskStore)
        _, app_kwargs = mock_create_app.call_args
        assert app_kwargs["agent_executor"] is handler_kwargs["agent_executor"]


def test_alphabot_fastapi_lifespan_closes_real_executor_chain(
    mock_alphabot_routes,
) -> None:
    """Full shutdown seam: FastAPI lifespan -> Executor -> Agent -> A2ARiskCheckTool -> httpx."""
    executor = AlphaBotAgentExecutor()
    executor._adk_runner.close = AsyncMock()

    with patch("httpx.AsyncClient.aclose", new_callable=AsyncMock) as mock_aclose:
        app = create_app(MagicMock(), MagicMock(), agent_executor=executor)
        with TestClient(app):
            mock_aclose.assert_not_called()
        mock_aclose.assert_awaited_once()
        executor._adk_runner.close.assert_awaited_once()
