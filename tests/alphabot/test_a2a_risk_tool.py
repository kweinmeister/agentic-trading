"""Tests for the A2A Risk Check Tool."""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from a2a.client import (
    A2AClientError,
    A2AClientTimeoutError,
    AgentCardResolutionError,
)
from a2a.helpers import get_data_parts, new_data_part
from a2a.types import (
    AgentCard,
    Artifact,
    Message,
    Part,
    Role,
    SendMessageRequest,
    StreamResponse,
    Task,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions import Session
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools import ToolContext

from alphabot.a2a_risk_tool import A2ARiskCheckTool
from alphabot.agent import AlphaBotAgent
from common.models import RiskCheckResult
from tests.conftest import create_async_error_iterator


@pytest.fixture
def tool_context(adk_session: Session) -> Context:
    """Fixture to create a mock ToolContext."""
    return ToolContext(
        invocation_context=InvocationContext(
            invocation_id="test-invocation-id",
            session=adk_session,
            agent=AlphaBotAgent(),
            session_service=InMemorySessionService(),
        ),
    )


def create_success_response_message(result_data: dict) -> Message:
    """Create a successful A2A Message response for mocking."""
    risk_check_result = RiskCheckResult.model_validate(result_data)
    return Message(
        message_id="test-message-id",
        context_id="test-context-id",
        task_id="test-task-id",
        role=Role.ROLE_AGENT,
        parts=[new_data_part(risk_check_result.model_dump(mode="json"))],
    )


def _verify_a2a_payload(
    mock_a2a_client: MagicMock,
    args: dict,
) -> None:
    """Verify the payload sent to the A2AClient."""
    mock_a2a_client.send_message.assert_called_once()
    request: SendMessageRequest = mock_a2a_client.send_message.call_args[0][0]
    sent_message = request.message
    assert sent_message.parts
    data_parts = get_data_parts(sent_message.parts)
    assert len(data_parts) == 1
    sent_payload = data_parts[0]
    assert isinstance(sent_payload, dict)
    assert sent_payload["trade_proposal"] == args["trade_proposal"]
    assert sent_payload["portfolio_state"] == args["portfolio_state"]


@pytest.mark.asyncio
async def test_run_async_approved(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    mock_a2a_send_message_generator,
) -> None:
    """Test using shared fixtures for input data."""
    # Arrange
    args = {
        "trade_proposal": {
            "action": "BUY",
            "quantity": 10,
            "price": 100.0,
            "ticker": "TEST",
        },
        "portfolio_state": {"cash": 10000.0, "shares": 50, "total_value": 15000.0},
        "risk_params": {"risk_guard_url": "http://mock-riskguard.com"},
    }
    expected_result = {"approved": True, "reason": "Within limits"}

    # Use the mocked client from the global fixture
    mock_a2a_client = mock_alphabot_a2a["mock_a2a_client"]
    mock_resolver_instance = mock_alphabot_a2a["mock_resolver_instance"]
    mock_resolver_instance.get_agent_card.return_value = test_agent_card

    # Configure the mock client's send_message to be an async generator function.
    mock_send_message = mock_a2a_send_message_generator(
        create_success_response_message(expected_result),
    )

    # Replace the send_message method directly with our async generator spy
    mock_a2a_client.send_message = MagicMock(side_effect=mock_send_message)

    # Act
    event = await risk_check_tool.run_async(args=args, tool_context=tool_context)

    # Assert
    assert event.content is not None
    assert event.content.parts
    response_part = event.content.parts[0]
    assert response_part.function_response is not None
    response_data = response_part.function_response.response
    assert response_data is not None
    assert response_data == expected_result

    # Verify the payload sent to the mocked A2A client
    _verify_a2a_payload(mock_a2a_client, args)


@pytest.fixture
def risk_check_args_factory():
    """Build standard A2ARiskCheckTool args with optional risk_params override."""

    def _build(
        risk_params: dict | None = None, *, include_risk_params: bool = True
    ) -> dict:
        args: dict = {
            "trade_proposal": {
                "action": "BUY",
                "quantity": 10,
                "price": 100.0,
                "ticker": "TEST",
            },
            "portfolio_state": {
                "cash": 10000.0,
                "shares": 50,
                "total_value": 15000.0,
            },
        }
        if include_risk_params:
            args["risk_params"] = risk_params
        return args

    return _build


def _extract_tool_response(event) -> dict:
    assert event.content is not None
    assert event.content.parts
    fn_resp = event.content.parts[0].function_response
    assert fn_resp is not None
    assert fn_resp.response is not None
    return fn_resp.response


@pytest.mark.asyncio
async def test_run_async_rejects_ssrf_riskguard_url(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    risk_check_args_factory,
) -> None:
    """A2ARiskCheckTool must reject metadata/unapproved RiskGuard URLs before resolving AgentCard."""
    args = risk_check_args_factory(
        risk_params={"riskguard_url": "http://169.254.169.254/latest/meta-data/"},
    )

    event = await risk_check_tool.run_async(args=args, tool_context=tool_context)

    resp = _extract_tool_response(event)
    assert resp["approved"] is False
    assert "Invalid RiskGuard URL" in resp["reason"]
    mock_alphabot_a2a["mock_resolver_instance"].get_agent_card.assert_not_called()


@pytest.mark.parametrize("max_clients", [0, -1])
def test_a2a_risk_tool_rejects_non_positive_max_clients(max_clients: int) -> None:
    """max_clients must be positive."""
    with pytest.raises(ValueError, match="max_clients must be positive"):
        A2ARiskCheckTool(max_clients=max_clients)


@pytest.mark.asyncio
async def test_a2a_risk_tool_lru_client_eviction_and_close(
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    mock_a2a_send_message_generator,
    risk_check_args_factory,
) -> None:
    """Client cache evicts LRU entries beyond max_clients and clears on close()."""
    tool = A2ARiskCheckTool(
        risk_guard_url="http://127.0.0.1:8080",
        max_clients=2,
    )
    mock_alphabot_a2a[
        "mock_resolver_instance"
    ].get_agent_card.return_value = test_agent_card
    mock_a2a_client = mock_alphabot_a2a["mock_a2a_client"]
    mock_a2a_client.send_message = MagicMock(
        side_effect=lambda *_: mock_a2a_send_message_generator(
            create_success_response_message({"approved": True, "reason": "OK"}),
        )(),
    )

    # Populate 2 URLs, touch the first to refresh recency, then add a 3rd
    await tool.run_async(
        args=risk_check_args_factory({"riskguard_url": "http://127.0.0.1:8080"}),
        tool_context=tool_context,
    )
    await tool.run_async(
        args=risk_check_args_factory({"riskguard_url": "http://127.0.0.1:8081"}),
        tool_context=tool_context,
    )
    await tool.run_async(
        args=risk_check_args_factory({"riskguard_url": "http://127.0.0.1:8080"}),
        tool_context=tool_context,
    )
    await tool.run_async(
        args=risk_check_args_factory({"riskguard_url": "http://127.0.0.1:8082"}),
        tool_context=tool_context,
    )

    assert list(tool._a2a_sdk_clients.keys()) == [
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8082",
    ]

    # Replacing httpx_client clears stale cached A2A clients
    tool.httpx_client = AsyncMock()
    assert len(tool._a2a_sdk_clients) == 0

    await tool.close()
    assert len(tool._a2a_sdk_clients) == 0


@pytest.mark.asyncio
async def test_run_async_handles_none_risk_params(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    mock_a2a_send_message_generator,
    risk_check_args_factory,
) -> None:
    """Explicit risk_params=None falls back cleanly to defaults."""
    test_agent_card.supported_interfaces[
        0
    ].url = f"{risk_check_tool.risk_guard_url}/a2a/jsonrpc"
    mock_alphabot_a2a[
        "mock_resolver_instance"
    ].get_agent_card.return_value = test_agent_card
    mock_alphabot_a2a["mock_a2a_client"].send_message = MagicMock(
        side_effect=mock_a2a_send_message_generator(
            create_success_response_message({"approved": True, "reason": "OK"}),
        ),
    )

    event = await risk_check_tool.run_async(
        args=risk_check_args_factory(risk_params=None),
        tool_context=tool_context,
    )

    assert _extract_tool_response(event) == {"approved": True, "reason": "OK"}


@pytest.mark.asyncio
async def test_run_async_rejects_second_hop_ssrf_in_agent_card(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    risk_check_args_factory,
) -> None:
    """A resolved AgentCard pointing to a metadata IP is rejected before client creation."""
    test_agent_card.supported_interfaces[0].url = "http://169.254.169.254/a2a/jsonrpc"
    mock_alphabot_a2a[
        "mock_resolver_instance"
    ].get_agent_card.return_value = test_agent_card

    event = await risk_check_tool.run_async(
        args=risk_check_args_factory(include_risk_params=False),
        tool_context=tool_context,
    )

    resp = _extract_tool_response(event)
    assert resp["approved"] is False
    assert "Invalid RiskGuard URL" in resp["reason"]
    mock_alphabot_a2a["mock_factory_instance"].create.assert_not_called()


@pytest.mark.asyncio
async def test_run_async_rejected(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    mock_a2a_send_message_generator,
) -> None:
    """Test the tool's run_async method for a rejected trade."""
    # Arrange
    args = {
        "trade_proposal": {
            "action": "SELL",
            "quantity": 20,
            "price": 100.0,
            "ticker": "TEST",
        },
        "portfolio_state": {"cash": 10000.0, "shares": 10, "total_value": 11000.0},
        "risk_params": {"risk_guard_url": "http://mock-riskguard.com"},
    }
    expected_result = {"approved": False, "reason": "Exceeds max position size"}
    mock_a2a_client = mock_alphabot_a2a["mock_a2a_client"]
    mock_resolver_instance = mock_alphabot_a2a["mock_resolver_instance"]
    mock_resolver_instance.get_agent_card.return_value = test_agent_card

    # Configure the mock client's send_message to be an async generator function.
    mock_send_message = mock_a2a_send_message_generator(
        create_success_response_message(expected_result),
    )

    # Replace the send_message method directly with our async generator spy
    mock_a2a_client.send_message = MagicMock(side_effect=mock_send_message)

    # Act
    event = await risk_check_tool.run_async(args=args, tool_context=tool_context)

    # Assert
    assert event.content is not None
    assert event.content.parts
    response_part = event.content.parts[0]
    assert response_part.function_response is not None
    response_data = response_part.function_response.response
    assert response_data is not None
    assert response_data == expected_result
    _verify_a2a_payload(mock_a2a_client, args)


@pytest.mark.asyncio
async def test_run_async_handles_malformed_message(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    mock_a2a_send_message_generator,
) -> None:
    """Tests that the tool gracefully handles a malformed A2A response."""
    # Arrange
    args = {
        "trade_proposal": {
            "action": "BUY",
            "quantity": 5,
            "price": 100.0,
            "ticker": "TEST",
        },
        "portfolio_state": {"cash": 10000.0, "shares": 5, "total_value": 10500.0},
        "risk_params": {"risk_guard_url": "http://mock-riskguard.com"},
    }
    malformed_message = Message(
        message_id="malformed-id",
        role=Role.ROLE_AGENT,
        parts=[new_data_part({"some": "data"})],
    )
    mock_a2a_client = mock_alphabot_a2a["mock_a2a_client"]
    mock_resolver_instance = mock_alphabot_a2a["mock_resolver_instance"]
    mock_resolver_instance.get_agent_card.return_value = test_agent_card

    # Configure the mock client's send_message to be an async generator function.
    mock_send_message = mock_a2a_send_message_generator(malformed_message)

    # Replace the send_message method directly with our async generator spy
    mock_a2a_client.send_message = MagicMock(side_effect=mock_send_message)

    # Act
    event = await risk_check_tool.run_async(args=args, tool_context=tool_context)

    # Assert
    assert event.content is not None
    assert event.content.parts
    response_part = event.content.parts[0]
    assert response_part.function_response is not None
    response_data = response_part.function_response.response
    assert response_data is not None
    assert response_data["approved"] is False
    assert "Malformed response from RiskGuard" in response_data["reason"]
    _verify_a2a_payload(mock_a2a_client, args)


@pytest.mark.asyncio
async def test_run_async_a2a_client_timeout(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
) -> None:
    """Tests that the tool handles an A2AClientTimeoutError."""
    # Arrange
    args = {
        "trade_proposal": {
            "action": "BUY",
            "quantity": 10,
            "price": 100.0,
            "ticker": "TEST",
        },
        "portfolio_state": {"cash": 10000.0, "shares": 50, "total_value": 15000.0},
        "risk_params": {"risk_guard_url": "http://mock-riskguard.com"},
    }
    mock_resolver_instance = mock_alphabot_a2a["mock_resolver_instance"]
    mock_resolver_instance.get_agent_card.return_value = test_agent_card
    mock_a2a_client = mock_alphabot_a2a["mock_a2a_client"]

    # Replace the send_message method with our error iterator using the helper function
    mock_a2a_client.send_message = lambda *args, **kwargs: create_async_error_iterator(
        A2AClientTimeoutError,
        "Request timed out",
    )

    # Act
    event = await risk_check_tool.run_async(args=args, tool_context=tool_context)

    # Assert
    assert event.content is not None
    assert event.content.parts
    response_part = event.content.parts[0]
    assert response_part.function_response is not None
    response_data = response_part.function_response.response
    assert response_data is not None
    assert response_data["approved"] is False
    assert "Timeout Error: Request timed out" in response_data["reason"]


@pytest.mark.asyncio
async def test_run_async_a2a_http_error(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
) -> None:
    """Tests that the tool handles an A2AClientHTTPError."""
    # Arrange
    args = {
        "trade_proposal": {
            "action": "BUY",
            "quantity": 10,
            "price": 100.0,
            "ticker": "TEST",
        },
        "portfolio_state": {"cash": 10000.0, "shares": 50, "total_value": 15000.0},
        "risk_params": {"risk_guard_url": "http://mock-riskguard.com"},
    }
    mock_resolver_instance = mock_alphabot_a2a["mock_resolver_instance"]
    mock_resolver_instance.get_agent_card.return_value = test_agent_card
    mock_a2a_client = mock_alphabot_a2a["mock_a2a_client"]

    # Replace the send_message method with our error iterator using the helper function
    mock_a2a_client.send_message = lambda *args, **kwargs: create_async_error_iterator(
        A2AClientError,
        message="Service Unavailable",
    )

    # Act
    event = await risk_check_tool.run_async(args=args, tool_context=tool_context)

    # Assert
    assert event.content is not None
    assert event.content.parts
    response_part = event.content.parts[0]
    assert response_part.function_response is not None
    response_data = response_part.function_response.response
    assert response_data is not None
    assert response_data["approved"] is False
    assert (
        "A2A SDK Error: Service Unavailable. Is RiskGuard running?"
        in response_data["reason"]
    )


@pytest.mark.asyncio
async def test_run_async_transport_resolution_error(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
) -> None:
    """Tests that the tool handles an A2ATransportResolutionError."""
    args = {
        "trade_proposal": {
            "action": "BUY",
            "quantity": 10,
            "price": 100.0,
            "ticker": "TEST",
        },
        "portfolio_state": {"cash": 10000.0, "shares": 50, "total_value": 15000.0},
        "risk_params": {"risk_guard_url": "http://mock-riskguard.com"},
    }
    mock_resolver_instance_risk_tool = mock_alphabot_a2a["mock_resolver_instance"]

    # Mock the agent card resolution to raise an AgentCardResolutionError
    error_message = "Could not resolve agent card"
    mock_resolver_instance_risk_tool.get_agent_card.side_effect = (
        AgentCardResolutionError(
            message=error_message,
            status_code=503,
        )
    )

    # Act
    event = await risk_check_tool.run_async(args=args, tool_context=tool_context)

    # Assert
    assert event.content is not None
    assert event.content.parts
    response_part = event.content.parts[0]
    assert response_part.function_response is not None
    response_data = response_part.function_response.response
    assert response_data is not None
    assert response_data["approved"] is False

    # Verify that the error message matches the expected format
    expected_reason = f"A2A SDK Error: {error_message}. Is RiskGuard running?"
    assert response_data["reason"] == expected_reason


def test_risk_tool_declaration_schema_match(risk_check_tool: A2ARiskCheckTool) -> None:
    """Test that the ADK FunctionDeclaration schema matches the RiskCheckPayload properties."""
    decl = risk_check_tool._get_declaration()
    assert decl.name == "a2a_risk_check"
    params = decl.parameters
    assert params is not None
    assert params.properties is not None
    assert params.required is not None
    assert "trade_proposal" in params.properties
    assert "portfolio_state" in params.properties
    assert "trade_proposal" in params.required
    assert "portfolio_state" in params.required


@pytest.mark.asyncio
async def test_risk_tool_close_client() -> None:
    """Test that closing the tool closes the internal httpx client."""
    mock_client = MagicMock()
    mock_client.aclose = AsyncMock()
    tool = A2ARiskCheckTool(httpx_client=mock_client)
    await tool.close()
    mock_client.aclose.assert_called_once()


@pytest.mark.asyncio
async def test_risk_tool_sends_wrapped_request_and_context_id(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    mock_a2a_send_message_generator,
) -> None:
    """Test that outgoing messages are wrapped in SendMessageRequest and propagate context_id."""
    args = {
        "trade_proposal": {
            "action": "BUY",
            "quantity": 10,
            "price": 100.0,
            "ticker": "TEST",
        },
        "portfolio_state": {"cash": 10000.0, "shares": 50, "total_value": 15000.0},
        "risk_params": {"risk_guard_url": "http://mock-riskguard.com"},
    }
    expected_result = {"approved": True, "reason": "Within limits"}
    mock_a2a_client = mock_alphabot_a2a["mock_a2a_client"]
    mock_resolver_instance = mock_alphabot_a2a["mock_resolver_instance"]
    mock_resolver_instance.get_agent_card.return_value = test_agent_card

    mock_send_message = mock_a2a_send_message_generator(
        create_success_response_message(expected_result),
    )
    spy_send_message = MagicMock(side_effect=mock_send_message)
    mock_a2a_client.send_message = spy_send_message

    await risk_check_tool.run_async(args=args, tool_context=tool_context)

    spy_send_message.assert_called_once()
    call_arg = spy_send_message.call_args[0][0]
    assert isinstance(call_arg, SendMessageRequest)
    assert call_arg.message.context_id == tool_context.session.id


@pytest.mark.asyncio
async def test_risk_tool_missing_arguments(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
) -> None:
    """Test that running with missing parameters returns tool validation error."""
    args = {
        "trade_proposal": {
            "action": "BUY",
            "quantity": 10,
            "price": 100.0,
            "ticker": "TEST",
        },
        # portfolio_state is missing!
    }
    event = await risk_check_tool.run_async(args=args, tool_context=tool_context)
    assert event.content is not None
    assert event.content.parts
    fn_response = event.content.parts[0].function_response
    assert fn_response is not None
    resp = fn_response.response
    assert resp is not None
    assert resp["approved"] is False
    assert "Tool Error: Missing input arguments." in resp["reason"]


@pytest.mark.asyncio
async def test_risk_tool_close_client_default() -> None:
    """Test that closing the tool closes the default internal httpx client when not injected."""
    with patch("httpx.AsyncClient.aclose", new_callable=AsyncMock) as mock_aclose:
        tool = A2ARiskCheckTool()
        assert tool.httpx_client is not None
        assert tool.httpx_client.follow_redirects is False
        await tool.close()
        mock_aclose.assert_called_once()


@pytest.mark.asyncio
async def test_run_async_escapes_control_chars_in_rejected_url_log(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    risk_check_args_factory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Rejected URLs with CRLF must be escaped in warning logs to prevent log forging."""
    bad_url = "http://127.0.0.1:8080/\r\nFAKE_LOG_ENTRY"
    args = risk_check_args_factory(risk_params={"riskguard_url": bad_url})

    with caplog.at_level(logging.WARNING, logger="alphabot.a2a_risk_tool"):
        event = await risk_check_tool.run_async(args=args, tool_context=tool_context)

    resp = _extract_tool_response(event)
    assert resp["approved"] is False
    assert "Invalid RiskGuard URL" in resp["reason"]
    warning_messages = [
        rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING
    ]
    assert len(warning_messages) == 1
    assert "\\r\\nFAKE_LOG_ENTRY" in warning_messages[0]
    assert "\n" not in warning_messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "expected_approved", "expected_reason"),
    [
        pytest.param(
            [
                StreamResponse(
                    message=Message(message_id="m0", role=Role.ROLE_AGENT, parts=[])
                )
            ],
            False,
            "Malformed response from RiskGuard",
            id="message-empty-parts",
        ),
        pytest.param(
            [
                StreamResponse(
                    artifact_update=TaskArtifactUpdateEvent(
                        artifact=Artifact(
                            artifact_id="a1",
                            name="response",
                            parts=[
                                new_data_part(
                                    {"approved": True, "reason": "Artifact OK"}
                                )
                            ],
                        ),
                    ),
                ),
            ],
            True,
            "Artifact OK",
            id="artifact-update-response-valid",
        ),
        pytest.param(
            [
                StreamResponse(
                    artifact_update=TaskArtifactUpdateEvent(
                        artifact=Artifact(artifact_id="a2", name="response", parts=[]),
                    ),
                ),
            ],
            False,
            "Malformed response from RiskGuard",
            id="artifact-update-response-empty",
        ),
        pytest.param(
            [
                StreamResponse(
                    artifact_update=TaskArtifactUpdateEvent(
                        artifact=Artifact(artifact_id="a3", name="debug", parts=[]),
                    ),
                ),
                StreamResponse(
                    message=create_success_response_message(
                        {"approved": True, "reason": "After ignored artifact"},
                    ),
                ),
            ],
            True,
            "After ignored artifact",
            id="artifact-update-unexpected-name-ignored",
        ),
        pytest.param(
            [
                StreamResponse(
                    status_update=TaskStatusUpdateEvent(
                        status=TaskStatus(state=TaskState.TASK_STATE_FAILED),
                    ),
                ),
            ],
            False,
            "RiskGuard execution failed.",
            id="status-update-failed",
        ),
        pytest.param(
            [
                StreamResponse(
                    task=Task(
                        id="t1",
                        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED),
                        artifacts=[
                            Artifact(
                                artifact_id="a4",
                                name="response",
                                parts=[
                                    new_data_part(
                                        {"approved": True, "reason": "Task OK"}
                                    )
                                ],
                            ),
                        ],
                    ),
                ),
            ],
            True,
            "Task OK",
            id="task-with-response-artifact-valid",
        ),
        pytest.param(
            [
                StreamResponse(
                    task=Task(
                        id="t2",
                        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED),
                        artifacts=[
                            Artifact(artifact_id="a5", name="response", parts=[])
                        ],
                    ),
                ),
            ],
            False,
            "Malformed response from RiskGuard",
            id="task-with-response-artifact-empty",
        ),
        pytest.param(
            [
                StreamResponse(
                    task=Task(
                        id="t3",
                        status=TaskStatus(
                            state=TaskState.TASK_STATE_FAILED,
                            message=Message(
                                message_id="err-m",
                                role=Role.ROLE_AGENT,
                                parts=[Part(text="risk rule exploded")],
                            ),
                        ),
                    ),
                ),
            ],
            False,
            "RiskGuard execution failed: risk rule exploded",
            id="task-failed-with-message",
        ),
        pytest.param(
            [
                StreamResponse(
                    task=Task(
                        id="t4",
                        status=TaskStatus(state=TaskState.TASK_STATE_FAILED),
                    ),
                ),
            ],
            False,
            "RiskGuard execution failed: RiskGuard execution failed.",
            id="task-failed-without-message",
        ),
    ],
)
async def test_run_async_stream_event_variants(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    risk_check_args_factory,
    events: list[StreamResponse],
    expected_approved: bool,
    expected_reason: str,
) -> None:
    """Verify A2ARiskCheckTool handles message, artifact_update, status_update, and task stream events."""
    mock_alphabot_a2a[
        "mock_resolver_instance"
    ].get_agent_card.return_value = test_agent_card

    async def _stream(*_args, **_kwargs):
        for ev in events:
            yield ev

    mock_alphabot_a2a["mock_a2a_client"].send_message = _stream

    event = await risk_check_tool.run_async(
        args=risk_check_args_factory(include_risk_params=False),
        tool_context=tool_context,
    )

    resp = _extract_tool_response(event)
    assert resp["approved"] is expected_approved
    assert resp["reason"] == expected_reason


@pytest.mark.asyncio
async def test_run_async_handles_unexpected_exception(
    risk_check_tool: A2ARiskCheckTool,
    tool_context: ToolContext,
    mock_alphabot_a2a,
    test_agent_card: AgentCard,
    risk_check_args_factory,
) -> None:
    """Unexpected exceptions during A2A calls return an unapproved response with error detail."""
    mock_alphabot_a2a[
        "mock_resolver_instance"
    ].get_agent_card.return_value = test_agent_card
    mock_alphabot_a2a["mock_a2a_client"].send_message = lambda *args, **kwargs: (
        create_async_error_iterator(
            RuntimeError,
            "unexpected failure",
        )
    )

    event = await risk_check_tool.run_async(
        args=risk_check_args_factory(include_risk_params=False),
        tool_context=tool_context,
    )

    resp = _extract_tool_response(event)
    assert resp["approved"] is False
    assert "A2A Client Error: unexpected failure" in resp["reason"]
