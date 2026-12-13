"""Global fixtures for all tests."""

import os

# Disable legacy A2A OpenTelemetry instrumentation before importing a2a-sdk.
os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio
from a2a.server.events import EventQueue
from a2a.types.a2a_pb2 import AgentCard
from google.adk.agents import BaseAgent  # Import BaseAgent for type hinting
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.sessions import InMemorySessionService, Session
from google.genai import types as genai_types

from common.models import PortfolioState, TradeProposal


class RecordingEventQueue(EventQueue):
    """Minimal EventQueue test double replacing deprecated EventQueueLegacy."""

    def __init__(self) -> None:
        self.events: list[Any] = []
        self._closed = False

    async def enqueue_event(self, event: Any) -> None:
        self.events.append(event)

    async def close(self) -> None:
        self._closed = True

    def is_closed(self) -> bool:
        return self._closed


@pytest.fixture
def event_queue() -> RecordingEventQueue:
    """Provide a new RecordingEventQueue instance for each test."""
    return RecordingEventQueue()


@pytest.fixture
def test_agent_card() -> AgentCard:
    """Fixture to create a valid AgentCard for testing."""
    from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill

    return AgentCard(
        name="Test Agent",
        description="A test agent.",
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        skills=[
            AgentSkill(
                id="test_skill",
                name="Test Skill",
                description="A test skill.",
                examples=["Test example"],
                tags=["trading", "test"],
            ),
        ],
        default_input_modes=["data"],
        default_output_modes=["data"],
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                protocol_version="1.0",
                url="http://127.0.0.1:8080",
            ),
        ],
    )


@pytest_asyncio.fixture
async def adk_session() -> Session:
    """Provide a reusable, awaited session instance for tests."""
    return await InMemorySessionService().create_session(
        app_name="test_app",
        user_id="test_user",
    )


@pytest.fixture
def adk_ctx(
    adk_session: Session,
    agent: BaseAgent | None = None,
) -> InvocationContext:  # Use Optional
    """Provide a base InvocationContext."""
    # If no agent is provided, use a MagicMock to satisfy the BaseAgent type hint
    if agent is None:
        agent = MagicMock(spec=BaseAgent)
        agent.name = "MockAgent"  # Assign a name to the mock agent

    return InvocationContext(
        agent=agent,
        session_service=InMemorySessionService(),
        invocation_id="test_invocation",
        session=adk_session,
    )


@pytest.fixture
def base_portfolio_state() -> PortfolioState:
    """Provide a default portfolio state, shared across all tests."""
    return PortfolioState(cash=100000.0, shares=100, total_value=110000.0)


@pytest.fixture
def base_trade_proposal() -> TradeProposal:
    """Provide a default 'BUY' trade proposal, shared across all tests."""
    return TradeProposal(
        action="BUY",
        ticker="TECH",
        quantity=50,
        price=100.0,
    )


@pytest.fixture
def mock_runner_factory():
    """Create a mock Runner for a specific agent."""

    def _factory(agent_module_path: str):
        with patch(f"{agent_module_path}.Runner") as mock:
            mock_runner_instance = mock.return_value
            # Set the app_name on the mock_runner_instance
            mock_runner_instance.app_name = "test_app"
            mock_runner_instance.session_service = InMemorySessionService()
            return mock_runner_instance

    return _factory


@pytest.fixture
def adk_mock_alphabot_generator():
    """Mock the async generator for the AlphaBot agent.

    This fixture yields ADK `Event` objects, simulating the behavior of the
    ADK Runner, which wraps raw genai types.
    """

    async def _generator(final_state_delta, final_reason):
        # Ensure the trade_proposal in the delta is a complete object
        if "approved_trade" in final_state_delta:
            trade = final_state_delta["approved_trade"]
            if "ticker" not in trade:
                trade["ticker"] = "TEST"
            if "price" not in trade:
                trade["price"] = 100.0
        if "rejected_trade_proposal" in final_state_delta:
            trade = final_state_delta["rejected_trade_proposal"]
            if "ticker" not in trade:
                trade["ticker"] = "TEST"
            if "price" not in trade:
                trade["price"] = 100.0

        # Yield an event with the state delta
        yield Event(
            author="test_author",
            actions=EventActions(state_delta=final_state_delta),
        )
        # Yield a final event with the reason text
        yield Event(
            author="test_author",
            content=genai_types.Content(parts=[genai_types.Part(text=final_reason)]),
            turn_complete=True,
        )

    return _generator


@pytest.fixture
def adk_mock_riskguard_generator():
    """Mock the async generator for the RiskGuard agent.

    This fixture yields a single ADK `Event` containing a function response,
    simulating the behavior of the ADK Runner for a tool-like agent.
    """

    async def _generator(result_name, result_data):
        yield Event(
            author="test_author",
            content=genai_types.Content(
                parts=[
                    genai_types.Part(
                        function_response=genai_types.FunctionResponse(
                            name=result_name,
                            response=result_data,
                        ),
                    ),
                ],
            ),
            turn_complete=True,
        )

    return _generator


@pytest.fixture
def mock_a2a_routes():
    """Patch shared A2A route factories with empty route lists for lifespan tests."""
    with (
        patch("common.utils.a2a_app.create_agent_card_routes", return_value=[]),
        patch("common.utils.a2a_app.create_jsonrpc_routes", return_value=[]),
        patch("common.utils.a2a_app.create_rest_routes", return_value=[]),
    ):
        yield


@pytest.fixture
def mock_a2a_send_message_generator():
    """Create a mock async generator for a2a_client.send_message.

    This fixture provides a function that can be used to configure an AsyncMock's
    send_message method to work properly with 'async for' loops.
    """

    def _create_mock_send_message(*yield_values):
        """Create a mock send_message function that yields the provided values.

        Args:
            *yield_values: Values to yield from the generator

        Returns:
            An async function that can be used as a mock for send_message

        """

        async def mock_send_message_generator(*args, **kwargs):
            from a2a.types.a2a_pb2 import (
                Message,
                StreamResponse,
                Task,
                TaskArtifactUpdateEvent,
                TaskStatusUpdateEvent,
            )

            for value in yield_values:
                if isinstance(value, Message):
                    yield StreamResponse(message=value)
                elif isinstance(value, Task):
                    yield StreamResponse(task=value)
                elif isinstance(value, TaskStatusUpdateEvent):
                    yield StreamResponse(status_update=value)
                elif isinstance(value, TaskArtifactUpdateEvent):
                    yield StreamResponse(artifact_update=value)
                else:
                    yield value

        return mock_send_message_generator

    return _create_mock_send_message


def create_async_error_iterator(exception_class, *args, **kwargs) -> Any:
    """Create an async iterator that raises an exception on the first call to __anext__.

    Args:
        exception_class: The exception class to raise
        *args: Positional arguments to pass to the exception constructor
        **kwargs: Keyword arguments to pass to the exception constructor

    Returns:
        An async iterator that raises the specified exception on first __anext__ call

    """

    class MockSendMessageErrorIterator:
        def __init__(self, exception) -> None:
            self.exception = exception

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise self.exception

    return MockSendMessageErrorIterator(exception_class(*args, **kwargs))


@pytest.fixture
def mock_alphabot_a2a():
    """Mock and patch A2A SDK components used by AlphaBot (a2a_risk_tool)."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from a2a.types import AgentCard, AgentInterface

    with (
        patch("alphabot.a2a_risk_tool.A2ACardResolver") as mock_resolver_class,
        patch("alphabot.a2a_risk_tool.ClientFactory") as mock_factory_class,
    ):
        mock_resolver_instance = mock_resolver_class.return_value
        mock_agent_card = AgentCard(
            name="MockRiskGuard",
            description="A mock RiskGuard agent card",
            version="1.0",
            supported_interfaces=[
                AgentInterface(
                    protocol_binding="JSONRPC",
                    protocol_version="1.0",
                    url="http://mock-riskguard.com",
                ),
            ],
        )
        mock_resolver_instance.get_agent_card = AsyncMock(
            return_value=mock_agent_card,
        )

        mock_factory_instance = mock_factory_class.return_value
        mock_a2a_client = AsyncMock()
        mock_factory_instance.create.return_value = mock_a2a_client

        mock_factory_instance._config = MagicMock()
        mock_factory_instance._config.httpx_client = AsyncMock()

        yield {
            "mock_resolver_class": mock_resolver_class,
            "mock_factory_class": mock_factory_class,
            "mock_resolver_instance": mock_resolver_instance,
            "mock_factory_instance": mock_factory_instance,
            "mock_a2a_client": mock_a2a_client,
            "mock_agent_card": mock_agent_card,
        }


@pytest.fixture
def mock_simulator_a2a():
    """Mock and patch A2A SDK components used by the Simulator (simulator.main)."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from a2a.types import AgentCard, AgentInterface

    with (
        patch("simulator.main.A2ACardResolver") as mock_resolver_class,
        patch("simulator.main.ClientFactory") as mock_factory_class,
    ):
        mock_resolver_instance = mock_resolver_class.return_value
        mock_agent_card = AgentCard(
            name="MockRiskGuard",
            description="A mock RiskGuard agent card",
            version="1.0",
            supported_interfaces=[
                AgentInterface(
                    protocol_binding="JSONRPC",
                    protocol_version="1.0",
                    url="http://mock-riskguard.com",
                ),
            ],
        )
        mock_resolver_instance.get_agent_card = AsyncMock(
            return_value=mock_agent_card,
        )

        mock_factory_instance = mock_factory_class.return_value
        mock_a2a_client = AsyncMock()
        mock_factory_instance.create.return_value = mock_a2a_client

        mock_factory_instance._config = MagicMock()
        mock_factory_instance._config.httpx_client = AsyncMock()

        yield {
            "mock_resolver_class": mock_resolver_class,
            "mock_factory_class": mock_factory_class,
            "mock_resolver_instance": mock_resolver_instance,
            "mock_factory_instance": mock_factory_instance,
            "mock_a2a_client": mock_a2a_client,
            "mock_agent_card": mock_agent_card,
        }


async def get_executor_results(event_queue: RecordingEventQueue):
    from a2a.types import TaskState
    from a2a.types.a2a_pb2 import TaskArtifactUpdateEvent, TaskStatusUpdateEvent

    events = list(event_queue.events)
    artifact_ev = next(
        (
            e
            for e in events
            if isinstance(e, TaskArtifactUpdateEvent) and e.artifact.name == "response"
        ),
        None,
    )
    if artifact_ev:
        return artifact_ev, events
    status_ev = next(
        (
            e
            for e in events
            if isinstance(e, TaskStatusUpdateEvent)
            and e.status.state
            in {
                TaskState.TASK_STATE_COMPLETED,
                TaskState.TASK_STATE_FAILED,
                TaskState.TASK_STATE_REJECTED,
            }
        ),
        None,
    )
    return status_ev, events
