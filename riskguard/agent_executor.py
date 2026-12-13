"""Agent Executor for the RiskGuard agent."""

import json
import logging
import uuid
from typing import Any

from a2a.helpers import get_data_parts, new_data_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks.task_updater import TaskUpdater
from a2a.types import Part, Task, TaskState, TaskStatus
from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types

from .agent import root_agent as riskguard_adk_agent

logger = logging.getLogger(__name__)


class RiskGuardAgentExecutor(AgentExecutor):
    """Executes the RiskGuard ADK agent logic in response to A2A requests."""

    def __init__(self) -> None:
        """Initialize the RiskGuardAgentExecutor."""
        self._adk_agent = riskguard_adk_agent
        self._adk_runner = Runner(
            app_name="riskguard_adk_runner",
            agent=self._adk_agent,
            session_service=InMemorySessionService(),
            auto_create_session=True,
        )
        logger.info("RiskGuardAgentExecutor initialized with ADK Runner.")

    async def close(self) -> None:
        """Close ADK runner resources on shutdown."""
        await self._adk_runner.close()
        logger.info("RiskGuardAgentExecutor closed.")

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Receive a trade proposal and run it through the ADK agent.

        The result is immediately returned in a single Message event.
        """
        if not context.context_id:
            msg = "Context ID is missing, cannot execute."
            raise ValueError(msg)

        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id or "",
            context_id=context.context_id,
        )
        try:
            # Enqueue the initial Task object to start task mode
            await event_queue.enqueue_event(
                Task(
                    id=context.task_id or "",
                    context_id=context.context_id or "",
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[context.message] if context.message else [],
                ),
            )

            # Set task state to WORKING
            await updater.start_work(
                message=updater.new_agent_message(
                    parts=[Part(text="Checking trade risk...")],
                ),
            )

            agent_input_data = None
            if context.message and context.message.parts:
                data_parts = get_data_parts(context.message.parts)
                if data_parts:
                    agent_input_data = data_parts[0]

            if (
                not agent_input_data
                or "trade_proposal" not in agent_input_data
                or "portfolio_state" not in agent_input_data
            ):
                msg = "Missing 'trade_proposal' or 'portfolio_state' in data payload"
                raise ValueError(
                    msg,
                )

            agent_input_json = json.dumps(agent_input_data)
            adk_content = genai_types.Content(
                parts=[genai_types.Part(text=agent_input_json)],
            )

            # Use a unique ephemeral ADK session per request (RiskGuard is stateless);
            # Runner(auto_create_session=True) creates it on demand, and finally deletes it.
            session_id_for_adk = f"{context.context_id}:{context.task_id or 'ephemeral'}:{uuid.uuid4().hex}"
            logger.info(
                f"Task {context.task_id}: Running ADK with ephemeral session_id: '{session_id_for_adk}'",
            )

            # Core ADK logic execution
            risk_result_dict: dict[str, Any] = {
                "approved": False,
                "reason": "Agent did not produce a result.",
            }
            try:
                async for event in self._adk_runner.run_async(
                    user_id="a2a_user",
                    session_id=session_id_for_adk,
                    new_message=adk_content,
                ):
                    if event.content and event.content.parts:
                        first_part = event.content.parts[0]
                        if (
                            hasattr(first_part, "function_response")
                            and first_part.function_response
                            and first_part.function_response.name == "risk_check_result"
                        ):
                            response_data = first_part.function_response.response
                            if isinstance(response_data, dict):
                                risk_result_dict = response_data
                                break
            finally:
                # RiskGuard is stateless per request; delete the ephemeral ADK session
                # so InMemorySessionService does not grow unboundedly.
                try:
                    await self._adk_runner.session_service.delete_session(
                        app_name=self._adk_runner.app_name,
                        user_id="a2a_user",
                        session_id=session_id_for_adk,
                    )
                except Exception:
                    logger.warning(
                        f"Task {context.task_id}: Failed to clean up ADK session '{session_id_for_adk}'.",
                    )

            # Save the result as artifact
            await updater.add_artifact(
                parts=[new_data_part(risk_result_dict)],
                name="response",
                last_chunk=True,
            )

            # Mark task as COMPLETED
            await updater.complete()

        except Exception as e:
            from pydantic import ValidationError

            logger.exception("Error during RiskGuard execution")
            if isinstance(e, ValidationError):
                error_text = "Input validation failed."
            elif isinstance(
                e,
                (
                    ValueError,
                    ConnectionError,
                    RuntimeError,
                    AttributeError,
                ),
            ):
                error_text = str(e)
            else:
                error_text = "An unexpected server error occurred."
            # Create an error message to send back
            try:
                error_msg = updater.new_agent_message(parts=[Part(text=error_text)])
                await updater.failed(message=error_msg)
            except Exception:
                logger.exception("Failed to publish failure update")

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel the agent execution."""
        # This synchronous agent has nothing to cancel.
        logger.warning("Cancel called on synchronous RiskGuard agent; nothing to do.")
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id or "",
            context_id=context.context_id or "",
        )
        await updater.cancel()
