"""Tests for BoundedInMemoryTaskStore."""

import asyncio

import pytest
from a2a.server.context import ServerCallContext
from a2a.types import Task, TaskState, TaskStatus

from common.utils.task_store import BoundedInMemoryTaskStore


@pytest.fixture
def bounded_store() -> BoundedInMemoryTaskStore:
    """Provide a BoundedInMemoryTaskStore with capacity 2."""
    return BoundedInMemoryTaskStore(max_tasks=2)


@pytest.fixture
def call_context() -> ServerCallContext:
    """Provide a default A2A ServerCallContext."""
    return ServerCallContext()


def _make_task(task_id: str) -> Task:
    return Task(
        id=task_id,
        context_id=f"ctx-{task_id}",
        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED),
    )


@pytest.mark.parametrize("max_tasks", [0, -1])
def test_bounded_task_store_rejects_non_positive_max_tasks(max_tasks: int) -> None:
    """max_tasks must be > 0."""
    with pytest.raises(ValueError, match="max_tasks must be positive"):
        BoundedInMemoryTaskStore(max_tasks=max_tasks)


@pytest.mark.asyncio
async def test_bounded_task_store_evicts_oldest_task(
    bounded_store: BoundedInMemoryTaskStore,
    call_context: ServerCallContext,
) -> None:
    """Saving beyond max_tasks evicts the least-recently-saved task."""
    await bounded_store.save(_make_task("t1"), call_context)
    await bounded_store.save(_make_task("t2"), call_context)
    # Re-saving t1 refreshes its recency so t2 becomes oldest
    await bounded_store.save(_make_task("t1"), call_context)
    await bounded_store.save(_make_task("t3"), call_context)

    assert await bounded_store.get("t1", call_context) is not None
    assert await bounded_store.get("t2", call_context) is None
    assert await bounded_store.get("t3", call_context) is not None


@pytest.mark.asyncio
async def test_bounded_task_store_delete_removes_from_tracker(
    bounded_store: BoundedInMemoryTaskStore,
    call_context: ServerCallContext,
) -> None:
    """Explicit delete removes the task and frees capacity."""
    await bounded_store.save(_make_task("t1"), call_context)
    await bounded_store.save(_make_task("t2"), call_context)
    await bounded_store.delete("t1", call_context)
    await bounded_store.save(_make_task("t3"), call_context)

    assert await bounded_store.get("t1", call_context) is None
    assert await bounded_store.get("t2", call_context) is not None
    assert await bounded_store.get("t3", call_context) is not None


@pytest.mark.asyncio
async def test_bounded_task_store_delete_missing_id_is_noop(
    bounded_store: BoundedInMemoryTaskStore,
    call_context: ServerCallContext,
) -> None:
    """Deleting a non-existent task ID succeeds without corrupting existing tasks."""
    await bounded_store.save(_make_task("t1"), call_context)
    await bounded_store.delete("nonexistent", call_context)

    assert await bounded_store.get("t1", call_context) is not None
    assert len(bounded_store._task_order) == 1


@pytest.mark.asyncio
async def test_bounded_task_store_concurrent_saves_respect_max_tasks(
    call_context: ServerCallContext,
) -> None:
    """Concurrent saves stay strictly bounded at max_tasks."""
    max_tasks = 5
    store = BoundedInMemoryTaskStore(max_tasks=max_tasks)
    await asyncio.gather(
        *(store.save(_make_task(f"t-{i}"), call_context) for i in range(25)),
    )

    assert len(store._task_order) == max_tasks
    present = [
        i for i in range(25) if await store.get(f"t-{i}", call_context) is not None
    ]
    assert len(present) == max_tasks
