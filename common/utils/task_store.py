"""Bounded in-memory A2A TaskStore to prevent unbounded memory growth."""

import asyncio
from collections import OrderedDict

from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import Task

DEFAULT_MAX_TASKS = 1000


class BoundedInMemoryTaskStore(InMemoryTaskStore):
    """InMemoryTaskStore with least-recently-saved eviction once max_tasks is exceeded."""

    def __init__(self, max_tasks: int = DEFAULT_MAX_TASKS, **kwargs) -> None:
        """Initialize the BoundedInMemoryTaskStore.

        Args:
            max_tasks: Maximum number of tasks retained in memory.
            **kwargs: Forwarded to InMemoryTaskStore.

        """
        if max_tasks <= 0:
            msg = "max_tasks must be positive."
            raise ValueError(msg)
        super().__init__(**kwargs)
        self._max_tasks = max_tasks
        self._task_order: OrderedDict[str, None] = OrderedDict()
        self._eviction_lock = asyncio.Lock()

    async def save(self, task: Task, context: ServerCallContext) -> None:
        """Save a task and evict the oldest task if capacity is exceeded."""
        async with self._eviction_lock:
            await super().save(task, context)
            self._task_order[task.id] = None
            self._task_order.move_to_end(task.id)
            while len(self._task_order) > self._max_tasks:
                oldest_id, _ = self._task_order.popitem(last=False)
                await super().delete(oldest_id, context)

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        """Delete a task from both the backing store and eviction tracker."""
        async with self._eviction_lock:
            self._task_order.pop(task_id, None)
            await super().delete(task_id, context)
