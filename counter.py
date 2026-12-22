from __future__ import annotations

from collections import Counter
from types import TracebackType
from typing import ClassVar, Self


class OpCounter(Counter[str]):
    """Counter usable as a context manager: while active, FieldElement
    operations are tallied into it. Contexts can be nested."""

    # where ops go right now; the default catches ops outside any context
    _active: ClassVar[Counter[str]] = Counter()
    _stack: ClassVar[list[Counter[str]]] = []

    @classmethod
    def record(cls, op: str) -> None:
        """Count one operation in the active counter: "add" (additions and
        subtractions together) or "mul"."""
        cls._active[op] += 1

    def __enter__(self) -> Self:
        OpCounter._stack.append(OpCounter._active)
        OpCounter._active = self
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        OpCounter._active = OpCounter._stack.pop()
