from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Concatenate

from counter import OpCounter


class CountedRole:
    """Base class for protocol parties. While any method of a subclass is
    running, FieldElement ops are counted into that instance's own
    self.counter. Nested calls into another party (e.g. the verifier calling
    the prover) count toward whichever party's method is running."""

    _counter: OpCounter | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name, fn in list(vars(cls).items()):
            if callable(fn) and not name.startswith("__"):
                wrap = _discarded if getattr(fn, "_uncounted", False) else _counted
                setattr(cls, name, wrap(fn))

    @property
    def counter(self) -> OpCounter:
        if self._counter is None:
            self._counter = OpCounter()
        return self._counter


def _counted[S: CountedRole, **P, R](
    fn: Callable[Concatenate[S, P], R],
) -> Callable[Concatenate[S, P], R]:
    """Wrap a method so it runs inside its instance's counter."""

    @functools.wraps(fn)
    def wrapper(self: S, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.counter:
            return fn(self, *args, **kwargs)

    return wrapper


def uncounted[F: Callable[..., Any]](fn: F) -> F:
    """Mark a method whose field ops must NOT count toward its party, e.g. the
    prover's computation of C = AB, which the cost model excludes. The method's
    ops (including any calls it makes) go into a throwaway counter instead."""
    setattr(fn, "_uncounted", True)
    return fn


def _discarded[S: CountedRole, **P, R](
    fn: Callable[Concatenate[S, P], R],
) -> Callable[Concatenate[S, P], R]:
    """Wrap a method so its ops land in a fresh counter that is thrown away."""

    @functools.wraps(fn)
    def wrapper(self: S, *args: P.args, **kwargs: P.kwargs) -> R:
        with OpCounter():
            return fn(self, *args, **kwargs)

    return wrapper
