"""Follow a long calculation: bars, messages, and a history.

``fit`` opens a :class:`Tracker`. The functions that it calls find it
with :func:`current_tracker` and report what they do, so ``verbose``
does not have to go through all of them.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral, Real
from typing import Any, ClassVar, TypeVar

import pandas as pd

from ..compat.sklearn import check_params
from ..exceptions import NotFittedError, ValidationError
from .options import get_options

__all__ = [
    "Stage",
    "Tracked",
    "Tracker",
    "current_tracker",
    "listen",
    "tracked",
]

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")

BAR, STEPS, DEBUG = 1, 2, 3
_WIDTH = 20
# Seconds between two drawings of a bar, and between two lines when
# the output is a file, where a bar can not move.
_REDRAW, _SPARSE = 0.1, 10.0
# How Git Bash and MSYS2 name the pipe that is their terminal.
_MSYS = re.compile(r"\\(msys|cygwin)-[0-9a-f]+-pty\d+-(from|to)-")

_current: ContextVar[Tracker | None] = ContextVar(
    "watex_tracker", default=None
)
_listener: ContextVar[Callable[[dict[str, Any]], None] | None] = (
    ContextVar("watex_listener", default=None)
)


class Stage:
    """One part of a calculation, with steps or without.

    Get it from :meth:`Tracker.stage`, in a ``with`` block.
    """

    def __init__(
        self,
        tracker: Tracker,
        name: str,
        total: int | None,
        lines: bool,
    ) -> None:
        self.name, self.total = name, total
        self.count = 0
        self._tracker = tracker
        # Hundreds of short steps are a bar until the debug level.
        self._lines = tracker.level >= (STEPS if lines else DEBUG)
        self._begin = self._last = time.perf_counter()
        self._drawn = 0.0 if tracker.live else self._begin
        self._ending = ""

    def step(self, n: int = 1, **values: Any) -> None:
        """Say that ``n`` more steps are done.

        Parameters
        ----------
        n : int, default=1
        **values
            What to show and to keep, such as ``misfit=2.1``.
        """
        self.count += n
        now = time.perf_counter()
        tracker = self._tracker
        tracker.record(self, now - self._last, values)
        self._last = now
        if self._lines:
            if self.total is None and self.count == n:
                tracker.write(self.name)
            tracker.write(
                f"  {self._place():>7}{_join(values)}"
                f"   {_duration(now - self._begin)}"
            )
        elif tracker.level:
            self._draw(now, values)

    def end(self, message: str) -> None:
        """Say how the stage ended, such as ``"converged"``."""
        self._ending = message

    def debug(self, message: str) -> None:
        """Show a detail, with ``verbose=3`` only."""
        self._tracker.debug(message)

    def _place(self) -> str:
        if self.total is None:
            return str(self.count)
        return f"{self.count}/{self.total}"

    def _open(self) -> None:
        tracker = self._tracker
        if self._lines and self.total is not None:
            tracker.write(self.name)
        elif tracker.level and self.total is not None:
            self._draw(self._begin, {})

    def _draw(self, now: float, values: dict[str, Any]) -> None:
        tracker = self._tracker
        wait = _REDRAW if tracker.live else _SPARSE
        full = self.count == self.total
        if now - self._drawn < wait and not (full and tracker.live):
            return
        self._drawn = now
        # The first value is the main one, and a bar must stay short.
        values = dict(list(values.items())[:1])
        took = _duration(now - self._begin)
        head = f"{tracker.name}: {self.name}"
        tail = f"{self._place()}{_join(values)}   {took}"
        if not tracker.live:
            tracker.write(f"{self.name} {tail}")
            return
        bar = ""
        if self.total:
            done = min(_WIDTH, _WIDTH * self.count // self.total)
            bar = f"[{'#' * done}{'.' * (_WIDTH - done)}] "
        tracker.draw(f"{head} {bar}{tail}")

    def _close(self) -> None:
        now = time.perf_counter()
        tracker = self._tracker
        if self.total is None and not self.count:
            tracker.record(self, now - self._begin, {})
        tracker.clear()
        took = _duration(now - self._begin)
        if tracker.level < STEPS:
            return
        if self.total is None and not self.count:
            tracker.write(f"{self.name}: {took}")
        elif self._ending:
            tracker.write(f"  {self._ending}")
        elif not self._lines:
            tracker.write(f"{self.name}: {self._place()}, {took}")


class Tracker:
    """What one ``fit`` shows and remembers.

    Parameters
    ----------
    name : str
        Written before the messages.
    level : int, default=0
        0 for nothing, 1 for a bar and the result, 2 for each step
        and each decision, 3 for the details.
    depth : int, default=0
        1 for the ``fit`` inside another one, and so on.
    records : list, optional
        Where the history goes.
    owner : object, optional
        The object that is fitted.
    """

    def __init__(
        self,
        name: str = "",
        level: int = 0,
        *,
        depth: int = 0,
        records: list[dict[str, Any]] | None = None,
        owner: Any = None,
    ) -> None:
        self.name, self.level, self.depth = name, level, depth
        self.owner = owner
        self.live = bool(level) and _is_live(sys.stdout)
        self.stages: list[Stage] = []
        self._records = records
        self._shown = 0

    @contextmanager
    def stage(
        self,
        name: str,
        total: int | None = None,
        *,
        lines: bool = True,
    ) -> Iterator[Stage]:
        """Open a part of the calculation.

        Parameters
        ----------
        name : str
            Such as ``"inversion"``.
        total : int, optional
            Largest number of steps, for a bar.
        lines : bool, default=True
            Write one line for each step with ``verbose=2``. With
            False, for many short steps, only ``verbose=3`` does.

        Yields
        ------
        Stage
        """
        stage = Stage(self, name, total, lines)
        depth = len(self.stages)
        self.stages.append(stage)
        stage._open()
        # After an error the stage stays open, so that the message
        # can say where the calculation stopped.
        yield stage
        stage._close()
        del self.stages[depth:]

    def loop(
        self,
        items: Iterable[T],
        name: str,
        total: int | None = None,
        *,
        lines: bool = False,
    ) -> Iterator[T]:
        """Go through ``items`` and show a bar.

        Parameters
        ----------
        items : iterable
        name : str
            Name of the stage.
        total : int, optional
            Number of items, if ``len`` does not give it.
        lines : bool, default=False
            As in :meth:`stage`.
        """
        if total is None and hasattr(items, "__len__"):
            total = len(items)
        with self.stage(name, total, lines=lines) as stage:
            for item in items:
                yield item
                stage.step()

    def info(self, message: str) -> None:
        """Show a decision, from ``verbose=2``."""
        if self.level >= STEPS:
            self.write(message)

    def debug(self, message: str) -> None:
        """Show a detail, with ``verbose=3`` only."""
        if self.level >= DEBUG:
            self.write(f"  . {message}")

    def record(
        self, stage: Stage, seconds: float, values: dict[str, Any]
    ) -> None:
        """Keep one line of the history, and tell who listens."""
        line = {
            "stage": stage.name,
            "step": stage.count,
            "seconds": seconds,
            **values,
        }
        if self._records is not None:
            self._records.append(line)
        listener = _listener.get()
        if listener is not None:
            listener({**line, "total": stage.total})

    def write(self, text: str) -> None:
        """Write one line, without mixing it with a bar."""
        self.clear()
        print(f"{'  ' * self.depth}{self.name}: {text}", flush=True)

    def draw(self, text: str) -> None:
        """Replace the bar."""
        text = "  " * self.depth + text
        # A line that is too long would leave its start behind.
        text = text[: shutil.get_terminal_size().columns - 1]
        blank = " " * (self._shown - len(text))
        print(f"\r{text}{blank}", end="", flush=True)
        self._shown = len(text)

    def clear(self) -> None:
        """Remove the bar."""
        if self._shown:
            print(f"\r{' ' * self._shown}\r", end="", flush=True)
            self._shown = 0


def current_tracker() -> Tracker:
    """Return the tracker of the ``fit`` that is running.

    Outside of a ``fit``, it is one that shows and keeps nothing, so
    the code does not have to test it.

    Returns
    -------
    Tracker

    Examples
    --------
    >>> from watex.api import current_tracker
    >>> with current_tracker().stage("search", total=2) as stage:
    ...     for misfit in (3.0, 1.0):
    ...         stage.step(misfit=misfit)
    """
    return _current.get() or Tracker()


@contextmanager
def listen(
    callback: Callable[[dict[str, Any]], None],
) -> Iterator[None]:
    """Call a function at each step, for an application with windows.

    An error raised by the function stops the calculation, which is
    how a "Stop" button works.

    Parameters
    ----------
    callback : callable
        It gets a dict: the ``stage``, its ``step``, the ``total``
        number of steps or None, the ``seconds``, and values such as
        ``misfit``.

    Examples
    --------
    >>> import watex as wx
    >>> from watex.api import listen
    >>> sounding = wx.datasets.load_boundiali()
    >>> steps = []
    >>> with listen(steps.append):
    ...     ves = wx.VerticalSounding().fit(sounding)
    >>> len(steps) == len(ves.fit_history_)
    True
    """
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)


def tracked(method: F) -> F:
    """Open a tracker while a method runs, as ``verbose`` says.

    :class:`Tracked` does it for ``fit``. Put it on another long
    method, such as ``explore``.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with _follow(self, method.__name__):
            if method.__name__ == "fit":
                rules = type(self)._parameter_constraints
                check_params(
                    rules, {n: getattr(self, n) for n in rules}
                )
            return method(self, *args, **kwargs)

    wrapper._is_tracked = True  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


class Tracked:
    """Give ``verbose`` and ``fit_history_`` to an estimator.

    A subclass only needs an option ``verbose``. Its ``fit`` is
    followed without any other change. The ``fit`` also starts with
    a check of the options, by the rules that the subclass writes in
    ``_parameter_constraints`` (see :mod:`watex.compat.sklearn`).
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        fit = vars(cls).get("fit")
        if callable(fit) and not hasattr(fit, "_is_tracked"):
            cls.fit = tracked(fit)

    @property
    def fit_history_(self) -> pd.DataFrame:
        """Steps of the calculation, kept with any ``verbose``.

        One row for each step: its ``stage``, its number, its
        ``seconds``, and values such as ``misfit``. After an error, it
        holds what was done before.
        """
        records = vars(self).get("_fit_history")
        if records is None:
            raise NotFittedError(
                "`fit_history_` is available after `fit`. Call `fit` "
                f"on this {type(self).__name__} first."
            )
        return pd.DataFrame(
            records,
            columns=None if records else ["stage", "step", "seconds"],
        )


def check_verbose(value: Any) -> int:
    """Return the level, from 0 to 3."""
    if isinstance(value, Integral) and value >= 0:
        return min(int(value), DEBUG)
    raise ValidationError(
        "`verbose` must be 0 (silent), 1 (progress bar), 2 (each "
        f"step), 3 (details), or None. Got {value!r}."
    )


@contextmanager
def _follow(owner: Any, method: str) -> Iterator[None]:
    parent = _current.get()
    if parent is not None and parent.owner is owner:
        # A method of the same object: one tracker is enough.
        yield
        return
    level = getattr(owner, "verbose", None)
    if level is None:
        level = (
            get_options()["verbose"]
            if parent is None
            # A long calculation inside another keeps its bar.
            else max(parent.level - 1, min(parent.level, BAR))
        )
    if method == "fit" or "_fit_history" not in vars(owner):
        owner._fit_history = []
    name = type(owner).__name__
    tracker = Tracker(
        name if method == "fit" else f"{name}.{method}",
        check_verbose(level),
        depth=0 if parent is None else parent.depth + 1,
        records=owner._fit_history,
        owner=owner,
    )
    if parent is not None:
        parent.clear()
    begin = time.perf_counter()
    token = _current.set(tracker)
    try:
        yield
    except BaseException as error:
        if tracker.level:
            _say_where(tracker, error, begin)
        raise
    finally:
        _current.reset(token)
    tracker.clear()
    if method == "fit":
        for note in getattr(owner, "fit_log_", []):
            tracker.info(f"note: {note}")
    # Inside a loop, one line for each object would hide the rest.
    if tracker.level >= STEPS or (tracker.level and not tracker.depth):
        found = _headline(owner) if method == "fit" else ""
        took = _duration(time.perf_counter() - begin)
        tracker.write(f"done in {took}{found}")


def _say_where(
    tracker: Tracker, error: BaseException, begin: float
) -> None:
    place = ""
    if tracker.stages:
        stage = tracker.stages[-1]
        place = f" in {stage.name!r}"
        if stage.count:
            place += f", {stage._place()} done"
    took = _duration(time.perf_counter() - begin)
    tracker.write(
        f"stopped after {took} by {type(error).__name__}{place}"
    )


def _headline(owner: Any) -> str:
    """Return the main results in one line."""
    shown = {}
    # The results of a pipeline are those of its method.
    owner = vars(owner).get("method_", owner)
    units = getattr(owner, "_results", {})
    for name, unit in units.items():
        value = getattr(owner, f"{name}_", None)
        if isinstance(value, (str, Real)):
            shown[name] = f"{_number(value)} {unit}".strip()
    # How good the result is comes first.
    names = sorted(shown, key=lambda name: name != "misfit")[:4]
    if not names:
        return ""
    return ": " + ", ".join(f"{n} {shown[n]}" for n in names)


def _number(value: Any) -> str:
    if isinstance(value, Integral) or not isinstance(value, Real):
        return str(value)
    return f"{value:.3g}"


def _join(values: dict[str, Any]) -> str:
    return "".join(f"   {k} {_number(v)}" for k, v in values.items())


def _duration(seconds: float) -> str:
    if seconds < 59.95:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {seconds} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min"


def _is_live(stream: Any) -> bool:
    """Tell if a line can be drawn again: a terminal, a notebook."""
    try:
        if stream.isatty():
            return True
        if type(stream).__module__.startswith("ipykernel"):
            return True
        # For Python on Windows, the terminal of Git Bash is a pipe.
        return os.name == "nt" and bool(
            _MSYS.search(_pipe_name(stream.fileno()))
        )
    except (AttributeError, OSError, ValueError):
        return False


def _pipe_name(descriptor: int) -> str:
    """Return the name of a pipe on Windows."""
    import ctypes
    import msvcrt

    class Name(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("text", ctypes.c_wchar * 260),
        ]

    name = Name()
    ask = ctypes.windll.kernel32.GetFileInformationByHandleEx
    ask.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    handle = msvcrt.get_osfhandle(descriptor)
    # 2 asks for the name.
    if not ask(handle, 2, ctypes.byref(name), ctypes.sizeof(name)):
        return ""
    return name.text[: name.size // 2]
