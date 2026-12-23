"""Package options, such as the number of digits shown."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ..exceptions import ValidationError

__all__ = ["get_options", "option_context", "set_options"]

_DEFAULTS: dict[str, Any] = {
    "precision": 4,
    "verbose": 0,
    "section_colors": "res2dinv",
    "ruler_gap": 5.0,
}

_CHECKS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "precision": (
        lambda v: (
            isinstance(v, int)
            and not isinstance(v, bool)
            and 1 <= v <= 15
        ),
        "an integer from 1 to 15",
    ),
    "verbose": (
        lambda v: isinstance(v, int) and v >= 0,
        "0, 1, 2 or 3 (True is 1)",
    ),
    "section_colors": (
        lambda v: isinstance(v, str) and bool(v),
        "'res2dinv' or the name of a Matplotlib colormap",
    ),
    "ruler_gap": (
        lambda v: (
            isinstance(v, int | float)
            and not isinstance(v, bool)
            and 0 <= v <= 72
        ),
        "a number of points from 0 to 72",
    ),
}

# Session values are seen by all threads, block values only by their
# own.
_session: dict[str, Any] = dict(_DEFAULTS)
_block: ContextVar[dict[str, Any] | None] = ContextVar(
    "watex_options", default=None
)


def get_options() -> dict[str, Any]:
    """Return a copy of the current options."""
    return {**_session, **(_block.get() or {})}


def _check(options: dict[str, Any]) -> None:
    for name, value in options.items():
        if name not in _CHECKS:
            raise ValidationError(
                f"Unknown option {name!r}. Options are: "
                f"{', '.join(_DEFAULTS)}."
            )
        valid, expected = _CHECKS[name]
        if not valid(value):
            raise ValidationError(
                f"Option {name!r} must be {expected}, got {value!r}."
            )


def _apply_logging() -> None:
    level = get_options()["verbose"]
    logging.getLogger("watex").setLevel(
        logging.INFO if level else logging.WARNING
    )


def set_options(**options: Any) -> None:
    """Change options for the rest of the session.

    Parameters
    ----------
    precision : int
        Significant digits shown in summaries. Stored values are not
        rounded.
    verbose : int
        What every ``fit`` shows, if its own ``verbose`` is None: 0
        for nothing, 1 for a progress bar and the result, 2 for each
        step and each decision, 3 for the details. From 1, the
        decisions also go to ``logging``.
    section_colors : str
        Colors of the sections: ``"res2dinv"``, or a colormap of
        Matplotlib such as ``"jet"``. With ``"jet_r"``, the low
        values are red.
    ruler_gap : float
        Space between the line of distances and the section under it,
        in points (72 points are one inch). The line follows the hills.
        With 0, it lies on the ground surface.

    Examples
    --------
    >>> import watex as wx
    >>> wx.set_options(precision=3)
    >>> wx.get_options()["precision"]
    3
    >>> wx.set_options(precision=4)
    """
    _check(options)
    _session.update(options)
    _apply_logging()


@contextmanager
def option_context(**options: Any) -> Iterator[None]:
    """Change options inside a ``with`` block only."""
    _check(options)
    token = _block.set({**(_block.get() or {}), **options})
    _apply_logging()
    try:
        yield
    finally:
        _block.reset(token)
        _apply_logging()
