"""The list of the tables and figures."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..processing._work import KINDS, Option, Step, Work

#: Families of statistics, in the order of a report.
GROUPS = ("Values", "Quality", "Operation", "Space", "Relations")

#: What the instruments measure, and how a figure names it.
VALUES = {
    "resistivity": "Apparent resistivity (ohm.m)",
    "resistance": "Resistance (ohm)",
    "phase": "Phase (mrad)",
    "chargeability": "Chargeability (mV/V)",
    "error": "Error (part of the value)",
    "phase_error": "Error of the phase (mrad)",
}


@dataclass(frozen=True)
class View(Step):
    """One table or figure. See :func:`view`."""

    makes: str = "table"
    panels: int = 1
    compares: bool = False
    when: Callable[[Work], bool] | None = None

    def fits(self, work: Work, before: Work | None = None) -> bool:
        """Say if the data have what this view shows.

        ``before`` is the data without any step, if they are known.
        """
        if self.compares and before is None:
            return False
        return super().fits(work) and (
            self.when is None or bool(self.when(work))
        )


VIEWS: dict[str, View] = {}


def view(
    name: str,
    title: str,
    *,
    group: str,
    makes: str,
    kinds: tuple[str, ...] = tuple(KINDS),
    options: tuple[Option, ...] = (),
    needs: tuple[str, ...] = (),
    panels: int = 1,
    compares: bool = False,
    when: Callable[[Work], bool] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Add a table or a figure to the list.

    A window of SBC shows this list, with its options, so a new view
    needs no code there. The function gets a
    :class:`~watex.processing._work.Work`, that it must not change,
    then for a figure the axes, then the options by name. The first
    paragraph of its docstring is what the person reads.

    Parameters
    ----------
    name, title : str
        Name in Python, such as ``"histogram"``, and text of the menu.
    group : str
        One of ``GROUPS``.
    makes : {"table", "figure"}
        The function returns a DataFrame, or draws on the axes.
    kinds, options, needs : tuple
        As in :func:`watex.processing._work.step`.
    panels : int, default=1
        For a figure, how many axes it needs, from left to right.
        The function gets a list if there are several.
    compares : bool, default=False
        The function also gets ``before``, the data without any step.
        Such a view is only there for a ``DataProcessor``.
    when : callable, optional
        Gets the data, and says if they have what the view needs, such
        as repeated measurements. Otherwise the menu leaves it out.
    """
    if group not in GROUPS or makes not in ("table", "figure"):
        raise ValueError(f"Wrong group or `makes` in {name!r}")

    def add(run: Callable[..., Any]) -> Callable[..., Any]:
        if name in VIEWS:
            raise ValueError(f"Two views are named {name!r}")
        first = (run.__doc__ or "").strip().split("\n\n")[0]
        tip = " ".join(first.split())
        VIEWS[name] = View(
            name,
            title,
            group,
            kinds,
            options,
            tip,
            run,
            needs,
            makes=makes,
            panels=panels,
            compares=compares,
            when=when,
        )
        return run

    return add


def value_names(work: Work) -> list[str]:
    """Return the measured columns of the data."""
    return [name for name in work.table if name in VALUES]
