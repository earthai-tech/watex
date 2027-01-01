from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..base import BaseSurveyModel
from ..decorators import with_docs
from ..exceptions import ValidationError

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@register(
    "treatment.water_shares",
    summary="Where each cubic metre of a pumped water goes",
    status="stable",
    assumptions=(
        "No water is stored from one row to the next. What nobody "
        "uses goes back to nature with the wastes."
    ),
)
@with_docs(SHARED_DOCS)
class WaterShares(BaseSurveyModel):
    """Share a pumped water between its uses, and close the balance.

    Each use asks for some water, and its treatment loses a part of
    what enters. The first use of the list is served first. What stays
    is released, with the wastes of the treatments.

    Parameters
    ----------
    uses : dict
        Water that each use asks for, the most important first, in the
        unit of the flow: ``{"drinking": 50, "irrigation": 100}``.
    recovery : dict, optional
        Part of the water that the treatment of a use keeps, from 0 to
        1: ``{"drinking": 0.7}``. It is 1 for the others.
        :attr:`TreatmentTrain.recovery_` gives it.
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each flow: the ``flow`` that arrives, the water
        delivered to each use, the ``waste`` of the treatments and the
        ``released`` rest. They add up to the flow.
    shares_ : DataFrame
        One row for each use: what it ``asks``, its mean ``gets``, and
        ``served``, the part of the rows with all that it asks.
    released_ : float
        Mean flow to release, wastes included.
    waste_ : float
        Mean flow of the wastes.

    Notes
    -----
    Use the lowest flows of the year, not the mean, to promise water
    to a village.

    Examples
    --------
    >>> import watex as wx
    >>> uses = {"drinking": 50, "irrigation": 100}
    >>> shares = wx.WaterShares(uses, recovery={"drinking": 0.5})
    >>> shares = shares.fit([700, 180])
    >>> print(shares.table_.to_string())
        flow  drinking  irrigation  waste  released
    0  700.0      50.0       100.0   50.0     500.0
    1  180.0      50.0        80.0   50.0       0.0
    """

    _kind = "Shares of the water"
    _results = {"released": "", "waste": ""}
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "uses": [Mapping],
        "recovery": [Mapping, None],
    }

    def __init__(
        self,
        uses: Mapping[str, float],
        *,
        recovery: Mapping[str, float] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.uses = uses
        self.recovery = recovery
        self.verbose = verbose

    def fit(self, flow: Any) -> WaterShares:
        """Share each flow.

        Parameters
        ----------
        flow : float, array-like or DataFrame
            Water that arrives. A DataFrame has a column ``flow``,
            and ``date`` if you have it.

        Returns
        -------
        WaterShares
            The fitted object.
        """
        kept = self._read()
        date = None
        if isinstance(flow, pd.DataFrame):
            if "flow" not in flow:
                raise ValidationError(
                    "The table has no column `flow`."
                )
            date, flow = flow.get("date"), flow["flow"]
        flow = np.atleast_1d(np.asarray(flow, dtype=float))
        if not len(flow) or not (flow >= 0).all():
            raise ValidationError(
                "The flows must be numbers from 0 up, without a gap."
            )
        table = pd.DataFrame({"flow": flow})
        if date is not None:
            table.insert(0, "date", np.asarray(date))
        left, waste = flow.copy(), np.zeros(len(flow))
        log, rows = [], []
        for name, asks in self.uses.items():
            takes = np.minimum(left, asks / kept[name])
            gets = takes * kept[name]
            table[name] = gets
            waste += takes - gets
            left = left - takes
            served = float((gets >= asks * (1 - 1e-9)).mean())
            rows.append(
                {
                    "use": name,
                    "asks": float(asks),
                    "gets": float(gets.mean()),
                    "served": served,
                }
            )
            if served < 1:
                log.append(
                    f"{name!r} gets all its water in "
                    f"{100 * served:.0f} percent of the rows."
                )
        table["waste"] = waste
        table["released"] = left
        self.table_ = table
        self.shares_ = pd.DataFrame(rows)
        self.waste_ = float(waste.mean())
        self.released_ = float((waste + left).mean())
        return self._finish(log)

    def quality(
        self,
        raw: Mapping[str, float],
        treated: Mapping[str, Mapping[str, float]] | None = None,
    ) -> pd.DataFrame:
        """Return what the released water contains.

        The treatments of the uses take substances out of their water.
        They leave in the wastes, so the released water has more of
        them than the raw water.

        Parameters
        ----------
        raw : dict
            Concentrations of the raw water (mg/L):
            ``{"arsenic": 0.06}``.
        treated : dict, optional
            Concentrations of the water of each use:
            ``{"drinking": {"arsenic": 0.005}}``. A use that is not
            named has the raw water.

        Returns
        -------
        DataFrame
            One row for each substance: ``raw``, ``released``, and
            ``ratio``, one over the other. They are means over all the
            rows, weighted by the flow.

        Notes
        -----
        It supposes that the sludge goes with the released water. If
        the sludge is stored apart, the real value is lower.

        Examples
        --------
        >>> import watex as wx
        >>> shares = wx.WaterShares({"drinking": 50}).fit(100)
        >>> clean = {"drinking": {"arsenic": 0.01}}
        >>> out = shares.quality({"arsenic": 0.06}, clean)
        >>> round(out["released"].item(), 3)
        0.11
        """
        self._check_fitted()
        treated = dict(treated or {})
        unknown = set(treated) - set(self.uses)
        if unknown:
            raise ValidationError(
                f"{', '.join(sorted(unknown))} is not one of the uses."
            )
        out = (
            self.table_["waste"].sum() + self.table_["released"].sum()
        )
        rows = []
        for name, value in raw.items():
            mass = value * self.table_["flow"].sum()
            for use in self.uses:
                end = treated.get(use, {}).get(name, value)
                mass -= end * self.table_[use].sum()
            level = mass / out if out > 0 else np.nan
            rows.append(
                {
                    "substance": name,
                    "raw": float(value),
                    "released": float(level),
                    "ratio": level / value if value else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each flow.
        """
        self._check_fitted()
        return self.table_.copy()

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw where the water goes, for each flow.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot_reuse import plot_shares

        self._check_fitted()
        return plot_shares(self, ax)

    def _read(self) -> dict[str, float]:
        """Return the part that each use keeps."""
        taken = {"flow", "waste", "released", "date"}
        if not self.uses or taken & set(self.uses):
            raise ValidationError(
                "`uses` names at least one use, and none is called "
                f"{', '.join(sorted(taken))}."
            )
        given = dict(self.recovery or {})
        for name, asks in self.uses.items():
            if not (np.isfinite(asks) and asks > 0):
                raise ValidationError(
                    f"{name!r} must ask for more than 0, got {asks!r}."
                )
        for name, part in given.items():
            if name not in self.uses or not 0 < part <= 1:
                raise ValidationError(
                    "`recovery` gives, for a use, a part between 0 "
                    f"and 1. Got {name!r}: {part!r}."
                )
        return {n: float(given.get(n, 1.0)) for n in self.uses}
