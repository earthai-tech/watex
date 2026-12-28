from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ...api.progress import tracked
from ...api.registry import Reference, register
from ...api.typing import NDArray
from ...compat.sklearn import NUMBER, SEED, validate_params, whole_from
from ...exceptions import NotFittedError, ValidationError
from ...forward import SectionSolver
from ...inversion import Ensemble, Vary, explore_smooth
from ...mesh import Mesh2D
from ...utils.validation import check_option
from ._blocks import Blocks

# With fewer sections, the ends of the interval are only luck.
_FEWEST = 20


@register(
    "ert.explore",
    summary="Many sections that explain the same data",
    status="experimental",
    assumptions=(
        "The errors are those of ERT. Neighbors are alike, so the "
        "contrast of a narrow zone or of a sharp limit can be "
        "stronger than the interval says."
    ),
    reference=Reference(
        authors=(
            "Blatter, D.",
            "Morzfeld, M.",
            "Key, K.",
            "Constable, S.",
        ),
        year=2022,
        title=(
            "Uncertainty quantification for regularized inversion of "
            "electromagnetic geophysical data - Part I: motivation "
            "and theory"
        ),
        journal="Geophysical Journal International",
        volume="231",
        pages="1057-1074",
        doi="10.1093/gji/ggac241",
    ),
)
class SectionExplorer:
    """Find how sure a section is, from many that fit the data."""

    section_: pd.DataFrame
    sections_: NDArray
    blocks_: Blocks
    mesh_: Mesh2D
    measured_: NDArray
    weight_: NDArray
    _solver: SectionSolver
    _error: NDArray
    _check_fitted: Callable[[], None]

    @tracked
    @validate_params(
        {
            "n_sections": [whole_from(_FEWEST)],
            "random_state": [*SEED, np.random.Generator],
        }
    )
    def explore(
        self,
        n_sections: int = 60,
        *,
        random_state: int | np.random.Generator | None = None,
    ) -> Any:
        """Find many sections that explain the data as well.

        The section of ``fit`` is only one that is possible. Where
        the others agree with each other, the data decide. Where they
        differ, the data can not tell.

        Parameters
        ----------
        n_sections : int, default=60
            How many to find, at least 20. More of them give steadier
            intervals, and take longer.
        random_state : int or numpy.random.Generator, optional
            Give a number to find the same sections again.

        Returns
        -------
        self
            With ``sections_``, one section in each row (ohm.m), and
            three more columns in ``section_``: ``low``, ``median``
            and ``high``. At least 90 percent of the sections are
            between ``low`` and ``high``.

        Notes
        -----
        Real measurements can fit thin layers that go up and down
        without reason. Then half of the sections suppose that a block
        is like the one above it, and the range holds both families.

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_survey("wenner", n_electrodes=16)
        >>> mesh = wx.Mesh2D.from_survey(plan)
        >>> rho = mesh.fill(300)
        >>> rho[mesh.box(depth=(0, 5))] = 50
        >>> ground = wx.Ground2D(mesh, rho)
        >>> line = ground.simulate(plan, random_state=0)
        >>> ert = wx.ERT().fit(line).explore(20, random_state=0)
        >>> top = ert.zone(x=(20, 50), depth=(0, 4))
        >>> bool(top["low"] < 50 < top["high"])
        True
        """
        self._check_fitted()
        self._explore(n_sections, np.random.default_rng(random_state))
        return self

    def _explore(
        self, count: int, random: np.random.Generator
    ) -> None:
        cell, solver = self.blocks_.cell, self._solver

        def predict(model: NDArray) -> NDArray:
            return np.log(solver.response(np.exp(model)[cell]))

        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            response, change = solver.sensitivity(
                np.exp(model)[cell], cell
            )
            return np.log(response), change

        observed = np.log(self.measured_)
        value, doubt = self._known
        found = self._sample(
            *self._hold(predict, derive),
            np.append(observed, value),
            model=np.log(self.section_["resistivity"].to_numpy()),
            usual=float(np.median(observed)),
            error=np.append(self._error, doubt),
            weight=np.append(self.weight_, np.ones(len(value))),
            count=count,
            random=random,
        )
        self.sections_ = np.exp(found.models)
        self._spans = {"resistivity": found.span}
        for name, level in zip(
            ("low", "median", "high"), found.span, strict=True
        ):
            self.section_[name] = np.percentile(
                self.sections_, level, axis=0
            )

    def _sample(
        self,
        predict: Callable[[NDArray], NDArray],
        derive: Callable[[NDArray], tuple[NDArray, NDArray]],
        observed: NDArray,
        *,
        model: NDArray,
        usual: float,
        error: NDArray,
        weight: NDArray,
        count: int,
        random: np.random.Generator,
        vary: Vary | None = None,
    ) -> Ensemble:
        # If the best section fits worse than the errors allow, the
        # errors were too small.
        left = (observed - predict(model)) / error
        larger = np.sqrt(np.average(left**2, weights=weight))
        return explore_smooth(
            predict,
            derive,
            observed,
            error=error * max(1.0, larger) / np.sqrt(weight),
            links=self.blocks_.links,
            columns=len(self.blocks_.x) - 1,
            start=np.full(len(model), usual),
            model=model,
            count=count,
            random=random,
            vary=vary,
        )

    def _explored(self) -> dict[str, NDArray]:
        """Return the sections of each value that was explored."""
        self._check_fitted()
        if not hasattr(self, "sections_"):
            raise NotFittedError(
                "Call explore() first, to find the other sections "
                "that explain the data."
            )
        return {"resistivity": self.sections_}

    def _pick(self, value: str) -> NDArray:
        known = self._explored()
        check_option(value, tuple(known), "value")
        return known[value]

    @validate_params(
        {
            "above": [*NUMBER, None],
            "below": [*NUMBER, None],
        }
    )
    def chance(
        self,
        *,
        above: float | None = None,
        below: float | None = None,
        value: str = "resistivity",
    ) -> pd.Series:
        """Return the chance that each block is above or below a value.

        Parameters
        ----------
        above, below : float, optional
            One of them, or both for a range.
        value : str, default="resistivity"
            ``"resistivity"`` (ohm.m). :class:`~watex.IP` also has
            ``"chargeability"`` (mV/V) or ``"phase"`` (mrad), whose
            sign does not count here: ``above=20`` is for a phase
            stronger than 20 mrad.

        Returns
        -------
        Series
            From 0 to 1, in the order of ``section_``.
        """
        if above is None and below is None:
            raise ValidationError("Give `above`, `below` or both.")
        values = np.abs(self._pick(value))
        inside = np.ones(values.shape, dtype=bool)
        if above is not None:
            inside &= values > above
        if below is not None:
            inside &= values < below
        return pd.Series(
            inside.mean(axis=0), self.section_.index, name="chance"
        )

    def zone(
        self,
        x: tuple[float, float],
        depth: tuple[float, float],
        *,
        value: str = "resistivity",
    ) -> pd.Series:
        """Return the interval of the mean value of a zone.

        A zone is better known than each of its blocks, so ask this
        for a target that you want to drill.

        Parameters
        ----------
        x, depth : (float, float)
            Limits of the zone (m).
        value : str, default="resistivity"
            As in :meth:`chance`.

        Returns
        -------
        Series
            ``low``, ``median`` and ``high``: at least 90 percent of
            the sections are between ``low`` and ``high``.
        """
        values = self._pick(value)
        inside, area = self._inside(x, depth)
        if value == "resistivity":
            mean = np.exp(
                np.average(
                    np.log(values[:, inside]), axis=1, weights=area
                )
            )
        else:
            mean = np.average(values[:, inside], axis=1, weights=area)
        size = np.percentile(np.abs(mean), self._spans[value])
        sign = np.sign(np.median(mean)) or 1.0
        return pd.Series(
            sign * size, ("low", "median", "high"), name=value
        )

    def _inside(
        self, x: tuple[float, float], depth: tuple[float, float]
    ) -> tuple[NDArray, NDArray]:
        """Return the blocks of a zone, and the area of each one."""
        table = self.section_
        inside = (
            table["x"].between(*x) & table["depth"].between(*depth)
        ).to_numpy()
        if not inside.any():
            raise ValidationError(
                "The section has no block in this zone. It goes from "
                f"{table['x'].min():g} to {table['x'].max():g} m, "
                f"down to {table['depth'].max():.3g} m."
            )
        area = np.outer(
            np.diff(self.blocks_.depth), np.diff(self.blocks_.x)
        ).ravel()
        return inside, area[inside]
