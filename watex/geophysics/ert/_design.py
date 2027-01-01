from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.progress import current_tracker
from ...api.registry import register
from ...api.typing import NDArray
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    COUNT,
    NOT_NEGATIVE,
    POSITIVE,
    Interval,
)
from ...decorators import with_docs
from ...exceptions import ValidationError
from ...forward import Ground2D
from ...mesh import Mesh2D
from ...survey import ElectricalSurvey, make_survey
from ...utils.validation import check_option
from ._section import ERT

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: An instrument refuses a value with a larger error than this.
_LOST = 0.25
#: A plan is good if it sees the target this often.
_GOOD = 0.8
#: The arrays, with the dipoles and the separations to measure.
_ARRAYS = {
    "wenner": (range(1, 40), (1,)),
    "schlumberger": ((1, 2, 3), range(1, 11)),
    "dipole_dipole": ((1, 2, 3), range(1, 7)),
    "gradient": ((1, 2, 3), (4, 8)),
}


@register(
    "ert.design",
    summary="Compare the arrays for a target before the field work",
    status="experimental",
    assumptions=(
        "The ground is a rock with a few natural changes, a cover and "
        "one long target across the line. The real ground is less "
        "simple, so the chance to see the target is the best case."
    ),
)
@with_docs(SHARED_DOCS)
class LineDesign(BaseSurveyModel):
    """Choose the array and the spacing for a target.

    Each plan is measured on simulated grounds with the noise of the
    place, and each line is inverted. So you know before the field how
    long it takes, how weak the signal is, and how often the section
    shows the target.

    Parameters
    ----------
    target : float
        Resistivity of the target (ohm.m).
    rock : float
        Resistivity of the ground around it (ohm.m).
    top : float
        Depth of the top of the target (m).
    width : float
        Its width along the line (m).
    bottom : float, optional
        Depth of its bottom (m). By default, it goes down below the
        section.
    cover : tuple of float, optional
        Thickness (m) and resistivity (ohm.m) of a layer over all.
    length : float, default=155.0
        Length of the line (m).
    spacings : sequence of float, default=(5.0,)
        Distances between electrodes to compare (m).
    arrays : sequence of str, optional
        ``"wenner"``, ``"schlumberger"``, ``"dipole_dipole"`` and
        ``"gradient"``. By default, all of them.
    current : float, default=200.0
        Current of the instrument in this ground (mA).
    noise : float, default=0.1
        Noise of the voltage in this place, after the stacks (mV).
    error : float, default=0.03
        Part of the error that does not depend on the signal, such as
        the place of the electrodes.
    channels : int, default=1
        Voltages that the instrument measures at the same time.
    seconds : float, default=6.0
        Time of one injection with its stacks (s).
    factor : float, default=1.5
        The target is seen if its place differs from the ground beside
        it by this factor, at least, on the section.
    n_trials : int, default=5
        Simulated grounds for each plan.
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    plans_ : DataFrame
        One row for each plan: ``array``, ``spacing`` (m),
        ``electrodes``, ``measurements``, ``minutes`` of measurement,
        ``weakest`` voltage (mV), the part ``lost`` in the noise (%%),
        how often the target is ``seen`` (%%), how often the same place
        looks like a target when there is none, ``false`` (%%), and
        ``found``, the usual resistivity of the target divided by that
        of the ground beside it.
    best_ : str
        Name of the quickest plan that sees the target in 80 %% of the
        grounds or more. If there is none, the one that sees it most.
    surveys_ : dict of ElectricalSurvey
        The measurements of each plan.
    n_plans_ : int
        Number of plans.
    seen_ : float
        How often the best plan sees the target (%%).
    fit_log_ : list of str
        What WATex decided, and what to check.

    Examples
    --------
    >>> import watex as wx
    >>> design = wx.LineDesign(
    ...     60,
    ...     800,
    ...     top=8,
    ...     width=10,
    ...     length=100,
    ...     arrays=["wenner", "dipole_dipole"],
    ...     n_trials=3,
    ...     random_state=0,
    ... )
    >>> design.fit().best_
    'dipole_dipole, 5 m'
    """

    _kind = "Design of a line"
    _results = {"n_plans": "", "best": "", "seen": "%"}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "target": POSITIVE,
        "rock": POSITIVE,
        "top": NOT_NEGATIVE,
        "width": POSITIVE,
        "bottom": [*POSITIVE, None],
        "cover": ["array-like", None],
        "length": POSITIVE,
        "spacings": ["array-like"],
        "arrays": ["array-like", None],
        "current": POSITIVE,
        "noise": NOT_NEGATIVE,
        "error": POSITIVE,
        "channels": COUNT,
        "seconds": POSITIVE,
        "factor": [Interval(Real, 1, None, closed="neither")],
        "n_trials": COUNT,
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        target: float,
        rock: float,
        *,
        top: float,
        width: float,
        bottom: float | None = None,
        cover: tuple[float, float] | None = None,
        length: float = 155.0,
        spacings: Sequence[float] = (5.0,),
        arrays: Sequence[str] | None = None,
        current: float = 200.0,
        noise: float = 0.1,
        error: float = 0.03,
        channels: int = 1,
        seconds: float = 6.0,
        factor: float = 1.5,
        n_trials: int = 5,
        random_state: int | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.target = target
        self.rock = rock
        self.top = top
        self.width = width
        self.bottom = bottom
        self.cover = cover
        self.length = length
        self.spacings = spacings
        self.arrays = arrays
        self.current = current
        self.noise = noise
        self.error = error
        self.channels = channels
        self.seconds = seconds
        self.factor = factor
        self.n_trials = n_trials
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X: Any = None) -> LineDesign:
        """Simulate all the plans. There is no data to give.

        Parameters
        ----------
        X : None
            Not used.

        Returns
        -------
        LineDesign
            This object.
        """
        self._validate_params()
        self._check()
        self.surveys_ = {
            f"{array}, {spacing:g} m": self._make(array, spacing)
            for spacing in self.spacings
            for array in (self.arrays or _ARRAYS)
        }
        seeds = np.random.default_rng(self.random_state).integers(
            2**31, size=self.n_trials
        )
        rows = []
        steps = [(n, s) for n in self.surveys_ for s in seeds]
        found: dict[str, list[dict[str, float]]] = {}
        for name, seed in current_tracker().loop(steps, "grounds"):
            one = self._try(self.surveys_[name], int(seed))
            found.setdefault(name, []).append(one)
        for name, survey in self.surveys_.items():
            array, _, spacing = name.partition(", ")
            tries = pd.DataFrame(found[name])
            rows.append(
                {
                    "plan": name,
                    "array": array,
                    "spacing": float(spacing[:-2]),
                    "electrodes": len(survey.electrodes),
                    "measurements": len(survey),
                    "minutes": self._time(survey) / 60,
                    "weakest": tries["weakest"].median(),
                    "lost": 100 * tries["lost"].mean(),
                    "seen": 100 * tries["seen"].mean(),
                    "false": 100 * tries["false"].mean(),
                    "found": np.exp(np.log(tries["found"]).median()),
                }
            )
        self.plans_ = pd.DataFrame(rows).set_index("plan")
        self.trials_ = pd.concat(
            {n: pd.DataFrame(t) for n, t in found.items()},
            names=["plan", "trial"],
        )
        self.n_plans_ = len(self.plans_)
        self._choose()
        return self

    def _check(self) -> None:
        for array in self.arrays or ():
            check_option(array, list(_ARRAYS), "arrays")
        if self.bottom is not None and self.bottom <= self.top:
            raise ValidationError("`bottom` must be below `top`.")
        if self.cover is not None and (
            len(self.cover) != 2 or min(self.cover) <= 0
        ):
            raise ValidationError(
                "`cover` has a thickness and a resistivity, both "
                "more than 0."
            )
        if self.width > self.length / 3:
            raise ValidationError(
                "The line must be three times longer than the width "
                "of the target, to show the ground beside it."
            )
        contrast = abs(np.log(self.target / self.rock))
        if contrast < np.log(self.factor):
            raise ValidationError(
                "The target and the rock differ by less than "
                f"`factor`, {self.factor:g}. No survey can show it."
            )

    def _make(self, array: str, spacing: float) -> ElectricalSurvey:
        """Return the measurements that the line can hold."""
        count = int(self.length // spacing) + 1
        dipoles, separations = _ARRAYS[array]
        if count < 8:
            raise ValidationError(
                f"A spacing of {spacing:g} m gives {count} electrodes "
                "on this line. Use 8 or more."
            )
        if array == "wenner":
            dipoles = range(1, (count - 1) // 3 + 1)
        return make_survey(
            array,
            n_electrodes=count,
            spacing=spacing,
            dipoles=dipoles,
            separations=separations,
        )

    def _time(self, survey: ElectricalSurvey) -> float:
        """Return the time of the injections (s)."""
        rows = survey.to_frame()
        each = rows.groupby(["a", "b"]).size()
        turns = np.ceil(each / self.channels).sum()
        return float(turns * self.seconds)

    def _try(
        self, survey: ElectricalSurvey, seed: int
    ) -> dict[str, float]:
        """Measure a ground with the target, and without it."""
        rng = np.random.default_rng(seed)
        mesh = Mesh2D.from_survey(survey)
        place = mesh.centers
        x = place["x"].to_numpy()
        depth = place["depth"].to_numpy()
        spacing = float(np.diff(np.sort(survey.electrodes["x"])).min())
        # The target is not exactly under the middle of the line.
        middle = self.length / 2 + rng.uniform(-0.5, 0.5) * spacing
        empty = np.full(len(x), float(self.rock))
        empty *= _make_changes(x, depth, spacing, rng)
        inside = abs(x - middle) <= self.width / 2
        inside &= depth >= self.top
        if self.bottom is not None:
            inside &= depth <= self.bottom
        full = np.where(inside, self.target, empty)
        if self.cover is not None:
            for rho in (empty, full):
                rho[depth < self.cover[0]] = self.cover[1]
        ratio, weakest, lost = self._look(
            survey, mesh, full, middle, rng
        )
        nothing, _, _ = self._look(survey, mesh, empty, middle, rng)
        return {
            "found": ratio,
            "seen": self._is_seen(ratio),
            "false": self._is_seen(nothing),
            "weakest": weakest,
            "lost": lost,
        }

    def _is_seen(self, ratio: float) -> bool:
        if self.target < self.rock:
            ratio = 1 / ratio
        return bool(ratio >= self.factor)

    def _look(
        self,
        survey: ElectricalSurvey,
        mesh: Mesh2D,
        rho: NDArray,
        middle: float,
        rng: np.random.Generator,
    ) -> tuple[float, float, float]:
        """Return the target against its sides, and the signal."""
        apparent = Ground2D(mesh, rho).response(survey)
        ohms = apparent / survey.geometric_factor
        volts = np.abs(ohms) * self.current  # mV
        error = np.hypot(self.error, self.noise / volts)
        ohms = ohms * (1 + error * rng.standard_normal(len(ohms)))
        good = (error < _LOST) & (ohms * survey.geometric_factor > 0)
        lost = 1 - good.mean()
        weakest = float(volts.min())
        if good.sum() < 20:
            return 1.0, weakest, float(lost)
        rows = survey.to_frame().loc[good, list("abmn")]
        line = ElectricalSurvey(rows.reset_index(drop=True))
        line = line.with_data(resistance=ohms[good], error=error[good])
        section = ERT(verbose=0).fit(line).section_
        last = self.top + self.width
        if self.bottom is not None:
            last = min(last, self.bottom)
        deep = section["depth"].between(self.top, last)
        if not deep.any():
            return 1.0, weakest, float(lost)
        away = (section["x"] - middle).abs()
        logs = np.log(section["resistivity"])
        zone = logs[deep & (away <= self.width / 2)]
        sides = logs[deep & (away > self.width)]
        if not len(zone) or not len(sides):
            return 1.0, weakest, float(lost)
        ratio = float(np.exp(zone.median() - sides.median()))
        return ratio, weakest, float(lost)

    def _choose(self) -> None:
        """Take the quickest good plan, or the one that sees most."""
        plans = self.plans_
        log = []
        good = plans[plans["seen"] >= 100 * _GOOD]
        if len(good):
            order = good.sort_values(["minutes", "measurements"])
        else:
            order = plans.sort_values(
                ["seen", "minutes"], ascending=[False, True]
            )
            log.append(
                "No plan sees the target in 80 % of the grounds. Try "
                "a longer line, another spacing or more current."
            )
        self.best_ = str(order.index[0])
        self.seen_ = float(plans.loc[self.best_, "seen"])
        if plans.loc[self.best_, "false"] > 10:
            log.append(
                "The ground alone often looks like the target. "
                "Increase `factor`."
            )
        if plans.loc[self.best_, "lost"] > 10:
            log.append(
                f"{plans.loc[self.best_, 'lost']:.0f} % of the best "
                "plan is lost in the noise."
            )
        log.append(
            "The time is that of the injections. Add that of the "
            "cables and the electrodes."
        )
        self._finish(log)

    def to_sequence(
        self, path: str | Path, plan: str | None = None
    ) -> Path:
        """Write the list of measurements of a plan.

        Parameters
        ----------
        path : str or Path
            A ``.csv`` or ``.txt`` file.
        plan : str, optional
            Name of the plan. By default, the best one.

        Returns
        -------
        Path
            The file. It has the numbers of the electrodes A, B, M
            and N, from 1, then their places ``xa`` to ``xn`` (m).
        """
        self._check_fitted()
        survey = self._get(plan)
        path = Path(path)
        rows = survey.to_frame()[list("abmn")]
        places = np.sort(survey.electrodes["x"].to_numpy())
        # The injections together: the instrument reads them at once.
        rows = rows.sort_values(list("abmn")).reset_index(drop=True)
        table = pd.DataFrame(
            {
                c.upper(): np.searchsorted(places, rows[c] - 1e-6) + 1
                for c in rows
            }
        )
        table.insert(0, "number", np.arange(1, len(rows) + 1))
        for c in rows:
            table[f"x{c}"] = rows[c]
        mark = "," if path.suffix.lower() == ".csv" else "\t"
        table.to_csv(path, index=False, sep=mark)
        return path

    def _get(self, plan: str | None) -> ElectricalSurvey:
        name = self.best_ if plan is None else plan
        if name not in self.surveys_:
            known = ", ".join(map(repr, self.surveys_))
            raise ValidationError(f"`plan` must be one of: {known}.")
        return self.surveys_[name]

    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the time of each plan and how often it sees.

        Parameters
        ----------
        ax : Axes, optional
            Where to draw.

        Returns
        -------
        Axes
            The best plan is green. The dashed line is 80 %%.
        """
        import matplotlib.pyplot as plt

        self._check_fitted()
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        rows = self.plans_.iloc[::-1]
        colors = [
            "#2f6f4f" if n == self.best_ else "#9aa5ad"
            for n in rows.index
        ]
        names = [n.replace("_", "-").capitalize() for n in rows.index]
        bars = ax.barh(names, rows["seen"], color=colors)
        texts = [
            f"{s:.0f} %, {m:.0f} min"
            for s, m in zip(rows["seen"], rows["minutes"], strict=True)
        ]
        ax.bar_label(bars, texts, padding=4)
        ax.axvline(100 * _GOOD, color="black", ls="--", lw=1)
        ax.set_xlim(0, 150)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Grounds where the target is seen (%)")
        ax.set_title(
            f"Target of {self.target:g} ohm.m under {self.top:g} m"
        )
        return ax


def _make_changes(
    x: NDArray,
    depth: NDArray,
    spacing: float,
    rng: np.random.Generator,
) -> NDArray:
    """Return smooth natural changes of a rock, about 15 %."""
    waves = 40
    kx = rng.standard_normal(waves) / (3 * spacing)
    kz = rng.standard_normal(waves) / (1.5 * spacing)
    start = rng.uniform(0, 2 * np.pi, waves)
    total = np.cos(np.outer(x, kx) + np.outer(depth, kz) + start).sum(
        axis=1
    )
    return np.exp(0.15 * np.sqrt(2 / waves) * total)
