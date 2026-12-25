from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

from ...api.docs import SHARED_DOCS
from ...api.progress import current_tracker
from ...api.registry import Reference, register
from ...api.typing import NDArray, Stations, SurveyLike
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    FRACTION,
    POSITIVE,
    SEED,
    YES_NO,
    Interval,
    StrOptions,
    whole_from,
)
from ...decorators import with_docs
from ...exceptions import SurveyError, ValidationError
from ...io import read_ert
from ...survey import ElectricalSurvey
from ..ert import ERT
from ._detectors import (
    DETECTORS,
    Detectors,
    find_threshold,
    judge,
)
from ._line import (
    Line,
    join_zones,
    make_features,
    read_line,
    usual_values,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_SOURCES = ("section", "measured")
_BACKGROUNDS = ("depth", "line")
_TARGETS = ("both", "low", "high")
_RULES = ("youden", "percentile", "cost")


@register(
    "ert.madf",
    summary="Anomalies that three detectors find together",
    status="experimental",
    assumptions=(
        "Most of the line is usual ground. An anomaly is unusual, "
        "which does not say what it is: a leak, water, clay, a pipe "
        "or a bad measurement."
    ),
    reference=Reference(
        authors=(
            "Liu, R.",
            "Jiang, S.",
            "Ou, J.",
            "Kouadio, K. L.",
            "Xiong, B.",
        ),
        year=2024,
        title=(
            "Multifaceted anomaly detection framework for leachate "
            "monitoring in landfills"
        ),
        journal="Journal of Environmental Management",
        volume="368",
        pages="122130",
        doi="10.1016/j.jenvman.2024.122130",
    ),
)
@with_docs(SHARED_DOCS)
class MADF(BaseSurveyModel):
    """Find the unusual parts of a resistivity line.

    MADF, the multifaceted anomaly detection framework, asks three
    detectors how unusual each point is: an isolation forest, a
    one-class support vector machine and the local outlier factor.
    Each one sees the resistivity, and its change down and along the
    line. The mean of their scores is the MADF score, from 0 (usual)
    to 1 (unusual), which is drawn as a section.

    Parameters
    ----------
    source : {"section", "measured"}, default="section"
        ``"section"`` looks for anomalies in the ground that the
        inversion finds. ``"measured"`` looks in the apparent
        resistivity, as in the paper. It needs no inversion.
    background : {"depth", "line"}, default="depth"
        What a point is compared with: the usual resistivity of its
        ``"depth"``, or that of all the ``"line"``, as in the paper.
        With layers, the first one finds the anomalies and not the
        layers.
    target : {"both", "low", "high"}, default="both"
        Keep only the anomalies with a ``"low"`` resistivity, such as
        leachate, water or clay, or with a ``"high"`` one.
    contrast : float, default=1.2
        Smallest ratio to the usual resistivity that counts, in both
        directions: 1.2 leaves out the changes of less than about 20
        percent. 1 keeps all of them, as in the paper.
    share : float, default=0.1
        Part of the points that each detector calls unusual.
    threshold : {"youden", "percentile", "cost"} or float, \
default="youden"
        Score above which a point is an anomaly. ``"youden"`` agrees
        best with the votes of the detectors. ``"percentile"`` keeps
        the 5 percent with the highest scores. ``"cost"`` uses
        ``cost``. Or give your own score, between 0 and 1.
    cost : (float, float), default=(1, 1)
        For ``threshold="cost"``: cost of a false alarm, and of a
        missed anomaly. ``(1, 5)`` marks more ground.
    log : bool, default=True
        Compare the logarithms: from 10 to 20 ohm.m is then the same
        change as from 100 to 200. ``False`` as in the paper.
    clean : float, optional
        Leave out the points that are farther from the mean than this
        number of standard deviations, such as 3. A strong anomaly
        can be removed too.
    tune : int, default=0
        Number of settings to try for each detector. The best ones
        are chosen by cross-validation, as in the paper. 0 keeps the
        usual settings.
    detectors : dict, optional
        Your own settings, for scikit-learn: ``{"forest":
        {"n_estimators": 200}, "svm": {"kernel": "sigmoid"},
        "neighbors": {"n_neighbors": 30}}``.
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each point: ``x``, ``depth`` and ``elevation``
        (m), which is minus the depth without topography,
        ``resistivity`` (ohm.m), ``ratio`` to the usual resistivity,
        the scores of the ``forest``, the ``svm`` and the
        ``neighbors``, the number of ``votes``, the MADF ``score``,
        and if it is an ``anomaly``.
    zones_ : DataFrame
        Anomalies that touch, the strongest zone first: its limits
        (m), its number of points, its mean score, resistivity and
        ratio.
    n_points_, n_anomalies_, n_zones_ : int
        How many there are.
    threshold_ : float
        Score above which a point is an anomaly.
    youden_ : float
        Agreement of the score with the votes, 1 for a perfect one:
        ``sensitivity_ + specificity_ - 1``. It does not say if the
        anomalies are real. See :meth:`check` for that.
    sensitivity_, specificity_ : float
        Part of the voted points above the threshold, and part of the
        other points under it.
    settings_ : dict
        Settings of each detector.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    ERT : Find the section, which is the usual input.
    TimeLapse : What changed between two dates.

    Notes
    -----
    To do as in the paper, use ``MADF(source="measured",
    background="line", contrast=1, log=False, clean=3, tune=10)``.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey(
    ...     "wenner", n_electrodes=30, dipoles=range(1, 9)
    ... )
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> rho = mesh.fill(200)
    >>> rho[mesh.box(depth=(0, 5))] = 50
    >>> rho[mesh.box(x=(60, 80), depth=(5, 14))] = 8
    >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    >>> madf = wx.MADF(target="low", random_state=0).fit(line)
    >>> best = madf.zones_.loc[1]
    >>> bool(best["x_from"] < 70 < best["x_to"])
    True
    """

    _kind = "MADF, unusual parts of a line"
    _reader = staticmethod(read_ert)
    _results = {
        "n_points": "",
        "n_anomalies": "",
        "n_zones": "",
        "threshold": "",
        "youden": "",
        "sensitivity": "",
        "specificity": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "source": [StrOptions(_SOURCES)],
        "background": [StrOptions(_BACKGROUNDS)],
        "target": [StrOptions(_TARGETS)],
        "contrast": [Interval(Real, 1, None, closed="left")],
        "share": FRACTION,
        "threshold": [StrOptions(_RULES), *FRACTION],
        # Checked with their content, at the start of `fit`.
        "cost": "no_validation",
        "log": YES_NO,
        "clean": [*POSITIVE, None],
        "tune": [whole_from(0)],
        "detectors": "no_validation",
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        source: str = "section",
        background: str = "depth",
        target: str = "both",
        contrast: float = 1.2,
        share: float = 0.1,
        threshold: str | float = "youden",
        cost: tuple[float, float] = (1, 1),
        log: bool = True,
        clean: float | None = None,
        tune: int = 0,
        detectors: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.source = source
        self.background = background
        self.target = target
        self.contrast = contrast
        self.share = share
        self.threshold = threshold
        self.cost = cost
        self.log = log
        self.clean = clean
        self.tune = tune
        self.detectors = detectors
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike | ElectricalSurvey | ERT,
        *,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> MADF:
        """Learn what is usual on a line, and find what is not.

        Parameters
        ----------
        data : ERT, ElectricalSurvey, str, path-like or DataFrame
            A fitted section, which is the best choice because you
            checked it. A survey, or a file that
            :func:`~watex.read_ert` reads, is inverted first. A table
            with ``x``, ``depth`` and ``resistivity`` is a section
            from another program. Its ``elevation``, if it has one, is
            that of each point.
        topography : str, path-like or DataFrame, optional
            For a file, or a section from another program: a table
            with ``x`` and ``elevation`` (m) of the ground. A fitted
            section and a survey have their own one.
        %(columns)s
        %(sheet)s

        Returns
        -------
        MADF
            The fitted object.
        """
        cost, own = _check_cost(self.cost), _check_own(self.detectors)
        log: list[str] = []
        line = read_line(
            data,
            self.source,
            topography=topography,
            columns=columns,
            sheet=sheet,
            log=log,
        )
        line = self._remove_far(line, log)
        value = self._value(line)
        self._usual = usual_values(line, value)
        if self.background == "line":
            self._usual["value"] = np.median(value)
        features = self._features(line, value)
        low = features.min(axis=0)
        width = np.ptp(features, axis=0)
        if width[0] == 0:
            raise SurveyError(
                "All the points have the same resistivity, so none "
                "of them is unusual."
            )
        self._range = low, np.where(width > 0, width, 1.0)
        tracker = current_tracker()
        with tracker.stage("detectors"):
            self._detectors = Detectors.fit(
                self._scale(features),
                own,
                self.share,
                self.tune,
                check_random_state(self.random_state),
            )
        table = self._rate(line, features, value, own=True)
        votes = table["votes"].to_numpy() >= 2
        score = table["score"].to_numpy()
        self.threshold_ = find_threshold(
            score, votes, self.threshold, cost
        )
        if not votes.any() and isinstance(self.threshold, str):
            log.append(
                "The detectors never agree on a point that counts, so "
                "this line may have no anomaly. The threshold is the "
                "score that 5 percent of its points reach, without "
                "looking at `target` and `contrast`."
            )
            every, _ = self._detectors.score(
                self._scale(features), own=True
            )
            self.threshold_ = find_threshold(
                every.mean(axis=1), votes, "percentile", cost
            )
        table["anomaly"] = score > self.threshold_
        for name, number in judge(
            score > self.threshold_, votes
        ).items():
            setattr(self, f"{name}_", number)
        self.table_ = table
        self.zones_ = join_zones(line, table)
        self.settings_ = self._detectors.options
        self.n_points_ = len(table)
        self.n_anomalies_ = int(table["anomaly"].sum())
        self.n_zones_ = len(self.zones_)
        self._line = line
        if self.n_anomalies_ > 0.25 * len(table):
            log.append(
                f"{self.n_anomalies_ / len(table):.0%} of the points "
                "are anomalies, which is too much to be unusual. "
                "Reduce `share`, or use target='low' or 'high'."
            )
        return self._finish(log)

    @with_docs(SHARED_DOCS)
    def predict(
        self,
        data: SurveyLike | ElectricalSurvey | ERT,
        *,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> pd.DataFrame:
        """Find what is unusual on another line, for this one.

        The new line is compared with the usual ground, the scores and
        the threshold of the line of :meth:`fit`. Fit a line on clean
        ground, then predict the lines where you look for a leak. Or
        fit an old survey, and predict the new one.

        Parameters
        ----------
        data : ERT, ElectricalSurvey, str, path-like or DataFrame
            As in :meth:`fit`.
        topography : str, path-like or DataFrame, optional
            As in :meth:`fit`.
        %(columns)s
        %(sheet)s

        Returns
        -------
        DataFrame
            As ``table_``. Points outside of what the first line has
            get the score 1.
        """
        self._check_fitted()
        return self._predict(
            data, topography=topography, columns=columns, sheet=sheet
        )[1]

    def _predict(
        self, data: Any, **reading: Any
    ) -> tuple[Line, pd.DataFrame]:
        line = read_line(data, self.source, log=[], **reading)
        value = self._value(line)
        table = self._rate(line, self._features(line, value), value)
        table["anomaly"] = table["score"] > self.threshold_
        return line, table

    def check(
        self,
        x: tuple[float, float],
        depth: tuple[float, float],
    ) -> pd.Series:
        """Compare the anomalies with a zone that is known.

        Use it after an excavation or a borehole.

        Parameters
        ----------
        x, depth : (float, float)
            Limits of the zone that was found (m).

        Returns
        -------
        Series
            ``sensitivity``, the part of the zone that MADF marks;
            ``false_alarms``, the part of the other ground that it
            marks; ``youden``, their difference; and ``precision``,
            the part of the anomalies that is in the zone.
        """
        self._check_fitted()
        table = self.table_
        real = table["x"].between(*x) & table["depth"].between(*depth)
        real = real.to_numpy()
        if not real.any() or real.all():
            raise ValidationError(
                f"The zone x={x}, depth={depth} must hold a part of "
                "the points of the line, and not all of them."
            )
        found = table["anomaly"].to_numpy()
        result = judge(found, real)
        right = real[found].mean() if found.any() else np.nan
        return pd.Series(
            {
                "sensitivity": result["sensitivity"],
                "false_alarms": 1 - result["specificity"],
                "youden": result["youden"],
                "precision": float(right),
            }
        )

    def _value(self, line: Line) -> NDArray:
        """Return what the detectors compare."""
        rho = line.resistivity
        return np.log(rho) if self.log else rho.astype(float)

    def _expected(self, line: Line) -> NDArray:
        """Return the usual value at the depth of each point."""
        return np.interp(
            line.depth, self._usual["depth"], self._usual["value"]
        )

    def _features(self, line: Line, value: NDArray) -> NDArray:
        return make_features(line, value - self._expected(line))

    def _scale(self, features: NDArray) -> NDArray:
        low, width = self._range
        return (features - low) / width

    def _rate(
        self,
        line: Line,
        features: NDArray,
        value: NDArray,
        *,
        own: bool = False,
    ) -> pd.DataFrame:
        scores, votes = self._detectors.score(
            self._scale(features), own=own
        )
        usual = self._expected(line)
        ratio = line.resistivity / (
            np.exp(usual) if self.log else usual
        )
        low = ratio <= 1 / self.contrast
        high = ratio >= self.contrast
        wanted = {"both": low | high, "low": low, "high": high}
        keep = wanted[self.target][:, None]
        scores, votes = scores * keep, votes & keep
        return pd.DataFrame(
            {
                "x": line.x,
                "depth": line.depth,
                "elevation": line.elevation,
                "resistivity": line.resistivity,
                "ratio": ratio,
                **dict(zip(DETECTORS, scores.T, strict=True)),
                "votes": votes.sum(axis=1),
                "score": scores.mean(axis=1),
            }
        )

    def _remove_far(self, line: Line, log: list[str]) -> Line:
        """Leave out the points with a large z-score."""
        if self.clean is None:
            return line
        value = self._value(line)
        far = np.abs(value - value.mean()) > self.clean * value.std()
        if far.any():
            log.append(
                f"{far.sum()} point(s) at more than {self.clean:g} "
                "standard deviations from the mean were left out."
            )
        return line.select(~far)

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str | Sequence[str] = "score",
        ax: Axes | Sequence[Axes] | None = None,
        *,
        data: Any = None,
        topography: SurveyLike | None = None,
        smooth: float = 0.7,
        points: bool = True,
        contours: bool = True,
        colors: str | None = None,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes | Figure:
        """Draw the MADF section, under the topography of the line.

        Parameters
        ----------
        kind : str or list of str, default="score"
            ``"score"`` for the MADF section; ``"forest"``,
            ``"svm"`` or ``"neighbors"`` for one detector;
            ``"resistivity"``; or ``"ratio"`` to the usual
            resistivity. Give a list to draw several of them.
            ``"all"`` draws the resistivity above the MADF section,
            and ``"detectors"`` the three detectors above it.
        ax : matplotlib Axes or sequence of them, optional
            Axes to draw on, one for each view. New ones are created
            by default.
        data : optional
            Another line, as in :meth:`predict`, to draw what is
            unusual there.
        topography : str, path-like or DataFrame, optional
            For ``data``, as in :meth:`predict`.
        smooth : float, default=0.7
            How far each point spreads, in number of points. 0 joins
            the points without smoothing. ``table_`` does not change.
        points : bool, default=True
            Draw the anomalies as points.
        contours : bool, default=True
            Draw thin lines of equal score, and a thick one around
            the anomalies.
        colors : str, optional
            A Matplotlib colormap for the scores, such as
            ``"jet"``. By default, those of the paper: gray for the
            usual ground, then blue, yellow and red.
        title : str, optional
            Name of the line. By default, that of the file.
        %(stations)s

        Returns
        -------
        matplotlib Axes for one view, Figure for several
        """
        from ._plot import Drawing, draw

        self._check_fitted()
        if data is None and topography is not None:
            raise ValidationError(
                "`topography` is that of `data`. Give the topography "
                "of this line to `fit`."
            )
        line, table = (
            (self._line, self.table_)
            if data is None
            else self._predict(data, topography=topography)
        )
        return draw(
            Drawing(
                line,
                table,
                self.threshold_,
                name=title or line.name,
                smooth=smooth,
                points=points,
                contours=contours,
                colors=colors,
                stations=stations,
            ),
            kind,
            ax,
        )


def _check_cost(cost: Any) -> tuple[float, float]:
    try:
        wrong, missed = (float(c) for c in cost)
    except (TypeError, ValueError):
        wrong = missed = -1.0
    if min(wrong, missed) <= 0:
        raise ValidationError(
            "`cost` has two positive numbers: the cost of a false "
            f"alarm and that of a missed anomaly. Got {cost!r}."
        )
    return wrong, missed


def _check_own(own: Any) -> dict[str, dict[str, Any]]:
    """Return the settings of the user, for each detector."""
    if own is None:
        return {}
    good = isinstance(own, Mapping) and all(
        name in DETECTORS and isinstance(choice, Mapping)
        for name, choice in own.items()
    )
    if not good:
        raise ValidationError(
            "`detectors` must be a dict with the settings of "
            f"{', '.join(map(repr, DETECTORS))}, such as "
            f"{{'svm': {{'nu': 0.05}}}}. Got {own!r}."
        )
    return {name: dict(choice) for name, choice in own.items()}
