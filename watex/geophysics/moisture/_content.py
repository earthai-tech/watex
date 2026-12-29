"""How much water a waste or a soil holds, with a range."""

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
from ...compat.sklearn import POSITIVE, SEED, Interval, whole_from
from ...decorators import with_docs
from ...exceptions import ValidationError
from ...io import read_ert
from ...processing._temperature import (
    at_depth,
    factor,
    read_temperature,
)
from ..madf._line import Line
from ..target._read import read_one
from ._samples import read_samples, weigh

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ...survey import ElectricalSurvey
    from ..ert import ERT

    Range = float | tuple[float, float]

# Percentiles of a range of 90 percent.
_SPAN = (5, 50, 95)
_ENDS = ("low", "median", "high")
# Laws that are tried for each one that is kept, with samples.
_TRIED = 20
# With fewer laws than this, the range is only luck.
_FEWEST = 30


@register(
    "ert.water_content",
    summary="Water content of a waste or a soil, with a range",
    status="experimental",
    assumptions=(
        "The resistivity of the water is the same everywhere, except "
        "for the temperature. The current along the grains is "
        "estimated from the chargeability. Without it, the water "
        "carries all the current, and clay or waste that conducts "
        "looks like water."
    ),
    reference=Reference(
        authors=("Wang, L.", "Heimovaara, T. J."),
        year=2025,
        title=(
            "Quantifying Water Content of a Landfill With ERT Data by "
            "Bayesian Evidential Learning"
        ),
        journal="Geophysical Research Letters",
        volume="52",
        pages="e2025GL117384",
        doi="10.1029/2025GL117384",
    ),
)
@with_docs(SHARED_DOCS)
class WaterContent(BaseSurveyModel):
    """Find how much water the ground holds, with a range.

    The resistivity of each block gives its water content by
    Archie's law, ``resistivity = factor * water * content **
    -exponent``. The law of a waste is never well known. So many laws
    are tried, each with one section that explains the data, and the
    answer is a range. ``samples`` in :meth:`fit` keep the laws that
    agree with your boreholes.

    Clay and decayed waste also carry current along their surface,
    which looks like water. With a chargeability, as from
    :class:`~watex.IP`, this part is taken away first.

    Parameters
    ----------
    water_resistivity : float or (float, float)
        Resistivity of the leachate or of the water in the ground, at
        25 °C (ohm.m), or its lowest and highest values. A meter gives
        its conductivity at 25 °C: 10 000 µS/cm is 1 ohm.m. It must be
        given, because it changes from 0.2 to 20 between sites.
    temperature : float, (float, float) or DataFrame, default=25
        Temperature of the ground (°C): one value, a range, or a
        table with ``depth`` (m) and ``temperature``.
    factor : float or (float, float), default=(1.0, 2.2)
        Factor of the law.
    exponent : float or (float, float), default=(1.8, 2.4)
        Exponent of the law.
    polarization_ratio : float, (float, float) or None, \
default=(0.05, 0.2)
        Normalized chargeability divided by the conductivity along
        the surface of the grains. It takes this conductivity away
        when the data have a chargeability. ``None`` never does.
    largest : float, default=0.7
        Largest water content that is possible, which is the porosity.
    sample_error : float, default=0.05
        Usual difference between a sample and the block around it, as
        a fraction of the volume.
    n_draws : int, default=500
        Number of laws and sections that are kept, at least 100.
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each block that the measurements describe: ``x``,
        ``depth``, ``elevation`` (m), ``resistivity`` (ohm.m), the
        ``water_content`` (a fraction of the volume, the median), and
        its ``low`` and ``high`` ends, which hold 90 percent of the
        answers.
    law_ : DataFrame
        The ``low``, ``median`` and ``high`` values of the law that
        were kept.
    samples_ : DataFrame or None
        Your samples, with what is found there.
    mean_ : Series
        Mean water content of the section: ``low``, ``median`` and
        ``high``.
    water_content_ : float
        The median of ``mean_``.
    n_blocks_, n_samples_ : int
        How many there are.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    TargetSection : Where the leachate is.
    watex.petrophysics.ArchieModel : The law of your own samples.

    Notes
    -----
    The blocks of one section share the same law. So the mean of a
    zone is not much better known than one block: use :meth:`zone`,
    and do not add the ends of the blocks.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=24)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> content = mesh.fill(0.2)
    >>> content[mesh.box(depth=(6, 40))] = 0.45
    >>> ground = wx.Ground2D(mesh, 1.5 * 0.8 * content**-2.1)
    >>> line = ground.simulate(plan, random_state=0)
    >>> water = wx.WaterContent((0.6, 1.0), random_state=0).fit(line)
    >>> dry = water.zone(x=(30, 80), depth=(0, 4)).loc["mean"]
    >>> bool(dry["low"] < 0.2 < dry["high"])
    True
    """

    _kind = "Water content"
    _reader = staticmethod(read_ert)
    _results: ClassVar[dict[str, str]] = {
        "water_content": "",
        "n_blocks": "",
        "n_samples": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        # Checked with their content, at the start of `fit`.
        "water_resistivity": "no_validation",
        "temperature": "no_validation",
        "factor": "no_validation",
        "exponent": "no_validation",
        "polarization_ratio": "no_validation",
        "largest": [Interval(Real, 0, 1, closed="right")],
        "sample_error": POSITIVE,
        "n_draws": [whole_from(100)],
        "random_state": SEED,
    }

    def __init__(
        self,
        water_resistivity: Range | None = None,
        *,
        temperature: Range | pd.DataFrame = 25.0,
        factor: Range = (1.0, 2.2),
        exponent: Range = (1.8, 2.4),
        polarization_ratio: Range | None = (0.05, 0.2),
        largest: float = 0.7,
        sample_error: float = 0.05,
        n_draws: int = 500,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.water_resistivity = water_resistivity
        self.temperature = temperature
        self.factor = factor
        self.exponent = exponent
        self.polarization_ratio = polarization_ratio
        self.largest = largest
        self.sample_error = sample_error
        self.n_draws = n_draws
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike | ElectricalSurvey | ERT,
        *,
        samples: SurveyLike | None = None,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> WaterContent:
        """Find the water content of each block.

        Parameters
        ----------
        data : ERT, survey, str, path-like or DataFrame
            A fitted :class:`~watex.ERT` or :class:`~watex.IP`, best
            after :meth:`~watex.ERT.explore`, so that the range holds
            the error of the section too. A survey or a file is
            inverted first. A table with ``x``, ``depth`` and
            ``resistivity`` is a section from another program. It can
            also have a ``chargeability`` (mV/V).
        samples : str, path-like or DataFrame, optional
            Water contents measured in boreholes: ``x`` and ``depth``
            (m), and ``water_content``, a fraction of the volume.
            ``site`` is the name of the borehole.
        topography : str, path-like or DataFrame, optional
            For one file, or for a table: ``x`` and ``elevation`` (m)
            of the ground.
        %(columns)s
        %(sheet)s

        Returns
        -------
        WaterContent
            The fitted object.
        """
        if self.water_resistivity is None:
            raise ValidationError(
                "Give `water_resistivity`, the resistivity of the "
                "leachate or of the water in the ground (ohm.m). It "
                "is 10 000 divided by its conductivity in µS/cm."
            )
        ranges = {
            name: _check_range(name, getattr(self, name))
            for name in ("water_resistivity", "factor", "exponent")
        }
        warm = read_temperature(self.temperature)
        log: list[str] = []
        self._line = line = read_one(
            data,
            "",
            log,
            topography=topography,
            columns=columns,
            sheet=sheet,
        )
        random = check_random_state(self.random_state)
        self._sections = line.drawn.get(
            "resistivity", line.resistivity[None]
        )
        self._charges = self._read_charges(line, ranges, log)
        if len(self._sections) == 1:
            log.append(
                "The range holds the error of the law, and not that "
                "of the section. Call explore() on the ERT first."
            )
        with current_tracker().stage("water content"):
            self._laws = self._draw(
                ranges, self.n_draws * _TRIED, random
            )
            self._depth_factor = _Warm(warm, line.depth)
            self.samples_ = None
            chance = np.ones(len(self._laws))
            if samples is not None:
                self.samples_ = read_samples(samples, line, log)
                chance = self._compare(self.samples_, log)
            kept = _pick(chance, self.n_draws, random)
            self._keep(self._laws.iloc[kept])
        self._explain(log)
        return self._finish(log)

    def _read_charges(
        self,
        line: Line,
        ranges: dict[str, tuple[float, float]],
        log: list[str],
    ) -> NDArray | None:
        """Return the chargeability of each section, if it is used."""
        if self.polarization_ratio is None:
            return None
        name = "polarization_ratio"
        ranges[name] = _check_range(name, self.polarization_ratio)
        if "chargeability" in line.more:
            best = line.more["chargeability"][None]
            return line.drawn.get("chargeability", best) / 1000
        del ranges[name]
        if "phase" in line.more:
            log.append(
                "The phase is not used. Give a chargeability (mV/V) "
                "to take away the current along the grains."
            )
        return None

    def _draw(
        self,
        ranges: dict[str, tuple[float, float]],
        count: int,
        random: np.random.RandomState,
    ) -> pd.DataFrame:
        """Draw laws, each with a section and a temperature."""
        laws = {
            name: np.exp(random.uniform(*np.log(ends), count))
            for name, ends in ranges.items()
        }
        laws["warm"] = random.uniform(size=count)
        laws["section"] = random.randint(
            len(self._sections), size=count
        )
        return pd.DataFrame(laws)

    def _answer(self, laws: pd.DataFrame, blocks: Any) -> NDArray:
        """Return the content of the blocks, one law in each row."""
        rho = self._sections[laws["section"].to_numpy()][:, blocks]
        water = self._depth_factor(laws["warm"].to_numpy(), blocks)
        water = water * laws["water_resistivity"].to_numpy()[:, None]
        size = laws["factor"].to_numpy()[:, None] * water / rho
        size = size * self._share(laws, blocks)
        out = size ** (1 / laws["exponent"].to_numpy()[:, None])
        return np.minimum(out, self.largest)

    def _share(self, laws: pd.DataFrame, blocks: Any) -> Any:
        """Return the part of the current that the water carries."""
        if self._charges is None:
            return 1.0
        section = laws["section"].to_numpy()
        ratio = laws["polarization_ratio"].to_numpy()[:, None]
        surface = self._charges[section][:, blocks] / ratio
        return np.clip(1 - surface, 0, 1)

    def _compare(
        self, samples: pd.DataFrame, log: list[str]
    ) -> NDArray:
        """Return how well each law agrees with the samples."""
        found = self._answer(self._laws, samples["block"].to_numpy())
        chance, error = weigh(
            found, samples["water_content"], self.sample_error
        )
        if error > 1.2 * self.sample_error:
            log.append(
                "No law explains the samples better than "
                f"{error:.2f}, so this error is used. Clay, metal, or "
                "a water that changes from place to place can be the "
                "reason."
            )
        real = 1 / np.sum(chance**2)
        if real < _FEWEST:
            log.append(
                f"Only {real:.0f} laws agree with the samples, so the "
                "range is not sure. Give wider ranges for `factor`, "
                "`exponent` and `water_resistivity`."
            )
        return chance

    def _keep(self, laws: pd.DataFrame) -> None:
        """Keep these laws, and write the tables."""
        line = self._line
        self._kept = laws.reset_index(drop=True)
        self._contents = self._answer(self._kept, slice(None))
        low, middle, high = np.percentile(
            self._contents, _SPAN, axis=0
        )
        self.table_ = pd.DataFrame(
            {
                "x": line.x,
                "depth": line.depth,
                "elevation": line.elevation,
                "resistivity": line.resistivity,
                "water_content": middle,
                "low": low,
                "high": high,
            }
        )
        names = [
            name for name in laws if name not in ("warm", "section")
        ]
        self.law_ = pd.DataFrame(
            np.percentile(laws[names], _SPAN, axis=0).T,
            index=names,
            columns=_ENDS,
        )
        self._area = areas(line)
        everything = np.ones(len(line.x), dtype=bool)
        self.mean_ = self._sum(everything).loc["mean"]
        self.water_content_ = float(self.mean_["median"])
        self.n_blocks_ = len(line.x)
        self.n_samples_ = 0
        if self.samples_ is not None:
            self.n_samples_ = len(self.samples_)
            at = self.samples_["block"]
            for name in ("water_content", "low", "high"):
                there = self.table_[name].to_numpy()[at]
                new = "found" if name == "water_content" else name
                self.samples_[new] = there

    def _explain(self, log: list[str]) -> None:
        dry = (self._contents <= 0).mean(axis=0) > _SPAN[0] / 100
        if dry.any():
            log.append(
                f"In {dry.mean():.0%} of the blocks, the grains could "
                "carry all the current. The low end is 0 there, which "
                "means not known. Samples help."
            )
        full = (self._contents >= self.largest).mean(axis=0) > 0.5
        if full.mean() > 0.02:
            log.append(
                f"{full.mean():.0%} of the blocks conduct more than a "
                f"ground full of this water (`largest`, "
                f"{self.largest:g}). The water conducts better there, "
                "or clay or metal conducts too."
                + (
                    ""
                    if self._charges is not None
                    else " A chargeability would tell."
                )
            )
        if self.samples_ is None:
            log.append(
                "No sample checks the law. A few water contents from "
                "one borehole make the range much smaller."
            )

    def zone(
        self,
        x: tuple[float, float] | None = None,
        depth: tuple[float, float] | None = None,
    ) -> pd.DataFrame:
        """Return the water of a zone.

        Parameters
        ----------
        x, depth : (float, float), optional
            Limits of the zone (m). By default, the whole section.

        Returns
        -------
        DataFrame
            ``low``, ``median`` and ``high`` of three numbers:
            ``mean``, the mean water content; ``height``, the water as
            a layer (m), which is the volume below each square meter;
            and ``volume``, for each meter across the line (m3).
        """
        self._check_fitted()
        line = self._line
        inside = np.ones(len(line.x), dtype=bool)
        for ends, place in ((x, line.x), (depth, line.depth)):
            if ends is not None:
                inside &= (place >= ends[0]) & (place <= ends[1])
        if not inside.any():
            raise ValidationError(
                "The section has no block in this zone. It goes from "
                f"{line.x.min():g} to {line.x.max():g} m, down to "
                f"{line.depth.max():.3g} m."
            )
        return self._sum(inside)

    def _sum(self, inside: NDArray) -> pd.DataFrame:
        area = self._area[inside]
        volume = self._contents[:, inside] @ area
        columns = np.unique(self._line.x[inside])
        width = len(columns) * self._line.step
        rows = {
            "mean": volume / area.sum(),
            "height": volume / width,
            "volume": volume,
        }
        return pd.DataFrame(
            {n: np.percentile(v, _SPAN) for n, v in rows.items()},
            index=_ENDS,
        ).T

    def check_samples(self) -> pd.DataFrame:
        """Hide each borehole in turn, and predict its samples.

        Returns
        -------
        DataFrame
            One row for each borehole: its number of ``samples``, the
            mean water content that was ``measured`` and ``found``,
            the usual ``error`` of one sample, and ``inside``: the
            part of the samples inside of the range (%).
            ``frame.attrs`` has the ``error`` and ``inside`` of all of
            them.

        Notes
        -----
        The range is for a block. A sample is much smaller, so its
        ``sample_error`` is added before the comparison.
        """
        self._check_fitted()
        if self.samples_ is None:
            raise ValidationError(
                "This water content was found without samples. Give "
                "them: fit(data, samples=...)."
            )
        table = self.samples_
        sites = list(dict.fromkeys(table["site"]))
        if len(sites) < 2:
            raise ValidationError(
                "One borehole can not be hidden, because nothing is "
                "left to learn from. Give two or more."
            )
        found = self._answer(self._laws, table["block"].to_numpy())
        measured = table["water_content"].to_numpy()
        random = check_random_state(self.random_state)
        rows, wrong, good = [], [], []
        for site in sites:
            here = (table["site"] == site).to_numpy()
            chance, error = weigh(
                found[:, ~here], measured[~here], self.sample_error
            )
            kept = _pick(chance, self.n_draws, random)
            guess = found[kept][:, here]
            middle = np.median(guess, axis=0)
            guess = guess + random.normal(0, error, guess.shape)
            low, high = np.percentile(guess, _SPAN[::2], axis=0)
            wrong.append(middle - measured[here])
            good.append(
                (low <= measured[here]) & (measured[here] <= high)
            )
            rows.append(
                {
                    "site": site,
                    "samples": int(here.sum()),
                    "measured": measured[here].mean(),
                    "found": middle.mean(),
                    "error": _rms(wrong[-1]),
                    "inside": 100 * good[-1].mean(),
                }
            )
        out = pd.DataFrame(rows).set_index("site")
        out.attrs = {
            "error": _rms(np.concatenate(wrong)),
            "inside": float(100 * np.concatenate(good).mean()),
        }
        return out

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str | Sequence[str] = "water_content",
        ax: Axes | Sequence[Axes] | None = None,
        *,
        smooth: float = 0.7,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes | Figure:
        """Draw the water content under the line.

        Parameters
        ----------
        kind : str or list of str, default="water_content"
            ``"water_content"``, ``"low"``, ``"high"`` or
            ``"resistivity"``. Give a list to draw several of them.
            ``"all"`` draws the resistivity, then the two ends and the
            median.
        ax : matplotlib Axes or sequence of them, optional
            Axes to draw on, one for each view. New ones are created
            by default.
        smooth : float, default=0.7
            How far each point spreads, in number of points. 0 joins
            the points without smoothing. ``table_`` does not change.
        title : str, optional
            Name of the line on the figure.
        %(stations)s

        Returns
        -------
        matplotlib Axes for one view, Figure for several
        """
        from ._plot import draw

        self._check_fitted()
        name = self._line.name if title is None else title
        return draw(
            self._line,
            self.table_,
            self.samples_,
            kind,
            ax,
            name=name,
            smooth=smooth,
            stations=stations,
        )


class _Warm:
    """Effect of the temperature on the water of each block."""

    def __init__(self, known: tuple, depth: NDArray) -> None:
        self._low, self._high = (
            at_depth(known, depth, place) for place in (0, 1)
        )

    def __call__(self, place: NDArray, blocks: Any) -> NDArray:
        low, high = self._low[blocks], self._high[blocks]
        return factor(low + place[:, None] * (high - low))


def areas(line: Line) -> NDArray:
    """Return the area of the block of each point (m2)."""
    if line.area is not None:
        return line.area
    number, middle = line.rows
    ends = np.concatenate(
        [[0], (middle[1:] + middle[:-1]) / 2, [2 * middle[-1]]]
    )
    ends[-1] -= ends[-2]
    height = np.diff(ends)
    return line.step * height[np.searchsorted(number, line.row)]


def _pick(
    chance: NDArray, count: int, random: np.random.RandomState
) -> NDArray:
    return random.choice(len(chance), count, p=chance / chance.sum())


def _rms(values: NDArray) -> float:
    return float(np.sqrt(np.mean(values**2)))


def _check_range(name: str, value: Any) -> tuple[float, float]:
    try:
        ends = np.atleast_1d(np.asarray(value, dtype=float))
    except (TypeError, ValueError):
        ends = np.array([])
    if (
        ends.shape not in ((1,), (2,))
        or not np.isfinite(ends).all()
        or ends[0] <= 0
        or ends[0] > ends[-1]
    ):
        raise ValidationError(
            f"`{name}` must be a number above 0, or the lowest and "
            f"the highest value, such as (1, 2), got {value!r}."
        )
    return float(ends[0]), float(ends[-1])
