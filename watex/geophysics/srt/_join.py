from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator

from ...api.docs import SHARED_DOCS
from ...api.typing import NDArray, Stations
from ...compat.sklearn import POSITIVE, check_params
from ...decorators import with_docs
from ...exceptions import SurveyError, ValidationError
from ...plotting import plot_section
from ..ert import ERT
from ..ert._rock import _deepest
from ._section import SRT

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: Number, name and color of each kind of ground.
KINDS = {
    "loose, conductive": "#7fb3d5",
    "loose, resistive": "#f5d98b",
    "hard, conductive": "#c0705a",
    "hard, resistive": "#8c8c8c",
}
# From this ratio, the two methods see two different limits.
_APART = 1.3
# Parts of the depth on each side of it, when two methods or only one
# see the rock. Measured on simulated grounds: a weathered rock makes
# both methods too shallow, so there is more doubt under than over.
# See docs/scripts/check_refraction.py.
_OVER, _UNDER = (1.15, 1.25), (1.3, 1.3)
# Least part of the longer line that both must cover.
_COMMON = 0.3


class JoinedSection:
    """Resistivity and velocity of the same ground.

    You get one from :func:`~watex.join_sections`.

    Attributes
    ----------
    rock_ : DataFrame
        For each place ``x`` of the refraction line: the depth of the
        rock from ``refraction`` and from ``ert`` (m), and if they
        ``agree``. ``depth`` is then the middle of the two, with
        ``low`` and ``high``. Where only one method sees the rock, it
        gives the depth, with a wider range. Where they do not agree,
        the depth is missing.
    ground_ : DataFrame
        One row for each block that both methods see: ``x``,
        ``depth``, ``elevation`` (m), ``velocity`` (m/s),
        ``resistivity`` (ohm.m) and ``kind``.
    velocity_, resistivity_ : float
        Limits between loose and hard (m/s), and between conductive
        and resistive (ohm.m).
    fit_log_ : list of str
        What WATex decided, and what to check.
    """

    def __init__(
        self,
        ert: ERT,
        srt: SRT,
        rock: pd.DataFrame,
        ground: pd.DataFrame,
        limits: tuple[float, float],
        log: list[str],
    ) -> None:
        self._ert, self._srt = ert, srt
        self.rock_, self.ground_ = rock, ground
        self.velocity_, self.resistivity_ = limits
        self.fit_log_ = log

    @property
    def log(self) -> str:
        """The decisions of WATex, one on each line."""
        return "\n".join(self.fit_log_)

    def summary(self) -> pd.DataFrame:
        """Return the part of the section that each kind covers.

        Returns
        -------
        DataFrame
            One row for each kind: ``part`` of the section (%), and
            the usual ``velocity`` (m/s) and ``resistivity`` (ohm.m).
        """
        table = self.ground_
        group = table.groupby("kind")
        out = group[["velocity", "resistivity"]].median()
        area = group["area"].sum()
        out.insert(0, "part", 100 * area / area.sum())
        return out.reindex([k for k in KINDS if k in out.index])

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        ax: Axes | None = None,
        *,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes:
        """Draw the kinds of ground, and the top of the rock.

        Parameters
        ----------
        %(ax)s
        title : str, optional
            Name of the line.
        %(stations)s

        Returns
        -------
        matplotlib Axes
        """
        srt = self._srt
        blocks, mesh = srt.blocks_, srt.mesh_
        values = np.full(len(srt.section_), np.nan)
        number = {kind: i for i, kind in enumerate(KINDS)}
        values[self.ground_.index] = self.ground_["kind"].map(number)
        side, row = np.meshgrid(blocks.x, blocks.depth)
        options = {}
        if np.ptp(mesh.elevation) > 0:
            options["ground"] = mesh.x, mesh.elevation
        name = title or srt._name or self._ert._name
        text = "Kinds of ground and top of the rock"
        place = srt.section_["x"].to_numpy()
        # Under the known blocks there is nothing to draw.
        down = np.tile(row[1:, :1], len(blocks.x) - 1).ravel()
        known = np.isfinite(values)
        ax = plot_section(
            ax,
            place,
            srt.section_["depth"].to_numpy(),
            values,
            np.arange(len(KINDS) - 1) + 0.5,
            label="Kind of ground",
            title=f"{name}: {text}" if name else text,
            electrodes=srt.survey_.stations,
            zone=(place[known], down[known]),
            grid=(side, mesh.height(side, row)),
            stations=stations,
            classes=tuple(KINDS.items()),
            **options,
        )
        rock = self.rock_
        height = np.interp(rock["x"], mesh.x, mesh.elevation)
        for column, style in (("refraction", "-"), ("ert", "--")):
            ax.plot(
                rock["x"],
                height - rock[column],
                style,
                color="black",
                lw=1.6,
                label="refraction" if column != "ert" else "ERT",
            )
        ax.legend(
            title="Top of the rock",
            loc="lower right",
            fontsize="small",
            title_fontsize="small",
        )
        return ax

    def __repr__(self) -> str:
        known = self.rock_["depth"].dropna()
        text = (
            f"rock at {known.median():.1f} m"
            if len(known)
            else "no common rock"
        )
        return f"JoinedSection({len(self.ground_)} blocks, {text})"


def join_sections(
    ert: ERT,
    srt: SRT,
    *,
    velocity: float | None = None,
    resistivity: float | None = None,
    from_depth: float = 0.0,
) -> JoinedSection:
    """Read a resistivity and a velocity section together.

    Each method can be wrong alone. Clay and water conduct like a
    weathered rock, and a dry sand resists like a rock; but the wave
    is slow in all of them, and fast only in what is hard. Where both
    find the rock at the same depth, it is surer.

    Parameters
    ----------
    ert : ERT
        Fitted resistivity section. ``style="sharp"`` finds the rock
        better.
    srt : SRT
        Fitted velocity section of the same line. The distances of
        both must start at the same place.
    velocity : float, optional
        Limit between loose and hard (m/s). By default, that of
        :meth:`SRT.find_rock`.
    resistivity : float, optional
        Limit between conductive and resistive (ohm.m). By default,
        that of :meth:`ERT.find_rock`.
    from_depth : float, default=0
        Look for the rock only deeper than this (m).

    Returns
    -------
    JoinedSection

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_refraction(24, spacing=5)
    >>> mesh = wx.Mesh2D.from_stations(plan.stations, depth=30)
    >>> speed = mesh.fill(500)
    >>> speed[mesh.box(depth=(8, 99))] = 3000
    >>> times = wx.simulate_arrivals(plan, mesh, speed, random_state=0)
    >>> array = wx.make_survey("dipole_dipole", n_electrodes=32)
    >>> mesh = wx.Mesh2D.from_survey(array)
    >>> rho = mesh.fill(2000)
    >>> rho[mesh.box(depth=(0, 8))] = 60
    >>> line = wx.Ground2D(mesh, rho).simulate(array, random_state=0)
    >>> ert = wx.ERT(style="sharp").fit(line)
    >>> both = wx.join_sections(ert, wx.SRT().fit(times))
    >>> bool(6 < both.rock_["depth"].median() < 10)
    True
    """
    for name, model, kind in (("ert", ert, ERT), ("srt", srt, SRT)):
        if not isinstance(model, kind):
            raise ValidationError(
                f"`{name}` must be a fitted {kind.__name__}."
            )
        model._check_fitted()
    check_params(
        {
            "velocity": [*POSITIVE, None],
            "resistivity": [*POSITIVE, None],
        },
        {"velocity": velocity, "resistivity": resistivity},
    )
    _check_places(ert, srt)
    log: list[str] = []
    wave = srt.find_rock(velocity, from_depth=from_depth)
    speed = wave.attrs["velocity"]
    x = wave["x"].to_numpy()
    first = wave["depth"].to_numpy()
    try:
        found = ert.find_rock(resistivity, from_depth=from_depth)
        limit = found.attrs["resistivity"]
        known = found.dropna(subset=["depth"])
        second = _follow(
            x, known["x"].to_numpy(), known["depth"].to_numpy()
        )
    except SurveyError as error:
        log.append(f"ERT does not find the rock: {error}")
        limit = float(np.median(ert.section_["resistivity"]))
        second = np.full(len(x), np.nan)
    rock = _join_depths(x, first, second, log)
    rock.insert(1, "elevation", np.nan)
    ground = np.interp(x, srt.mesh_.x, srt.mesh_.elevation)
    rock["elevation"] = ground - rock["depth"]
    table = _find_kinds(ert, srt, speed, limit)
    log.append(
        f"Hard ground is faster than {speed:.0f} m/s, and resistive "
        f"ground is above {limit:.0f} ohm.m."
    )
    return JoinedSection(ert, srt, rock, table, (speed, limit), log)


def _check_places(ert: ERT, srt: SRT) -> None:
    """Refuse two lines that are not at the same place."""
    one, two = ert.survey_.stations, srt.survey_.stations
    common = min(one.max(), two.max()) - max(one.min(), two.min())
    longest = min(np.ptp(one), np.ptp(two))
    if common < _COMMON * longest:
        raise SurveyError(
            f"The ERT line goes from {one.min():g} to "
            f"{one.max():g} m, and the refraction line from "
            f"{two.min():g} to {two.max():g} m. Use the same start "
            "for both."
        )


def _follow(x: NDArray, place: NDArray, depth: NDArray) -> NDArray:
    """Return the depth between known places that are close."""
    if len(place) < 2:
        return np.full(len(x), np.nan)
    out = np.interp(x, place, depth, left=np.nan, right=np.nan)
    near = np.abs(x[:, None] - place).min(axis=1)
    return np.where(
        near <= 1.5 * np.median(np.diff(place)), out, np.nan
    )


def _join_depths(
    x: NDArray, first: NDArray, second: NDArray, log: list[str]
) -> pd.DataFrame:
    """Return one depth from two, where they agree."""
    pair = np.isfinite(first) & np.isfinite(second)
    with np.errstate(divide="ignore", invalid="ignore"):
        apart = np.abs(np.log(first / second))
    agree = pair & ~(apart > np.log(_APART))
    alone = np.isfinite(first) ^ np.isfinite(second)
    depth = np.where(
        agree, np.sqrt(first * second), np.fmax(first, second)
    )
    depth = np.where(agree | alone, depth, np.nan)
    over = np.where(agree, *_OVER)
    under = np.where(agree, *_UNDER)
    rock = pd.DataFrame(
        {
            "x": x,
            "depth": depth,
            "low": np.where(
                agree | alone, np.fmin(first, second) / over, np.nan
            ),
            "high": np.where(
                agree | alone, np.fmax(first, second) * under, np.nan
            ),
            "refraction": first,
            "ert": second,
            "agree": agree,
        }
    )
    if pair.any():
        part = agree.sum() / pair.sum()
        log.append(
            f"The two methods give the same depth in {part:.0%} of "
            "the places where both find a rock."
        )
        if part < 0.5:
            deeper = np.median((second - first)[pair]) > 0
            log.append(
                "They see two different limits. ERT is "
                + (
                    "deeper: the top of the hard ground can be "
                    "weathered, wet, or at the water level."
                    if deeper
                    else "shallower: there can be a dry and loose "
                    "layer over the rock."
                )
            )
    return rock


def _find_kinds(
    ert: ERT, srt: SRT, speed: float, limit: float
) -> pd.DataFrame:
    """Give a kind to each block that both methods see."""
    table = srt.section_
    section = ert.section_
    place = section[["x", "depth"]].to_numpy()
    value = np.log(section["resistivity"].to_numpy())
    # The first row goes up to the ground.
    top = place[:, 1] <= np.median(place[: len(ert.blocks_.x) - 1, 1])
    place = np.vstack([place, place[top] * [1, 0]])
    value = np.append(value, value[top])
    rho = np.exp(
        LinearNDInterpolator(place, value, rescale=True)(
            table[["x", "depth"]].to_numpy()
        )
    )
    seen = table["depth"] <= _deepest(ert, table["x"].to_numpy())
    good = table["seen"] & seen & np.isfinite(rho)
    hard, resistive = table["velocity"] > speed, rho > limit
    names = np.array(list(KINDS))
    blocks = srt.blocks_
    area = np.outer(np.diff(blocks.depth), np.diff(blocks.x)).ravel()
    out = table[["x", "depth", "elevation", "velocity"]].assign(
        resistivity=rho,
        kind=names[2 * hard.to_numpy() + resistive],
        area=area,
    )
    return out[good]
