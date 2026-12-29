"""What several statistics share: quantities, groups, neighbours."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..plotting import fit_log_axis
from ..processing._work import Option, Work
from ._registry import VALUES

LINES = ("line", "spectral", "recordings")
SPECTRAL = ("spectral", "recordings")
#: What the instrument writes beside the values, if the file has it.
INSTRUMENT = {
    "current": "Current (mA)",
    "voltage": "Voltage (mV)",
    "contact": "Contact resistance (kohm)",
    "deviation": "Deviation of the stacks (%)",
    "ip_deviation": "Deviation of the chargeability (mV/V)",
    "stack": "Number of stacks",
    "sp": "Self-potential (mV)",
}
#: What a figure can put on an axis.
QUANTITIES = {
    **VALUES,
    "depth": "Pseudo-depth or AB/2 (m)",
    "position": "Distance (m)",
    "spacing": "Length of MN (m)",
    "geometric_factor": "Geometric factor (m)",
    "neighbours": "Difference from the neighbours (%)",
    **INSTRUMENT,
}
#: Residuals over this many usual ones are suspicious.
LIMIT = 5.0
#: 1.4826 median(|x|) is the deviation of a normal distribution.
MAD = 1.4826
_FEWEST = 8
_POSITIVE = (
    *("resistivity", "resistance", "error", "phase_error", "depth"),
    *("spacing", "geometric_factor", "neighbours", "current"),
    *("voltage", "contact", "deviation"),
    *("chargeability_error", "ip_deviation"),
)


def pick(
    name: str,
    title: str,
    names: Mapping[str, str],
    default: str,
    tip: str = "",
) -> Option:
    """Return an option that chooses one quantity."""
    return Option(
        name, title, default, "choice", choices=names, tip=tip
    )


def quantity(work: Work, name: str) -> NDArray[np.float64]:
    """Return one quantity for every row, rejected ones too."""
    if name in work.table and name != "use":
        return work.table[name].to_numpy(dtype=float)
    if name == "neighbours":
        return compare(work).percent
    if work.is_line and name in ("position", "depth"):
        place = work.survey().pseudo_position()
        return place[{"position": "x"}.get(name, name)].to_numpy()
    if work.is_line and name == "geometric_factor":
        return np.abs(work.survey().geometric_factor)
    if work.is_line and name == "spacing":
        return (work.table["m"] - work.table["n"]).abs().to_numpy()
    if work.kind == "profile" and name == "position":
        return work.table["station"].to_numpy(dtype=float)
    if work.kind == "sounding" and name == "depth":
        return work.table["ab2"].to_numpy(dtype=float)
    if work.kind == "sounding" and name == "spacing":
        return 2 * work.table["mn2"].to_numpy(dtype=float)
    raise ValidationError(f"These data have no {name}.")


def known_quantities(work: Work) -> list[str]:
    """Return the quantities that these data have."""
    names = [n for n in VALUES if n in work.table]
    if work.is_line:
        names += ["depth", "position", "spacing", "geometric_factor"]
    elif work.kind == "sounding":
        names += ["depth", "spacing"]
    else:
        names += ["position"]
    if enough(work):
        names.append("neighbours")
    return names + [n for n in INSTRUMENT if n in work.table]


def first_known(work: Work, *names: str) -> str:
    """Return the first of these quantities that the data have."""
    known = known_quantities(work)
    for name in names:
        if name in known:
            return name
    raise ValidationError(f"These data have no {names[0]}.")


def is_log(name: str, values: NDArray) -> bool:
    """Say if a quantity is easier to read on a logarithmic axis."""
    good = values[np.isfinite(values)]
    if name not in _POSITIVE or not good.size or good.min() <= 0:
        return False
    return bool(good.max() > 5 * good.min())


def set_axis(
    axis: Any, name: str, values: Any, look: Any, text: str = ""
) -> None:
    """Write the name of an axis and choose its scale."""
    values = np.ravel(np.asarray(values, dtype=float))
    if is_log(name, values):
        fit_log_axis(axis, values[np.isfinite(values)])
    axis.set_label_text(look.say(text or QUANTITIES[name]))


def label_of(work: Work, name: str) -> str:
    """Return the text of an axis for these data."""
    if name != "depth":
        return QUANTITIES[name]
    sounding = work.kind == "sounding"
    return "AB/2 (m)" if sounding else "Pseudo-depth (m)"


# -- groups --------------------------------------------------------


def patterns(rows: NDArray) -> tuple[NDArray, NDArray]:
    """Return the shape of each array, and where it stands.

    Two measurements have the same shape if one is the other moved
    along the line. ``rows`` has the numbers of the electrodes, so
    surveyed places do not change the shapes.
    """
    far = rows < 0
    start = np.where(far, 10**6, rows).min(axis=1)
    # A far electrode does not move.
    shape = np.where(far, -(10**6), rows - start[:, None])
    _, number = np.unique(shape, axis=0, return_inverse=True)
    return number.ravel(), start


def split(
    values: NDArray, most: int = 12
) -> list[tuple[float, NDArray]]:
    """Return groups of rows with the same value, or a close one."""
    known = np.isfinite(values)
    if not known.any():
        return []
    single = np.unique(np.round(values[known], 2))
    if len(single) > most:
        parts = max(1, min(most - 2, int(known.sum()) // 4))
        ends = np.unique(
            np.quantile(values[known], np.linspace(0, 1, parts + 1))
        )
        number = np.searchsorted(ends[1:-1], values, side="right")
        keys = range(len(ends) - 1)
    else:
        number, keys = np.round(values, 2), single
    out = []
    for key in keys:
        rows = known & (number == key)
        if rows.any():
            out.append((float(np.median(values[rows])), rows))
    return out


# -- neighbours ----------------------------------------------------


@dataclass(frozen=True)
class Neighbours:
    """Each value against what its neighbours announce.

    ``residual`` is a difference of logarithms if ``log``. ``usual``
    is the usual size of the residuals, and ``around`` that of the
    residuals near each measurement.
    """

    expected: NDArray
    residual: NDArray
    around: NDArray
    usual: float
    log: bool
    wrong: NDArray

    @property
    def percent(self) -> NDArray:
        """Difference in percent of the expected value."""
        if self.log:
            return 100 * np.expm1(np.abs(self.residual))
        size = np.maximum(np.abs(self.expected), 1e-12)
        return 100 * np.abs(self.residual) / size

    @property
    def usual_percent(self) -> float:
        """Usual difference: that of 2 in 3 measurements."""
        usual = MAD * np.nanmedian(np.abs(self.residual))
        if self.log:
            return float(100 * np.expm1(usual))
        size = np.nanmedian(np.abs(self.expected))
        return float(100 * usual / max(size, 1e-12))

    def suspects(self, limit: float = LIMIT) -> NDArray[np.bool_]:
        """Return the measurements that stand alone.

        Where the ground changes fast, all the residuals are large, so
        a measurement is also compared with those around it.
        """
        usual = np.fmax(self.around, self.usual)
        with np.errstate(invalid="ignore"):
            far = np.abs(self.residual) > limit * usual
        return far | self.wrong


def enough(work: Work, column: str = "resistivity") -> bool:
    """Say if there are neighbours to compare with."""
    if column not in work.table or work.is_buried:
        return False
    values = work.table[column].to_numpy(dtype=float)
    good = work.use & np.isfinite(values)
    if column in ("resistivity", "resistance"):
        good &= values > 0
    return int(good.sum()) >= _FEWEST


def compare(work: Work, column: str = "resistivity") -> Neighbours:
    """Compare each value with a plane through its neighbours.

    The plane is fitted without the value itself, and a neighbour that
    disagrees with the others counts less (Tukey's biweight). It lies
    in distance and pseudo-depth for a line, and in distance or AB/2
    for a profile or a sounding.
    """
    if not enough(work, column):
        raise ValidationError(
            f"This needs {_FEWEST} measurements of {column} or more."
        )
    if column == "resistance" and work.is_line:
        # A resistance depends first on the places of the electrodes.
        near = compare(work)
        factor = np.abs(work.survey().geometric_factor)
        return replace(near, expected=near.expected / factor)
    values = work.table[column].to_numpy(dtype=float)
    log = column in ("resistivity", "resistance")
    wrong = np.zeros(len(values), dtype=bool)
    shown = np.where(work.use, values, np.nan)
    if log:
        wrong = work.use & (values <= 0)
        positive = np.where(shown > 0, shown, np.nan)
        shown = np.log(positive)
    count = 12 if work.is_line else 6
    expected, residual, near = _fit_planes(_places(work), shown, count)
    # Rounded values of a uniform ground have no spread at all.
    least = 0.02 if log else 0.02 * np.nanmedian(np.abs(shown))
    usual = max(MAD * float(np.nanmedian(np.abs(residual))), least)
    return Neighbours(
        np.exp(expected) if log else expected,
        residual,
        near,
        usual,
        log,
        wrong,
    )


def _places(work: Work) -> NDArray:
    """Return places where one is the distance of near neighbours."""
    if work.kind == "sounding":
        return np.log(work.table["ab2"].to_numpy(float))[:, None]
    if work.kind == "profile":
        return work.table["station"].to_numpy(float)[:, None]
    survey = work.survey()
    place = survey.pseudo_position()
    step = survey.spacing
    return np.column_stack(
        [place["x"] / step, 6 * np.log(place["depth"])]
    )


def _fit_planes(
    places: NDArray, values: NDArray, count: int
) -> tuple[NDArray, NDArray, NDArray]:
    good = np.isfinite(values)
    place, value = places[good], values[good]
    size = len(value)
    count = min(count, size - 1)
    away, near = cKDTree(place).query(place, k=count + 1)
    own = near == np.arange(size)[:, None]
    # Among many repeats, a point can be missing from its own list.
    own[~own.any(axis=1), -1] = True
    near = near[~own].reshape(size, count)
    away = away[~own].reshape(size, count)
    reach = np.maximum(away.max(axis=1, keepdims=True), 1e-9)
    close = 1 / (1 + (2 * away / reach) ** 2)
    base = np.concatenate(
        [
            np.ones((size, count, 1)),
            (place[near] - place[:, None]) / reach[..., None],
        ],
        axis=2,
    )
    aim = value[near]
    # The slopes stay finite when all the neighbours are on one side.
    hold = 1e-3 * np.eye(base.shape[2])
    hold[0, 0] = 1e-9
    left = aim - np.median(aim, axis=1, keepdims=True)
    for turn in range(6):
        spread = MAD * np.median(np.abs(left), axis=1, keepdims=True)
        ratio = np.abs(left) / np.maximum(spread, 1e-6)
        if turn < 3:
            trust = 1 / np.maximum(1, ratio / 1.5)
        else:
            trust = np.clip(1 - (ratio / 4.7) ** 2, 0, 1) ** 2 + 1e-6
        weight = close * trust
        normal = np.einsum("nk,nki,nkj->nij", weight, base, base)
        normal += hold * weight.sum(axis=1)[:, None, None]
        inverse = np.linalg.inv(normal)
        solve = np.einsum("nij,nkj,nk->nik", inverse, base, weight)
        plane = np.einsum("nik,nk->ni", solve, aim)
        left = aim - np.einsum("nki,ni->nk", base, plane)
    # The error of the plane adds to that of the value.
    share = np.sqrt(1 + (solve[:, 0] ** 2).sum(axis=1))
    found = (value - plane[:, 0]) / share
    around = MAD * np.median(np.abs(found[near]), axis=1)
    out = []
    for part in (plane[:, 0], found, around):
        full = np.full(len(values), np.nan)
        full[good] = part
        out.append(full)
    return out[0], out[1], out[2]


# -- several frequencies --------------------------------------------


def read_spectra(work: Work) -> dict[str, NDArray]:
    """Return frequency, resistance and phase of each measurement."""
    if work.kind == "spectral":
        return work.spectra
    from ..processing import SpreadSpectrumProcessor

    found = SpreadSpectrumProcessor().fit(work.recordings)
    survey = found.spectral_survey_
    return {
        "frequency": survey.frequency,
        "resistance": survey.resistance,
        "phase": survey.phase,
    }


def roughness(work: Work) -> tuple[NDArray, dict[str, NDArray]]:
    """Return how far each phase is from a smooth spectrum (mrad).

    The phase of a ground changes slowly with the frequency, so each
    value is compared with the line between the two beside it.
    """
    spectra = read_spectra(work)
    band, phase = np.log(spectra["frequency"]), spectra["phase"]
    out = np.full(phase.shape, np.nan)
    if len(band) >= 3:
        part = (band[1:-1] - band[:-2]) / (band[2:] - band[:-2])
        middle = phase[:, :-2] * (1 - part) + phase[:, 2:] * part
        share = np.sqrt(1 + part**2 + (1 - part) ** 2)
        out[:, 1:-1] = np.abs(phase[:, 1:-1] - middle) / share
    return out, spectra


def number(value: float) -> str:
    """Write a number with three digits."""
    return f"{value:.3g}" if abs(value) < 1000 else f"{value:.0f}"


def frame(rows: list[dict[str, Any]], index: str) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index(index)
