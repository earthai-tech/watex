"""What a whole profile can mean: every anomaly, and the zones."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ...api.docs import SHARED_DOCS
from ...api.typing import NDArray
from ...compat.sklearn import validate_params
from ...decorators import with_docs
from ...utils.validation import short
from ._line import RULES

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._profiling import ResistivityProfiling

# Fewest stations of a zone, and largest number of zones.
_SHORT, _MOST_ZONES = 3, 8
# Two places this near in resistivity are equal in practice.
_EQUAL = 1.15
# What a new zone must earn. 2 is the usual criterion, but where to
# cut is also chosen, so it finds zones in pure noise.
_PENALTY = 3.5

_TYPES = {
    "EC": "a wide conductive zone, such as a thick weathering",
    "CB2P": "a contact between two kinds of ground",
    "NC": "a narrow conductive zone, such as a fracture",
    "CP": "a wide and weak low, such as a clay cover",
}


@dataclass(frozen=True)
class ProfileInterpretation:
    """What a whole profile can mean.

    :meth:`watex.ResistivityProfiling.interpret` makes it.

    Attributes
    ----------
    anomalies : DataFrame
        One row for each conductive anomaly, the most conductive
        first: its station, limits, shape, type and ``sfi``, how many
        times it is under the ``background`` (``contrast``), whether
        drilling is possible (``free``) and whether the line shows
        both sides of it (``complete``).
    zones : DataFrame
        Parts of the line with nearly the same resistivity. Each limit
        between two of them can be a contact.
    background : float
        Median resistivity of the line (ohm.m).
    notes : list of str
        What to remember, and what the profile cannot tell.
    """

    anomalies: pd.DataFrame
    zones: pd.DataFrame
    background: float
    notes: list[str] = field(default_factory=list)
    _model: Any = field(default=None, repr=False, compare=False)

    def __str__(self) -> str:
        count = len(self.anomalies)
        lines = [
            f"Interpretation of a profile, {count} "
            f"{'anomaly' if count == 1 else 'anomalies'}"
        ]
        for i, row in self.anomalies.iterrows():
            text = (
                f"  {i}. {row['station']:g} m: "
                f"{short(row['resistivity'])} ohm.m, "
                f"{row['contrast']:.1f} times under the background, "
                f"{row['power']:g} m wide, shape {row['shape']}, type "
                f"{row['type']}"
            )
            lines.append(
                text if row["free"] else f"{text}, no drilling"
            )
        lines += [f"  - {note}" for note in self.notes]
        return "\n".join(lines)

    @with_docs(SHARED_DOCS)
    @validate_params(RULES)
    def plot(
        self,
        ax: Axes | None = None,
        *,
        smooth: bool | int = False,
        line_color: str | None = None,
        line_style: str = "solid",
        yscale: str | None = None,
        axis_color: str | Mapping[str, str] | None = None,
    ) -> Axes:
        """Draw the profile with its anomalies and its zones.

        Parameters
        ----------
        %(ax)s
        %(line_look)s
        %(profile_scale)s
        %(axis_color)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_reading

        line = (smooth, line_color, line_style)
        return plot_reading(self, ax, line, axis_color, yscale)


def interpret(
    model: ResistivityProfiling, n_anomalies: int, min_drop: float
) -> ProfileInterpretation:
    """Read all the anomalies and the zones of a fitted profile."""
    data = model.data_
    position = data["station"].to_numpy()
    line = data["resistivity"].to_numpy()
    anomalies = find_anomalies(
        model, position, line, n_anomalies, min_drop
    )
    zones = _find_zones(position, line)
    return ProfileInterpretation(
        anomalies=anomalies,
        zones=zones,
        background=float(np.median(line)),
        notes=_explain(anomalies, zones),
        _model=model,
    )


def find_anomalies(
    model: ResistivityProfiling,
    position: NDArray,
    line: NDArray,
    n_anomalies: int,
    min_drop: float,
) -> pd.DataFrame:
    """Return the anomalies of a line, the most conductive first."""
    background = float(np.median(line))
    free = model._free(position)[0]
    rows = []
    taken = np.zeros(len(line), dtype=bool)
    for i, complete in _find_lows(line, min_drop):
        if taken[i]:
            continue
        found, (first, last) = model._measure(position, line, i)
        taken[first + 1 : last] = True
        taken[i] = True
        rows.append(
            {
                "station": float(position[i]),
                "start": float(position[first]),
                "end": float(position[last]),
                "resistivity": float(line[i]),
                "contrast": background / float(line[i]),
                **found,
                "free": bool(free[i]),
                "complete": complete,
            }
        )
        if len(rows) == n_anomalies:
            break
    names = [
        *("station", "start", "end", "resistivity", "contrast"),
        *("power", "magnitude", "shape", "type", "sfi"),
        *("free", "complete"),
    ]
    anomalies = pd.DataFrame(rows, columns=names)
    anomalies.index = pd.RangeIndex(1, len(rows) + 1, name="rank")
    return anomalies


def _find_lows(
    line: NDArray, min_drop: float
) -> list[tuple[int, bool]]:
    """Return the lows under the median, the deepest first.

    Each one also tells whether the line rises again on both sides. If
    not, the low can go on after the end of the line, and only the
    background can tell that it is one.
    """
    logs = np.log(line)
    depth = -np.log(1 - min_drop)
    middle = float(np.median(logs))
    both = set(find_peaks(-logs, prominence=depth)[0].tolist())
    # High walls, so that a low beside an end is found too.
    walls = np.concatenate([[logs.max() + 9], logs, [logs.max() + 9]])
    lows = find_peaks(-walls, prominence=depth)[0] - 1
    found = [
        (int(i), int(i) in both)
        for i in lows
        if logs[i] < middle
        and (int(i) in both or logs[i] <= middle - depth)
    ]
    return sorted(found, key=lambda low: line[low[0]])


def _find_zones(position: NDArray, line: NDArray) -> pd.DataFrame:
    """Cut the line where its level changes.

    All the ways to cut it are compared, and each new zone must earn
    its place (Bayesian information criterion).
    """
    logs = np.log(line)
    size = len(logs)
    sums = np.append(0, np.cumsum(logs))
    squares = np.append(0, np.cumsum(logs**2))

    def spread(i: int, j: int) -> float:
        total = sums[j] - sums[i]
        return squares[j] - squares[i] - total**2 / (j - i)

    most = max(min(_MOST_ZONES, size // _SHORT), 1)
    cost = np.full((most + 1, size + 1), np.inf)
    origin = np.zeros((most + 1, size + 1), dtype=int)
    cost[0, 0] = 0
    for k in range(1, most + 1):
        for j in range(k * _SHORT, size + 1):
            for i in range((k - 1) * _SHORT, j - _SHORT + 1):
                value = cost[k - 1, i] + spread(i, j)
                if value < cost[k, j]:
                    cost[k, j], origin[k, j] = value, i
    # The noise between neighbours: a zone cannot be known better.
    noise = 1.4826 * np.median(np.abs(np.diff(logs))) / np.sqrt(2)
    least = size * max(noise, 0.02) ** 2
    count = np.arange(1, most + 1)
    known = np.maximum(cost[1:, size], least)
    score = size * np.log(known / size) + _PENALTY * count * np.log(
        size
    )
    k, j = int(count[np.argmin(score)]), size
    ends = [size]
    while k:
        j = int(origin[k, j])
        ends.append(j)
        k -= 1
    ends.reverse()
    # A contact is halfway between two stations.
    middle = (position[1:] + position[:-1]) / 2
    limits = [position[0], *(middle[e - 1] for e in ends[1:-1])]
    limits.append(position[-1])
    return pd.DataFrame(
        {
            "start": limits[:-1],
            "end": limits[1:],
            "stations": np.diff(ends),
            "resistivity": [
                float(np.exp(logs[i:j].mean()))
                for i, j in zip(ends[:-1], ends[1:], strict=True)
            ],
        },
        index=pd.RangeIndex(1, len(ends), name="zone"),
    )


def _explain(
    anomalies: pd.DataFrame, zones: pd.DataFrame
) -> list[str]:
    notes = []
    free = anomalies[anomalies["free"]]
    if anomalies.empty:
        notes.append(
            "No conductive anomaly stands out. Measure another line, "
            "or one with a longer AB."
        )
    elif free.empty:
        notes.append(
            "Drilling is not possible on any of these anomalies."
        )
    else:
        best = free.iloc[0]
        notes.append(
            f"Start with a sounding at {best['station']:g} m: it can "
            f"be {_TYPES[best['type']]}."
        )
        near = free.iloc[1:]
        near = near[
            near["resistivity"] <= _EQUAL * best["resistivity"]
        ]
        if len(near):
            places = ", ".join(f"{s:g}" for s in near["station"])
            notes.append(
                f"The resistivity is nearly as low at {places} m. "
                "Compare these places with soundings."
            )
        if not best["complete"]:
            notes.append(
                "This anomaly reaches the end of the line. Extend the "
                "line to see its other side."
            )
    if len(zones) > 1:
        rho = zones["resistivity"].to_numpy()
        change = np.abs(np.diff(np.log(rho)))
        i = int(np.argmax(change))
        notes.append(
            f"The largest change of level is near "
            f"{zones['end'].iloc[i]:g} m, from {short(rho[i])} to "
            f"{short(rho[i + 1])} ohm.m."
        )
    if len(anomalies):
        notes.append(
            "A low can be a wet fracture or only clay. The profile "
            "cannot tell them apart."
        )
    return notes
