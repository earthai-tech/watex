"""Find the top of the rock on one section."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.spatial import ConvexHull

from ...api.typing import NDArray
from ...exceptions import SurveyError, ValidationError
from ._plot import _covered

if TYPE_CHECKING:
    from ._section import ERT

# Parts of the section that are taken as the cover and as the rock.
_COVER, _ROCK = 10, 95
# Places in depth that are compared, and least number of them on each
# side of a limit.
_FINE, _LEAST = 200, 3
# Part of the depth by which a place can differ from its neighbors.
_JUMP = 0.15
# Least ratio between the rock and its cover.
_RATIO = 1.5


def find_rock(
    ert: ERT,
    resistivity: float | None,
    from_depth: float,
    conductive: bool,
    name: str = "resistivity",
    last: NDArray | None = None,
) -> pd.DataFrame:
    """Return the depth of the rock. See ``ERT.find_rock``.

    ``name`` is the column of the section, and ``last`` how deep each
    column of blocks is seen, if it is not that of an ERT line.
    """
    if from_depth < 0:
        raise ValidationError("`from_depth` can not be negative.")
    if resistivity is not None and not resistivity > 0:
        raise ValidationError(f"`{name}` must be more than 0.")
    blocks = ert.blocks_
    count = len(blocks.x) - 1
    table = ert.section_
    x = table["x"].to_numpy()[:count]
    depth = table["depth"].to_numpy().reshape(-1, count)
    if last is None:
        last = _deepest(ert, x)
    good = last > from_depth
    if not good.any():
        raise SurveyError(
            f"No measurement goes deeper than {from_depth:g} m."
        )
    x, depth, last = x[good], depth[:, good], last[good]
    fine = np.linspace(from_depth, last, _FINE)
    sign = -1 if conductive else 1

    def read(section: NDArray) -> NDArray:
        rho = np.log(np.asarray(section)).reshape(-1, count)[:, good]
        return sign * np.column_stack(
            [
                np.interp(fine[:, j], depth[:, j], rho[:, j])
                for j in range(len(x))
            ]
        )

    values = read(table[name])
    low, high = np.percentile(values, [_COVER, _ROCK])
    if resistivity is None and high - low < np.log(_RATIO):
        raise SurveyError(
            f"The {name} changes too little on this section to find "
            f"a limit. Give `{name}`."
        )
    level = (
        (low + high) / 2
        if resistivity is None
        else sign * np.log(resistivity)
    )
    top = _limits(values, level, fine)
    out = pd.DataFrame({"x": x, "depth": top})
    ground = np.interp(x, ert.mesh_.x, ert.mesh_.elevation)
    out["elevation"] = ground - top
    likely = vars(ert).get("sections_")
    if likely is not None:
        tops = np.array(
            [_limits(read(one), level, fine) for one in likely]
        )
        # A section without the limit has it deeper than what is seen.
        tops = np.where(np.isnan(tops), np.inf, tops)
        ends = np.quantile(
            tops, [0.05, 0.95], axis=0, method="nearest"
        )
        out["low"], out["high"] = np.fmin(ends[0], top), ends[1]
        out["high"] = np.fmax(ends[1], top)
        out[["low", "high"]] = out[["low", "high"]].replace(
            np.inf, np.nan
        )
    out.attrs[name] = float(np.exp(sign * level))
    return out


def _deepest(ert: ERT, x: NDArray) -> NDArray:
    """Return how deep the measurements see at each place."""
    side, down = _covered(ert)
    points = np.vstack(
        [
            [[side.min(), 0.0], [side.max(), 0.0]],
            np.column_stack([side, down]),
        ]
    )
    hull = points[ConvexHull(points).vertices]
    # Under each place, the lowest side of the outline.
    out = np.zeros(len(x))
    for a, b in zip(hull, np.roll(hull, -1, axis=0), strict=True):
        left, right = sorted((tuple(a), tuple(b)))
        here = (x >= left[0]) & (x <= right[0])
        if left[0] == right[0] or not here.any():
            continue
        line = np.interp(
            x[here], [left[0], right[0]], [left[1], right[1]]
        )
        out[here] = np.maximum(out[here], line)
    return out


def _limits(values: NDArray, level: float, depth: NDArray) -> NDArray:
    """Return the depth that parts each column in two the best.

    Above it, most of the ground is under the level, and below it over
    the level. So a boulder near the surface is not taken for the
    rock. Without ground on one of the sides, it is not known.
    """
    over = values - level
    total = np.cumsum(over, axis=0)
    # What is under each place, minus what is over it.
    split = total[-1] - 2 * total
    best = split.argmax(axis=0)
    column = np.arange(values.shape[1])
    out = depth[best, column].astype(float)
    # At the surface, all is rock. At the bottom, there is none.
    out[(over > 0).all(axis=0)] = depth[0, 0]
    out[best >= len(values) - _LEAST] = np.nan
    known = np.isfinite(out)
    if known.sum() >= 5:
        # One column alone can not be far from its neighbors.
        near = median_filter(out[known], 5, mode="nearest")
        apart = np.abs(out[known] - near)
        usual = np.fmax(3 * np.median(apart), _JUMP * near)
        wrong = apart > usual
        out[np.flatnonzero(known)[wrong]] = near[wrong]
    return out
