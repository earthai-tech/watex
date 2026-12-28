"""Water contents measured in boreholes, and what they teach."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...api.typing import ArrayLike, NDArray, SurveyLike
from ...exceptions import SurveyError
from ...io._table import read_table
from ...utils.validation import find_columns
from ..madf._line import Line

# Samples of one borehole share the errors of the section around them.
# So three samples teach as much as one that would be alone. With this
# number, the range held the mean of 22 simulated landfills of 24.
_ALIKE = 3.0


def read_samples(
    samples: SurveyLike, line: Line, log: list[str]
) -> pd.DataFrame:
    """Return the samples, with the block of each one."""
    table, notes = read_table(samples)
    names = ["x", "depth", "water_content"]
    found, renamed = find_columns(table, names, ["site"])
    log += [*notes, *renamed]
    out = pd.DataFrame(
        {
            name: pd.to_numeric(table[found[name]], errors="coerce")
            for name in names
        }
    )
    good = out.notna().all(axis=1)
    if not good.all():
        log.append(
            f"{(~good).sum()} sample(s) without a number left out."
        )
    out["site"] = (
        table[found["site"]].astype(str)
        if "site" in found
        else [f"{x:g} m" for x in out["x"]]
    )
    out = out[good].reset_index(drop=True)
    content = out["water_content"]
    if not len(out):
        raise SurveyError("The samples have no number.")
    if not content.between(0, 1, inclusive="right").all():
        raise SurveyError(
            "`water_content` must be a fraction of the volume, above "
            f"0 and up to 1, got {content.min():g} to "
            f"{content.max():g}. Divide a percentage by 100. If it is "
            "water for each kilogram of dry waste, multiply it by "
            "the dry density (t/m3)."
        )
    return choose_blocks(out, line, log)


def choose_blocks(
    samples: pd.DataFrame, line: Line, log: list[str]
) -> pd.DataFrame:
    """Add the number of the block that holds each sample."""
    x, depth = samples["x"].to_numpy(), samples["depth"].to_numpy()
    side = np.abs(line.x - x[:, None])
    near = side.min(axis=1, keepdims=True)
    down = np.abs(line.depth - depth[:, None])
    block = np.where(side <= near + 1e-6, down, np.inf).argmin(axis=1)
    rows = np.append(0, line.rows[1])
    reach = np.interp(depth, rows, np.gradient(rows))
    inside = near[:, 0] <= line.step
    inside &= down[np.arange(len(x)), block] <= reach
    if not inside.any():
        raise SurveyError(
            "No sample is in the section. It goes from "
            f"{line.x.min():g} to {line.x.max():g} m, down to "
            f"{line.depth.max():.3g} m."
        )
    if not inside.all():
        log.append(
            f"{(~inside).sum()} sample(s) outside of the section left "
            "out."
        )
    out = samples.assign(block=block)[inside]
    return out.reset_index(drop=True)


def weigh(
    found: NDArray, measured: ArrayLike, error: float
) -> tuple[NDArray, float]:
    """Return the chance of each law, and the error that was used.

    When no law explains the samples within ``error``, the error was
    too small.
    """
    left = found - np.asarray(measured)
    size = np.sqrt(np.mean(left**2, axis=1))
    error = max(error, float(size.min()))
    power = -np.sum(left**2, axis=1) / (2 * _ALIKE * error**2)
    chance = np.exp(power - power.max())
    return chance / chance.sum(), error
