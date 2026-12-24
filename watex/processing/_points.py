"""Steps for soundings (VES) and profiles (ERP)."""

from __future__ import annotations

import numpy as np

from ._work import Work, step

_POINTS = ("sounding", "profile")


@step(
    "repeats",
    "Average the repeats",
    group="Correct",
    kinds=_POINTS,
)
def repeats(work: Work) -> str:
    """Replace the values measured twice at the same place by their
    mean. A sounding keeps one value for each MN.
    """
    keys = ["station"] if work.kind == "profile" else ["ab2", "mn2"]
    used = work.table[work.table["use"]]
    log = np.log(used["resistivity"])
    mean = np.exp(
        log.groupby([used[k] for k in keys], dropna=False).transform(
            "mean"
        )
    )
    first = ~used.duplicated(keys)
    work.table.loc[used.index, "resistivity"] = mean
    work.table = work.table.drop(index=used.index[~first])
    return f"{int((~first).sum())} repeat(s) joined."
