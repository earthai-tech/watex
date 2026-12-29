"""Construction of a water borehole against its inflows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..exceptions import SurveyError
from ..utils.validation import normalize_name

# Words, already normalized, for a tube where the water can enter.
_OPEN = ("screen", "crepine", "crépine", "slot", "perfor", "strainer")
_OPEN += ("openhole", "trounu", "filter", "filtre")
_PARTS = ("part", "type", "tube", "element")


def is_open(part: object) -> bool:
    """Tell if the water can enter through a part of the tubes."""
    plain = normalize_name(part)
    return any(word in plain for word in _OPEN)


def read_parts(tubes: pd.DataFrame) -> pd.Series:
    """Return the column that says what each tube is."""
    for column in tubes.columns:
        if normalize_name(column) in _PARTS:
            return tubes[column].astype(str)
    raise SurveyError(
        "The table of the tubes needs a column 'part', with 'casing' "
        "or 'screen'. Columns are: "
        f"{', '.join(map(str, tubes.columns))}."
    )


def compare_screens(
    tubes: pd.DataFrame, inflows: pd.DataFrame, collars: pd.DataFrame
) -> pd.DataFrame:
    """Return, for each borehole, what its screens can catch."""
    open_ = tubes[read_parts(tubes).map(is_open).astype(bool)]
    level = collars.drop_duplicates("hole").set_index("hole")
    out = []
    for hole in dict.fromkeys([*tubes["hole"], *inflows["hole"]]):
        screens = open_[open_["hole"] == hole]
        some = inflows[inflows["hole"] == hole]
        low, high = (
            some[["from", "to"]].to_numpy().T
            if "from" in some
            else np.tile(some["depth"].to_numpy(float), (2, 1))
        )
        start, end = screens[["from", "to"]].to_numpy().T
        met = (low[:, None] <= end) & (high[:, None] >= start)
        caught = met.any(axis=1)
        share = np.nan
        if "flow" in some and some["flow"].notna().all() and len(some):
            flow = some["flow"].to_numpy(float)
            if flow.sum() > 0:
                share = float(flow[caught].sum() / flow.sum())
        missed = zip(low[~caught], high[~caught], strict=True)
        row = {
            "hole": hole,
            "screen": float((end - start).sum()),
            "inflows": len(some),
            "open": int(caught.sum()),
            "share": share,
            "missed": ", ".join(
                f"{a:g}" if a == b else f"{a:g}-{b:g}"
                for a, b in missed
            ),
        }
        if "static_level" in level:
            static = float(level["static_level"][hole])
            dry = np.clip(static, start, end) - start
            row["above_water"] = (
                float(dry.sum()) if np.isfinite(static) else np.nan
            )
        out.append(row)
    return pd.DataFrame(out)
