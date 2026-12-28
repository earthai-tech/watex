"""What the wells teach about a target, and how good it is."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..api.typing import NDArray, SurveyLike
from ..exceptions import SurveyError
from ..geophysics.madf._line import Line
from ..io._table import read_table
from ..utils.validation import find_columns

#: Decades between a block and the most similar point of a well,
#: above which the wells can not decide: a factor of 1.8.
NEAR = 0.25
_YES = {"1", "1.0", "true", "yes", "y", "oui", "wet", "saturated"}
_NO = {"0", "0.0", "false", "no", "n", "non", "dry", "unsaturated"}


def read_wells(
    wells: SurveyLike, lines: list[str], log: list[str]
) -> pd.DataFrame:
    """Return the parts of the wells, with one name for each well."""
    table, notes = read_table(wells)
    found, renamed = find_columns(
        table, ["x", "top", "bottom", "target"], ["line", "site"]
    )
    log += [*notes, *renamed]
    out = pd.DataFrame(
        {
            name: pd.to_numeric(table[found[name]], errors="coerce")
            for name in ("x", "top", "bottom")
        }
    )
    out["target"] = [_read_state(v) for v in table[found["target"]]]
    if "line" in found:
        out["line"] = table[found["line"]].astype(str)
        lost = sorted({*out["line"]} - {*lines})
        if lost:
            raise SurveyError(
                f"The wells are on a line {lost[0]!r} that is not in "
                f"the data. The lines are: {', '.join(lines)}."
            )
    elif len(lines) > 1:
        raise SurveyError(
            "There are several lines, so the wells need a column "
            "'line' with their names."
        )
    else:
        out["line"] = lines[0]
    if out[["x", "top", "bottom"]].isna().any(axis=None):
        raise SurveyError(
            "Each row of the wells needs a number for x, top and "
            "bottom."
        )
    if not (out["bottom"] > out["top"]).all():
        raise SurveyError(
            "In the wells, `bottom` must be deeper than `top`."
        )
    if "site" in found:
        out["site"] = table[found["site"]].astype(str)
    else:
        out["site"] = [
            f"{line}, {x:g} m" if len(lines) > 1 else f"{x:g} m"
            for line, x in zip(out["line"], out["x"], strict=True)
        ]
    return out.reset_index(drop=True)


def _read_state(value: object) -> bool:
    text = str(value).strip().lower()
    if text in _YES:
        return True
    if text in _NO:
        return False
    raise SurveyError(
        "The column 'target' of the wells must be 1 where the target "
        f"is and 0 where it is not, got {value!r}."
    )


def choose_points(
    table: pd.DataFrame,
    lines: dict[str, Line],
    wells: pd.DataFrame,
    log: list[str],
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the points along the wells, what is there, and who.

    A well takes the nearest column of points.
    """
    picked, real, site = [], [], []
    place = table[["x", "depth"]].to_numpy()
    for (name, own), rows in wells.groupby(
        ["line", "site"], sort=False
    ):
        on = (table["line"] == name).to_numpy()
        x = float(rows["x"].iloc[0])
        far = np.abs(place[:, 0] - x)
        near = far[on].min()
        step = lines[name].step
        if near > step:
            raise SurveyError(
                f"The well {own!r} is at {x:g} m, outside of the line "
                f"{name!r}."
            )
        column = on & (far <= max(near + 1e-6, 0.5 * step))
        count = 0
        for _, row in rows.iterrows():
            inside = column & (place[:, 1] >= row["top"])
            inside &= place[:, 1] < row["bottom"]
            index = np.flatnonzero(inside)
            picked += [*index]
            real += [row["target"]] * len(index)
            site += [own] * len(index)
            count += len(index)
        if not count:
            log.append(
                f"The well {own!r} has no block of the section, so it "
                "is not used."
            )
    if not picked:
        raise SurveyError("No well crosses a block of the sections.")
    return np.array(picked), np.array(real, bool), np.array(site)


def learn(
    features: NDArray, real: NDArray, rule: str
) -> Callable[[NDArray], NDArray]:
    """Return the score that separates the two states of the wells."""
    if min(real.sum(), (~real).sum()) < 2:
        raise SurveyError(
            "The wells must show the target and the other ground, "
            f"with two blocks or more for each one. They have "
            f"{real.sum()} and {(~real).sum()}."
        )
    # The part of the target in the wells says where they were
    # drilled, and not how much of the ground it is: the two states
    # have the same weight.
    if rule == "lda":
        model = LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]
        )
        return partial(_chance, model.fit(features, real))
    model = make_pipeline(
        StandardScaler(), SVC(class_weight="balanced")
    )
    return partial(_margin, model.fit(features, real))


def _chance(model: Any, features: NDArray) -> NDArray:
    return model.predict_proba(features)[:, 1]


def _margin(model: Any, features: NDArray) -> NDArray:
    """Return 0.5 on the border, and 0.88 at the margin of the SVM."""
    return expit(2 * model.decision_function(features))


def try_wells(
    chosen: tuple[NDArray, NDArray, NDArray],
    features: NDArray,
    table: pd.DataFrame,
    threshold: float,
    *,
    rule: str,
    hide: bool,
) -> pd.DataFrame:
    """Compare each well with what is predicted without it."""
    picked, real, site = chosen
    rows = []
    for own in dict.fromkeys(site):
        here = site == own
        if hide:
            others = picked[~here], real[~here]
            found, known = _guess(
                others, features, picked[here], threshold, rule
            )
            alone, _ = _guess(
                others, features[:, :1], picked[here], threshold, rule
            )
        else:
            part = table.iloc[picked[here]]
            found = part["found"].to_numpy()
            known = (
                part["known"].to_numpy()
                if "known" in part
                else np.ones(len(part), dtype=bool)
            )
            alone = None
        rows.append(_count(own, real[here], found, known, alone))
    out = pd.DataFrame(rows).set_index("well")
    if out["right_resistivity"].isna().all():
        out = out.drop(columns="right_resistivity")
    hits, bad = out["found"].sum(), out["false_alarms"].sum()
    used = out[out["found"].notna()]
    total = used["points"].sum()
    missed = used["real"].sum() - hits
    out.attrs |= {
        "recall": _percent(hits, used["real"].sum()),
        "precision": _percent(hits, hits + bad),
        "accuracy": _percent(total - bad - missed, total),
    }
    return out


def _guess(
    others: tuple[NDArray, NDArray],
    features: NDArray,
    asked: NDArray,
    threshold: float,
    rule: str,
) -> tuple[NDArray | None, NDArray]:
    index, real = others
    if min(real.sum(), (~real).sum()) < 2:
        # Without this well, one of the two states is not known.
        return None, np.zeros(len(asked), dtype=bool)
    score = learn(features[index], real, rule)(features[asked])
    far = features[asked][:, None] - features[index]
    known = np.sqrt((far**2).sum(axis=2)).min(axis=1) <= NEAR
    return (score > threshold) & known, known


def _count(
    name: str,
    real: NDArray,
    found: NDArray | None,
    known: NDArray,
    alone: NDArray | None,
) -> dict[str, object]:
    lost = found is None
    return {
        "well": name,
        "points": len(real),
        "real": int(real.sum()),
        "found": np.nan if lost else int((found & real).sum()),
        "false_alarms": (
            np.nan if lost else int((found & ~real).sum())
        ),
        "not_decided": len(real) if lost else int((~known).sum()),
        "right": np.nan
        if lost
        else 100 * float(np.mean(found == real)),
        "right_resistivity": (
            np.nan
            if alone is None
            else 100 * float(np.mean(alone == real))
        ),
    }


def _percent(part: float, whole: float) -> float:
    return float(100 * part / whole) if whole else float("nan")
