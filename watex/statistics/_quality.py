"""Score of the quality, and quality of each frequency."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..exceptions import ValidationError
from ..plotting import data_color, fit_log_axis
from ..plotting._look import read_look
from ..processing._work import POLES, Work
from ._common import (
    MAD,
    SPECTRAL,
    compare,
    enough,
    frame,
    read_spectra,
    roughness,
)
from ._errors import find_pairs
from ._operation import (
    USUAL,
    find_missing,
    judge_electrodes,
    judge_instrument,
)
from ._registry import view

# -- frequencies ----------------------------------------------------


@view(
    "by_frequency",
    "Quality of each frequency",
    group="Quality",
    makes="table",
    kinds=SPECTRAL,
)
def by_frequency(work: Work) -> pd.DataFrame:
    """Median phase of each frequency, its spread, and how far it is
    from the frequencies beside it. A frequency that is far from them
    has mains or coupling.
    """
    rough, spectra = roughness(work)
    phase, use = spectra["phase"][work.use], work.use
    size = np.abs(spectra["resistance"][use])
    middle = np.median(phase, axis=0)
    with warnings.catch_warnings():
        # The first and the last frequency have one side only.
        warnings.simplefilter("ignore", RuntimeWarning)
        far = np.nanmedian(rough[use], axis=0)
    return pd.DataFrame(
        {
            "phase": middle,
            "robust_deviation": MAD
            * np.median(np.abs(phase - middle), axis=0),
            "roughness": far,
            "resistance_percent": 100
            * np.median(size / size[:, :1], axis=0),
            "positive_percent": 100 * (phase > 0).mean(axis=0),
        },
        index=pd.Index(spectra["frequency"], name="frequency"),
    )


@view(
    "frequency_plot",
    "Phase of each frequency",
    group="Quality",
    makes="figure",
    kinds=SPECTRAL,
)
def frequency_plot(work: Work, ax: Any) -> None:
    """Median phase against the frequency, with half and nine tenths
    of the measurements. A step or a peak is not from the ground.
    """
    look = read_look({})
    spectra = read_spectra(work)
    band, phase = spectra["frequency"], -spectra["phase"][work.use]
    levels = np.percentile(phase, [5, 25, 50, 75, 95], axis=0)
    for low, high, text, strong in (
        (0, 4, "9 in 10 measurements", 0.18),
        (1, 3, "Half of the measurements", 0.35),
    ):
        ax.fill_between(
            band,
            levels[low],
            levels[high],
            color=data_color(),
            alpha=strong,
            linewidth=0,
            label=look.say(text),
        )
    ax.plot(
        band,
        levels[2],
        color="#0a3d56",
        marker="o",
        linewidth=look.line_width + 0.4,
        label=look.say("Median"),
    )
    fit_log_axis(ax.xaxis, band)
    ax.set_xlabel(look.say("Frequency (Hz)"))
    ax.set_ylabel(look.say("Minus phase (mrad)"))
    look.finish(ax, look.heading(look.say("Phase of each frequency")))


# -- score ----------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """One reason of the score."""

    name: str
    found: str
    value: float
    good: float
    bad: float
    advice: str

    @property
    def score(self) -> float:
        """100 up to ``good``, and 0 from ``bad``."""
        part = (self.bad - self.value) / (self.bad - self.good)
        return float(100 * np.clip(part, 0, 1))


_CHECKS: list[Callable[[Work], Check | None]] = []
_GOOD, _FAIR, _WEAK = 80, 60, 40


def _check(run: Callable[[Work], Check | None]) -> Any:
    _CHECKS.append(run)
    return run


@_check
def _noise(work: Work) -> Check | None:
    # Two stations of a profile can be on different rocks.
    if work.kind == "profile" or not enough(work):
        return None
    usual = compare(work).usual_percent
    return Check(
        "Difference from the neighbours",
        f"usually {usual:.1f} %",
        usual,
        5,
        30,
        "The curve or the section is rough. Look at the current and "
        "the contacts, then smooth it or give a larger error.",
    )


@_check
def _suspects(work: Work) -> Check | None:
    if not enough(work):
        return None
    share = 100 * compare(work).suspects()[work.use].mean()
    return Check(
        "Suspicious measurements",
        f"{share:.1f} %",
        share,
        1,
        10,
        "Look at the table of suspicious measurements, and reject "
        "those that are wrong.",
    )


@_check
def _signs(work: Work) -> Check | None:
    values = work.table["resistivity"].to_numpy(float)[work.use]
    share = 100 * (values <= 0).mean()
    return Check(
        "Negative resistivities",
        f"{share:.1f} %",
        share,
        0,
        10,
        "Reject the negative values. If there are many, check the "
        "places of the electrodes and the sign of the voltage.",
    )


@_check
def _pairs(work: Work) -> Check | None:
    pairs = find_pairs(work)
    pairs = pairs[pairs["kind"] != "mn_change"]
    if len(pairs) < 3:
        return None
    usual = pairs["percent"].median()
    return Check(
        "Repeats and reciprocals",
        f"{len(pairs)} pairs, usually {usual:.1f} % apart",
        usual,
        3,
        25,
        "The same measurement does not give the same value. Use its "
        "error in the inversion, and reject the worst pairs.",
    )


@_check
def _mn_changes(work: Work) -> Check | None:
    if work.kind != "sounding":
        return None
    pairs = find_pairs(work)
    pairs = pairs[pairs["kind"] == "mn_change"]
    if pairs.empty:
        return None
    usual = pairs["percent"].median()
    return Check(
        "Jumps where MN changes",
        f"{len(pairs)} places, usually {usual:.1f} %",
        usual,
        10,
        60,
        "Join the segments of the curve before the inversion.",
    )


def steep_rises(work: Work) -> np.ndarray:
    """Return the rows that rise by more than 45 degrees.

    On layers, the curve of a sounding never does. The limit has 10
    percent more, for the errors of both values.
    """
    table = work.table[work.use]
    table = table[table["resistivity"] > 0]
    rows = []
    for _, one in table.groupby(table["mn2"].fillna(-1)):
        one = one.sort_values("ab2")
        ratio = one["resistivity"] / one["resistivity"].shift()
        most = 1.1 * one["ab2"] / one["ab2"].shift()
        apart = one["ab2"] > one["ab2"].shift()
        rows += one.index[(ratio > most) & apart].tolist()
    return np.array(sorted(rows), dtype=int)


@_check
def _steep(work: Work) -> Check | None:
    if work.kind != "sounding" or work.use.sum() < 3:
        return None
    share = 100 * len(steep_rises(work)) / work.use.sum()
    return Check(
        "Rises over 45 degrees",
        f"{share:.1f} % of the curve",
        share,
        0,
        25,
        "No layers can give such a rise. Look for a wrong value, a "
        "leak of current, or a ground that is not in layers.",
    )


@_check
def _density(work: Work) -> Check | None:
    if work.kind != "sounding":
        return None
    places = np.unique(work.table["ab2"][work.use])
    if len(places) < 2:
        return None
    each = (len(places) - 1) / np.log10(places[-1] / places[0])
    return Check(
        "Values of AB/2",
        f"{each:.0f} in each decade",
        -each,
        -6,
        -2,
        "The curve has few points, so thin layers stay hidden. Add "
        "values of AB/2 next time.",
    )


@_check
def _stated(work: Work) -> Check | None:
    if "error" not in work.table:
        return None
    usual = 100 * np.nanmedian(work.table["error"][work.use])
    return Check(
        "Error of the file",
        f"usually {usual:.1f} %",
        usual,
        5,
        30,
        "The instrument announces large errors. Reject the worst "
        "measurements over a limit.",
    )


@_check
def _electrodes(work: Work) -> Check | None:
    if not work.is_line or not enough(work):
        return None
    table = judge_electrodes(work)
    places = table["x"][table["check"]].to_numpy()
    rows = work.table[list(POLES)].round(6).isin(places.round(6))
    # What matters is how many of the data they spoil.
    share = 100 * rows.any(axis=1)[work.use].mean()
    named = ", ".join(f"{x:g}" for x in places)
    return Check(
        "Electrodes",
        f"{len(places)} to check" + (f": {named} m" if named else ""),
        share,
        0,
        25,
        "Reject the measurements of a bad electrode. If the ground "
        "really changes there, keep them.",
    )


@_check
def _missing(work: Work) -> Check | None:
    if work.kind == "sounding":
        return None
    count = len(find_missing(work))
    share = 100 * count / max(count + len(work.table), 1)
    return Check(
        "Missing measurements",
        f"{count}, or {share:.1f} %",
        share,
        2,
        40,
        "The line has holes. The section is not known well there.",
    )


@_check
def _rejected(work: Work) -> Check | None:
    share = 100 * (~work.use).mean()
    return Check(
        "Rejected measurements",
        f"{share:.1f} %",
        share,
        10,
        70,
        "Many measurements are rejected. Check that the limits are "
        "not too strict.",
    )


@_check
def _phase_sign(work: Work) -> Check | None:
    if "phase" not in work.table:
        return None
    phase = work.table["phase"].to_numpy(float)[work.use]
    share = 100 * np.nanmean(phase > 0)
    return Check(
        "Phases of the wrong sign",
        f"{share:.1f} %",
        share,
        5,
        50,
        "The sign may be exchanged in the file. Change it. If only "
        "some are positive, the coupling of the cables is strong."
        if share > 50
        else "A positive phase comes from the cables or from noise. "
        "Reject these phases or remove the coupling.",
    )


@_check
def _charge_sign(work: Work) -> Check | None:
    if "chargeability" not in work.table:
        return None
    value = work.table["chargeability"].to_numpy(float)[work.use]
    share = 100 * np.nanmean(value < 0)
    return Check(
        "Negative chargeabilities",
        f"{share:.1f} %",
        share,
        5,
        50,
        "Some come from the shape of the bodies, but many come from "
        "noise. Compare them with their neighbours.",
    )


@_check
def _polarization(work: Work) -> Check | None:
    units = {"phase": "mrad", "chargeability": "mV/V"}
    known = [name for name in units if enough(work, name)]
    if not known:
        return None
    name, unit = known[0], units[known[0]]
    usual = compare(work, name).usual
    size = np.nanmedian(np.abs(work.table[name][work.use]))
    return Check(
        f"Noise of the {name}",
        f"{usual:.2g} {unit}, for a median of {size:.2g}",
        usual / max(size, 1e-12),
        0.15,
        1.0,
        "The polarization is close to the noise. Reject the values "
        "far from their neighbours, or give a larger error.",
    )


@_check
def _spectra(work: Work) -> Check | None:
    if work.kind not in SPECTRAL:
        return None
    rough, spectra = roughness(work)
    rough = rough[work.use]
    if not np.isfinite(rough).any():
        return None
    usual = MAD * np.nanmedian(rough)
    size = np.median(np.abs(spectra["phase"][work.use]))
    return Check(
        "Smooth spectra",
        f"{usual:.2g} mrad from a smooth curve",
        usual / max(size, 1e-12),
        0.15,
        1.0,
        "The phase jumps from one frequency to the next. Leave out "
        "the worst frequencies.",
    )


@_check
def _instrument(work: Work) -> Check | None:
    table = judge_instrument(work)
    if table.empty:
        return None
    worst = table["beyond_percent"].idxmax()
    share = table.loc[worst, "beyond_percent"]
    side = "under" if USUAL[worst][1] else "over"
    limit = table.loc[worst, "limit"]
    return Check(
        "Instrument",
        f"{share:.0f} % have a {worst} {side} {limit:g}",
        share,
        10,
        70,
        USUAL[worst][2],
    )


def run_checks(work: Work) -> list[Check]:
    if not work.use.any():
        return []
    found = (one(work) for one in _CHECKS)
    return [c for c in found if c and np.isfinite(c.value)]


def total_score(checks: list[Check]) -> float:
    """Return the middle between the mean check and the worst one.

    One serious problem spoils an inversion, even if the rest is good.
    """
    if not checks:
        return float("nan")
    scores = [one.score for one in checks]
    return float((np.mean(scores) + min(scores)) / 2)


def judge(work: Work) -> tuple[float, list[str]]:
    """Return the score, and the advice, worst first."""
    checks = run_checks(work)
    weak = sorted(
        (c for c in checks if c.score < _GOOD), key=lambda c: c.score
    )
    advice = [f"{c.name}: {c.found}. {c.advice}" for c in weak]
    return round(total_score(checks), 1), advice


def _word(score: float) -> str:
    if score >= _GOOD:
        return "Good"
    if score >= _FAIR:
        return "Usable, look at the advice"
    if score >= _WEAK:
        return "Weak, correct the data first"
    return "Poor, do not invert before a correction"


@view("quality", "Quality score", group="Quality", makes="table")
def quality(work: Work) -> pd.DataFrame:
    """A score from 0 to 100 with its reasons, and what to do. It is
    in the middle between the mean of the checks and the worst one.
    """
    checks = run_checks(work)
    if not checks:
        raise ValidationError("No measurement is left in use.")
    total = total_score(checks)
    rows = [
        {
            "check": "Total",
            "score": round(total),
            "found": _word(total),
            "advice": "",
        }
    ]
    for one in sorted(checks, key=lambda c: c.score):
        rows.append(
            {
                "check": one.name,
                "score": round(one.score),
                "found": one.found,
                "advice": one.advice if one.score < _GOOD else "",
            }
        )
    return frame(rows, "check")


@view("score", "Quality score", group="Quality", makes="figure")
def score(work: Work, ax: Any) -> None:
    """Each check from 0 to 100, the worst on top. The colors change
    at 40, 60 and 80.
    """
    look = read_look({})
    checks = sorted(run_checks(work), key=lambda c: c.score)
    if not checks:
        raise ValidationError("No measurement is left in use.")
    total = total_score(checks)
    names = ["Total", *(c.name for c in checks)]
    scores = [total, *(c.score for c in checks)]
    places = np.arange(len(names), dtype=float)
    # A space between the total and its reasons.
    places[1:] += 0.4
    ax.barh(places, 100, height=0.62, color="#eef1f4", zorder=1)
    ax.barh(
        places,
        scores,
        height=0.62,
        color=[_score_color(s) for s in scores],
        zorder=2,
    )
    for place, value in zip(places, scores, strict=True):
        ax.text(101.5, place, f"{value:.0f}", va="center")
    ax.set_yticks(places, [look.say(n) for n in names])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 109)
    ax.set_xticks([0, 40, 60, 80, 100])
    ax.set_xlabel(look.say("Score (100 is best)"))
    title = look.say("Quality of the data: {s:.0f} of 100", s=total)
    look.finish(ax, look.heading(title), grid="x", legend=False)
    ax.tick_params(axis="y", length=0)


def _score_color(value: float) -> str:
    for limit, color in (
        (_GOOD, "#00796b"),
        (_FAIR, "#7fb069"),
        (_WEAK, "#f0a020"),
    ):
        if value >= limit:
            return color
    return "#c0392b"
