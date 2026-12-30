"""Write a survey for another program."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import NDArray, PathLike
from ..exceptions import SurveyError, ValidationError, WatexWarning
from ..survey import ElectricalSurvey, SiteSurvey
from ..survey._survey import POLES
from ._res2dinv_write import write_res2dinv
from ._res3dinv import write_res3dinv
from ._ubc import write_ubc

__all__ = ["electrode_points", "tell_lost", "write_ert", "write_ert3d"]

#: The kinds of files, and the programs that read them.
KINDS = {
    ".dat": "Res2dinv or Res3dinv",
    ".ohm": "pyGIMLi and BERT",
    ".data": "pyGIMLi and BERT",
    ".obs": "SimPEG and UBC-GIF",
    ".csv": "a table",
}


def write_ert(
    survey: ElectricalSurvey | SiteSurvey, path: PathLike
) -> Path:
    """Write a line or a site for another program.

    The end of the name chooses the format.

    Parameters
    ----------
    survey : ElectricalSurvey or SiteSurvey
        The measurements, with their electrodes and the topography. A
        fitted object, such as :class:`~watex.ERT`, gives those that
        it used.
    path : str or path-like
        ``.dat`` for Res2dinv, or for Res3dinv if it is a site.
        ``.ohm`` or ``.data`` for pyGIMLi and BERT. ``.obs`` for
        SimPEG and the programs of UBC-GIF. ``.csv`` for a table.

    Returns
    -------
    Path
        The file. :func:`~watex.read_ert` reads it again, or
        :func:`~watex.read_ert3d` for a site.

    See Also
    --------
    to_pygimli, to_simpeg : Give the survey without a file.

    Notes
    -----
    A warning says what the format cannot hold, such as the water over
    the electrodes in a file of pyGIMLi.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=8)
    >>> line = plan.with_data(resistivity=[100.0] * len(plan))
    >>> file = wx.write_ert(line, "line.ohm")  # doctest: +SKIP
    >>> wx.read_ert(file)  # doctest: +SKIP
    ElectricalSurvey(7 measurements, 8 electrodes from 0 to 35 m)
    """
    survey = check_survey(survey)
    path = Path(path)
    kind = path.suffix.lower()
    if kind not in KINDS:
        known = ", ".join(f"{k} ({v})" for k, v in KINDS.items())
        raise ValidationError(
            f"{path.name!r}: use a name that ends with one of {known}."
        )
    if "resistance" not in survey.data:
        raise SurveyError("This survey has no measurements to write.")
    site = isinstance(survey, SiteSurvey)
    if kind == ".csv":
        _write_table(survey, path)
    elif kind == ".dat" and site:
        write_res3dinv(survey, path)
    elif kind == ".dat":
        write_res2dinv(survey, path)
    elif kind == ".obs":
        polar = [
            name
            for name in ("chargeability", "phase")
            if name in survey.data
        ]
        tell_lost(survey, "This file of UBC-GIF", more=polar)
        write_ubc(
            path,
            electrode_points(survey),
            survey.data[list(POLES)].to_numpy(),
            survey.data,
        )
    else:
        tell_lost(survey, "This file of pyGIMLi")
        _write_unified(survey, path)
    return path


def write_ert3d(survey: SiteSurvey, path: PathLike) -> Path:
    """Write a site for Res3dinv, or for another program.

    Parameters
    ----------
    survey : SiteSurvey
        The measurements, with their electrodes, the topography and
        what is known of the ground.
    path : str or path-like
        ``.dat`` for a Res3dinv file, ``.csv`` for a table that
        :func:`~watex.read_ert3d` reads, and the other formats of
        :func:`~watex.write_ert`.

    Returns
    -------
    Path
        The file.
    """
    if not isinstance(survey, SiteSurvey):
        raise ValidationError(
            "`survey` must be a SiteSurvey, got "
            f"{type(survey).__name__}."
        )
    return write_ert(survey, path)


def check_survey(survey: Any) -> ElectricalSurvey | SiteSurvey:
    """Return the survey, also from an object that used it."""
    survey = getattr(survey, "survey_", survey)
    if not isinstance(survey, (ElectricalSurvey, SiteSurvey)):
        raise ValidationError(
            "`survey` must be an ElectricalSurvey or a SiteSurvey, "
            f"got {type(survey).__name__}. Read a file with read_ert "
            "or read_ert3d first."
        )
    return survey


def electrode_points(
    survey: ElectricalSurvey | SiteSurvey,
) -> NDArray[np.float64]:
    """Return the place of each electrode, with its elevation last."""
    if isinstance(survey, SiteSurvey):
        if survey.casing.any():
            raise SurveyError(
                "Some electrodes of this site are metal casings. Only "
                "a file of Res3dinv (.dat) can say it."
            )
        return survey.points
    if survey.beside:
        raise SurveyError(
            "Some electrodes are beside the line, and this format "
            "has no place for them. Write a table (.csv)."
        )
    return survey.electrodes[["x", "elevation"]].to_numpy(float)


def tell_lost(
    survey: ElectricalSurvey | SiteSurvey,
    where: str,
    more: list[str] | None = None,
) -> None:
    """Warn about what another program will not receive."""
    names = {
        "water": "the water over the electrodes",
        "tank": "the tank",
        "zones": "the known zones",
        "borders": "the known limits",
    }
    lost = [
        text for name, text in names.items() if survey.known.get(name)
    ]
    lost += [f"the {name}" for name in more or ()]
    if lost:
        warnings.warn(
            f"{where} can not hold {' and '.join(lost)}. The rest was "
            "written.",
            WatexWarning,
            stacklevel=3,
        )


def ground_points(
    survey: ElectricalSurvey | SiteSurvey,
) -> NDArray[np.float64] | None:
    """Return the points of the ground that no electrode gives."""
    ground = survey.topography.to_numpy(float)
    if isinstance(survey, SiteSurvey):
        # The electrodes come first.
        return (
            ground if survey.buried else ground[len(survey.points) :]
        )
    x = survey.electrodes["x"].to_numpy()
    if survey.buried:
        # Where the ground is over each borehole.
        places = np.union1d(x, ground[:, 0])
        return np.column_stack([places, np.interp(places, *ground.T)])
    return ground[~np.isin(ground[:, 0], x)]


def _write_table(
    survey: ElectricalSurvey | SiteSurvey, path: Path
) -> None:
    lost = []
    if isinstance(survey, ElectricalSurvey) and np.ptp(
        survey.topography["elevation"]
    ):
        lost.append(
            "topography: write `survey.topography` in another table"
        )
    tell_lost(survey, "This table", more=lost)
    survey.to_frame().to_csv(path, index=False)


def _write_unified(
    survey: ElectricalSurvey | SiteSurvey, path: Path
) -> None:
    """Write the electrodes, the measurements and the ground."""
    data = survey.data
    points = electrode_points(survey)
    factor = survey.geometric_factor
    good = np.isfinite(factor)
    out = pd.DataFrame(
        {
            "r": data["resistance"],
            "k": np.where(good, factor, 0.0),
            "rhoa": np.where(good, data["resistivity"], 0.0),
        }
    )
    about = "measurements"
    if "error" in data:
        out["err"] = data["error"]
    if "chargeability" in data:
        about += ", ip is a chargeability in mV/V"
        out["ip"] = data["chargeability"]
        if "chargeability_error" in data:
            out["iperr"] = data["chargeability_error"]
    elif "phase" in data:
        # Positive for a polarized ground in pyGIMLi.
        about += ", ip is minus the phase in mrad"
        out["ip"] = -data["phase"]
        if "phase_error" in data:
            out["iperr"] = data["phase_error"]
    names = "# x z" if points.shape[1] == 2 else "# x y z"
    text = [f"{len(points)} # electrodes", names]
    text += [_join(point) for point in points]
    text += [f"{len(out)} # {about}", f"# a b m n {' '.join(out)}"]
    rows = np.maximum(data[list(POLES)].to_numpy() + 1, 0)
    text += [
        " ".join(map(str, row)) + " " + _join(values)
        for row, values in zip(rows, out.to_numpy(), strict=True)
    ]
    more = ground_points(survey)
    if len(more):
        text += [f"{len(more)} # points of the ground", names]
        text += [_join(point) for point in more]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def _join(values: NDArray) -> str:
    return " ".join(f"{v:.10g}" for v in values)
