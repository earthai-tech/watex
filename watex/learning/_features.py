from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..exceptions import ValidationError
from ..utils.validation import check_series

# Results that describe the survey, not the ground.
_NOT_FEATURES = ("station", "misfit", "depth")


def collect_features(
    sites: Mapping[str, BaseSurveyModel | Iterable[BaseSurveyModel]],
) -> pd.DataFrame:
    """Join the surveys of each site in one table for a model.

    Parameters
    ----------
    sites : dict
        Site names, each with its fitted surveys: ERP, VES or a
        pumping test.

    Returns
    -------
    DataFrame
        One row for each site, with the coordinates when a survey has
        them. A value that a site does not have is missing.

    Examples
    --------
    >>> import watex as wx
    >>> data = wx.datasets
    >>> erp = wx.ResistivityProfiling().fit(data.load_gbalo(line=3))
    >>> ves = wx.VerticalSounding().fit(data.load_gbalo("ves"))
    >>> table = wx.collect_features({"Gbalo": [erp, ves]})
    >>> table[["power", "shape", "ohmic_ratio"]].round(2)
           power shape  ohmic_ratio
    Gbalo   40.0     V         0.07
    """
    if not isinstance(sites, Mapping) or not sites:
        raise ValidationError(
            "Give the sites as a dict, such as {'site 1': [erp, ves]}."
        )
    rows = {}
    for site, surveys in sites.items():
        if isinstance(surveys, BaseSurveyModel):
            surveys = [surveys]
        row: dict[str, object] = {}
        for survey in surveys:
            if not isinstance(survey, BaseSurveyModel):
                raise ValidationError(
                    f"Site {site!r} must hold fitted WATex surveys, "
                    f"got {type(survey).__name__}."
                )
            values = survey.to_frame().iloc[0].to_dict()
            found = {
                name: value
                for name, value in values.items()
                if not name.startswith(_NOT_FEATURES)
            }
            twice = sorted(set(found) & set(row))
            if twice:
                raise ValidationError(
                    f"Site {site!r} has two surveys of one kind. Both "
                    f"give {twice[0]!r}."
                )
            row |= getattr(survey, "coordinates_", {})
            row |= found
        rows[site] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def flow_classes(
    flow: ArrayLike,
    *,
    limits: Sequence[float] = (0, 1, 3),
    names: Sequence[str] | None = None,
) -> NDArray:
    """Turn flow rates into classes.

    Parameters
    ----------
    flow : array-like
        Flow rates, in the unit of ``limits``.
    limits : sequence of float, default=(0, 1, 3)
        Highest flow of each class except the last. The default comes
        from Kouadio et al. (2022), in m3/h: FR0 is dry, FR1 gives up
        to 1, FR2 up to 3 and FR3 more.
    names : sequence of str, optional
        Names of the classes. By default ``"FR0"``, ``"FR1"``...

    Returns
    -------
    ndarray of str

    Examples
    --------
    >>> import watex as wx
    >>> wx.flow_classes([0, 0.8, 3, 7]).tolist()
    ['FR0', 'FR1', 'FR2', 'FR3']
    """
    flow = check_series(flow, "flow")
    if (flow < 0).any():
        raise ValidationError("`flow` must be zero or more.")
    edges = check_series(limits, "limits", increasing=True)
    if names is None:
        names = [f"FR{i}" for i in range(len(edges) + 1)]
    if len(names) != len(edges) + 1:
        raise ValidationError(
            f"{len(edges)} limits make {len(edges) + 1} classes, got "
            f"{len(names)} name(s)."
        )
    return np.asarray(names)[np.searchsorted(edges, flow)]
