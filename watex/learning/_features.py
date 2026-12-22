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
_QUALITY = {
    "abs_error",
    "balance_error",
    "coupling",
    "ip_misfit",
    "phase_misfit",
    "known",
    "n_data",
    "n_doubtful",
    "n_ip_doubtful",
    "n_iter",
    "n_zones",
    "site",
}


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
            results = survey.to_frame()
            if len(results) != 1:
                raise ValidationError(
                    f"{type(survey).__name__} of site {site!r} has "
                    f"{len(results)} rows. Fit it on the row of this "
                    "site only."
                )
            values = results.iloc[0].to_dict()
            found = {
                name: value
                for name, value in values.items()
                if not name.startswith(_NOT_FEATURES)
                and name not in _QUALITY
            }
            if not found:
                raise ValidationError(
                    f"{type(survey).__name__} gives no feature of a "
                    f"site, so leave it out of site {site!r}. Its "
                    "results describe a whole section."
                )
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
    return _to_classes(flow, limits, names, "FR", 0)


def permeability_classes(
    k: ArrayLike,
    *,
    limits: Sequence[float] = (0.01, 0.07),
    names: Sequence[str] | None = None,
) -> NDArray:
    """Turn permeability coefficients K into classes.

    Parameters
    ----------
    k : array-like
        Permeability coefficients, in the unit of ``limits``. Layers
        without a measured K are missing (NaN).
    limits : sequence of float, default=(0.01, 0.07)
        Highest K of each class except the last. The default comes
        from Kouadio et al. (2025), in m/d.
    names : sequence of str, optional
        Names of the classes. By default ``"K1"``, ``"K2"``...

    Returns
    -------
    ndarray of object
        The class of each layer, or None where K is missing.

    See Also
    --------
    MXS : Predict these classes.

    Examples
    --------
    >>> import watex as wx
    >>> k = [0.005, None, 0.07, 0.4]
    >>> wx.permeability_classes(k).tolist()
    ['K1', None, 'K2', 'K3']
    """
    k = np.asarray(k, dtype=float)
    if k.ndim != 1:
        raise ValidationError("`k` must have one dimension.")
    known = ~np.isnan(k)
    if not (np.isfinite(k[known]) & (k[known] > 0)).all():
        raise ValidationError(
            "`k` must be positive. Every rock lets some water pass, "
            "so give a K that was not measured as missing, not as 0."
        )
    classes = np.full(len(k), None, dtype=object)
    classes[known] = _to_classes(k[known], limits, names, "K", 1)
    return classes


def _to_classes(
    values: NDArray,
    limits: Sequence[float],
    names: Sequence[str] | None,
    prefix: str,
    first: int,
) -> NDArray:
    edges = check_series(limits, "limits", increasing=True)
    count = len(edges) + 1
    if names is None:
        names = [f"{prefix}{first + i}" for i in range(count)]
    if len(names) != count:
        raise ValidationError(
            f"{len(edges)} limits make {count} classes, got "
            f"{len(names)} name(s)."
        )
    return np.asarray(names)[np.searchsorted(edges, values)]
