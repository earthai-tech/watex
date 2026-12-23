from __future__ import annotations

from importlib.resources import as_file, files

import pandas as pd

from ..decorators import with_docs
from ..utils.validation import check_option

_DOCS = {
    "line": """
        line : int, optional
            Return this line only. By default, all of them, one after
            the other.
        """,
    "sounding": """
        sounding : str or None, default="SE1"
            Sounding to return. With None, all of them, one column for
            each.
        """,
    "erp_returns": """
        DataFrame
            ``station`` (m), ``easting`` and ``northing`` (m),
            ``resistivity`` (ohm.m) and ``line``.
        """,
    "ves_returns": """
        DataFrame
            ``ab2`` (m), ``mn2`` (m) and ``resistivity`` (ohm.m).
        """,
}


def _read(name: str) -> pd.DataFrame:
    with as_file(files(__package__) / "data" / f"{name}.csv") as path:
        return pd.read_csv(path)


def _profile(name: str, line: int | None) -> pd.DataFrame:
    frame = _read(name)
    if line is None:
        return frame
    check_option(line, frame["line"].unique().tolist(), "line")
    return frame[frame["line"] == line].reset_index(drop=True)


def _soundings(name: str, sounding: str | None) -> pd.DataFrame:
    frame = _read(name)
    if sounding is None:
        return frame
    check_option(
        sounding,
        [c for c in frame if c not in ("ab2", "mn2")],
        "sounding",
    )
    return frame[["ab2", "mn2", sounding]].rename(
        columns={sounding: "resistivity"}
    )


@with_docs(_DOCS)
def load_gbalo(
    kind: str = "erp",
    *,
    line: int | None = None,
    sounding: str | None = "SE1",
) -> pd.DataFrame:
    """Load the resistivity profiles or the soundings of Gbalo.

    Parameters
    ----------
    kind : {"erp", "ves"}, default="erp"
        Profiles or soundings.
    %(line)s
        Used with ``kind="erp"``.
    %(sounding)s
        Used with ``kind="ves"``.

    Returns
    -------
    DataFrame
        For ``"erp"``: ``station`` (m), ``easting`` and ``northing``
        (m), ``resistivity`` (ohm.m) and ``line``. For ``"ves"``:
        ``ab2`` (m), ``mn2`` (m) and ``resistivity`` (ohm.m).

    Notes
    -----
    The profile table joins three lines, and the first is 530 m away
    from the second. Schlumberger array. Measured for the National
    Drinking Water Supply Program of Ivory Coast (PNAEP), 2012-2014.

    Lines 2 and 3 are lines 10 and 11 of the published field sheets
    (doi:10.5281/zenodo.5571534). WATex 0.3 gave them with values ten
    times too high.

    Examples
    --------
    >>> from watex.datasets import load_gbalo
    >>> load_gbalo(line=1).shape
    (10, 5)
    >>> load_gbalo("ves", sounding="SE2").head(2)
       ab2  mn2  resistivity
    0    1  0.4          294
    1    2  0.4          502
    """
    check_option(kind, ("erp", "ves"), "kind")
    if kind == "erp":
        return _profile("gbalo_erp", line)
    return _soundings("gbalo_ves", sounding)


@with_docs(_DOCS)
def load_tankesse(*, line: int | None = None) -> pd.DataFrame:
    """Load the resistivity profiles of Tankesse.

    Parameters
    ----------
    %(line)s

    Returns
    -------
    %(erp_returns)s

    Notes
    -----
    The table joins several lines. ``line`` changes where the
    coordinates jump by more than 100 m. The northing of station 980
    was published as 894887, a typing error of 1000 m. It is 895887
    here.

    Examples
    --------
    >>> from watex.datasets import load_tankesse
    >>> load_tankesse().groupby("line").size().tolist()
    [19, 49, 32]
    """
    return _profile("tankesse_erp", line)


@with_docs(_DOCS)
def load_boundiali(*, sounding: str | None = "SE1") -> pd.DataFrame:
    """Load the four soundings of Boundiali.

    Parameters
    ----------
    %(sounding)s

    Returns
    -------
    %(ves_returns)s
    """
    return _soundings("boundiali_ves", sounding)


@with_docs(_DOCS)
def load_semien(*, sounding: str | None = "SE1") -> pd.DataFrame:
    """Load the three soundings of Semien.

    Parameters
    ----------
    %(sounding)s

    Returns
    -------
    %(ves_returns)s
    """
    return _soundings("semien_ves", sounding)


def load_bagoue(
    *,
    return_X_y: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.Series]:
    """Load the 431 boreholes of the Bagoue region and their flow.

    Parameters
    ----------
    return_X_y : bool, default=False
        Return the features and the flow rate separately, for a model.

    Returns
    -------
    DataFrame, or (DataFrame, Series) if ``return_X_y`` is True
        ``borehole``; ``easting`` and ``northing`` (m, UTM zone 29N);
        ``power`` (m), ``magnitude`` (ohm.m), ``shape``, ``type`` and
        ``sfi`` of the anomaly; ``ohmic_area`` (ohm.m2); ``lwi``, the
        level of water inrush (m); ``geology``; ``flow``, the flow rate
        (m3/h).

    Notes
    -----
    ``sfi`` and ``ohmic_area`` were computed as in WATex 0.x.

    The authors changed the coordinates in the published data, to
    protect the places. Distances between boreholes, and scores in new
    areas, are therefore only indicative.

    The 431 boreholes stand on 294 different places only. Boreholes of
    one place must stay on the same side of a train and test split.
    Otherwise the score is too good.

    ``sfi`` is exactly 0 for 60 of the 61 dry boreholes, and for no
    other borehole. This value looks filled in after drilling, so a
    model that uses it learns the answer. Leave out the dry boreholes,
    or ``sfi`` and ``ohmic_area``, until it is explained.

    ``ohmic_area`` is missing for 7 boreholes and ``lwi`` for 14.
    ``lwi`` is known only after drilling, so do not use it to choose a
    drilling site.

    References
    ----------
    Kouadio et al. (2022), Water Resources Research,
    doi:10.1029/2021WR031623

    Examples
    --------
    >>> from watex.datasets import load_bagoue
    >>> X, y = load_bagoue(return_X_y=True)
    >>> X.shape, y.name
    ((431, 11), 'flow')
    """
    frame = _read("bagoue")
    if not return_X_y:
        return frame
    return frame.drop(columns="flow"), frame["flow"]


def load_hongliu(
    *,
    return_X_y: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.Series]:
    """Load the logging data of 11 boreholes of the Hongliu coal mine.

    Parameters
    ----------
    return_X_y : bool, default=False
        Return the logging data and K separately, for a model.

    Returns
    -------
    DataFrame, or (DataFrame, Series) if ``return_X_y`` is True
        One row for each layer: ``borehole``; ``depth_top`` and
        ``depth_bottom`` (m); ``strata``; ``thickness`` (m); the logs
        ``resistivity``, ``gamma_gamma``, ``natural_gamma``, ``sp``
        and ``short_distance_gamma``; ``aquifer_group``; ``k``, the
        permeability coefficient (m/d). ``aquifer_group`` and
        ``depth_bottom`` are not in ``X``.

    Notes
    -----
    K is known in 382 of the 1148 layers. A pumping test gives one K
    to all the layers of its section, so a borehole has one to three
    different values. Keep the layers of a borehole on the same side
    of a train and test split. Otherwise the score is far too good.

    References
    ----------
    Kouadio et al. (2025), Computers & Geosciences,
    doi:10.1016/j.cageo.2024.105819

    Examples
    --------
    >>> from watex.datasets import load_hongliu
    >>> X, k = load_hongliu(return_X_y=True)
    >>> X.shape, int(k.notna().sum())
    ((1148, 9), 382)
    """
    frame = _read("hongliu")
    if not return_X_y:
        return frame
    left_out = ["depth_bottom", "aquifer_group", "k"]
    return frame.drop(columns=left_out), frame["k"]


def load_mara(station: str = "New Mara Bridge") -> pd.DataFrame:
    """Load the flow and the turbidity of the Mara River, Kenya.

    One row for each hour, from June 2011 to December 2014, with long
    periods without a sensor. The values are the hourly means of those
    published by Dutton et al. (2018), in the public domain (CC0).

    Parameters
    ----------
    station : {"New Mara Bridge", "Emarti"}
        ``"Emarti"`` is upstream, some hours before for the water.

    Returns
    -------
    DataFrame
        ``date``, ``flow`` (m3/s) and ``turbidity`` (NTU).

    See Also
    --------
    load_mara_samples : The samples weighed in the laboratory.

    References
    ----------
    Dutton, C. L. et al. (2018). The influence of a semi-arid
    sub-catchment on suspended sediments in the Mara River, Kenya.
    PLOS ONE, 13, e0192828. https://doi.org/10.1371/journal.pone.0192828

    Data: https://doi.org/10.5061/dryad.d0397
    """
    check_option(station, ["New Mara Bridge", "Emarti"], "station")
    end = "_" + station.lower().replace(" ", "_")
    frame = _read("mara")
    names = {f"{c}{end}": c for c in ("flow", "turbidity")}
    frame = frame[["date", *names]].rename(columns=names)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.dropna(how="all", subset=["flow", "turbidity"])
    return frame.reset_index(drop=True)


def load_mara_samples() -> pd.DataFrame:
    """Load the 44 water samples of the Mara River, Kenya.

    Returns
    -------
    DataFrame
        ``station``, ``turbidity`` (NTU) and ``concentration`` of
        suspended matter (mg/L).

    See Also
    --------
    load_mara : The river, hour by hour, and the source of the data.
    """
    return _read("mara_samples")
