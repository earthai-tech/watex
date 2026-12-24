from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.registry import Reference, register
from ...api.typing import ArrayLike, SurveyLike
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    NOT_NEGATIVE,
    NUMBER,
    POSITIVE,
    StrOptions,
)
from ...decorators import with_docs
from ...exceptions import SurveyError, ValidationError
from ...io import read_erp
from ...survey._operation import OPERATION
from ...utils.validation import check_series
from . import _anomaly, _watex1

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_METHODS = ("shoulders", "watex1")
_DEFAULT_DIPOLE = 10.0
# Distance kept around a constraint, in dipole lengths.
_BUFFER = 3

_PAPER = Reference(
    authors=(
        "Kouadio, Kouao Laurent",
        "Kouame, Loukou Nicolas",
        "Drissa, Coulibaly",
        "Mi, Binbin",
        "Kouamelan, Kouamelan Serge",
        "Gnoleba, Serge Pacôme Déguine",
        "Zhang, Hongyu",
        "Xia, Jianghai",
    ),
    year=2022,
    title=(
        "Groundwater Flow Rate Prediction From Geo-Electrical "
        "Features Using Support Vector Machines"
    ),
    journal="Water Resources Research",
    volume="58",
    pages="e2021WR031623",
    doi="10.1029/2021WR031623",
)


@register(
    "erp.anomaly",
    summary="Drilling station and anomaly parameters of a profile",
    status="experimental",
    assumptions=(
        "One straight line, constant electrode spacing. The numeric "
        "limits of shapes and types come from WATex, not from the "
        "paper."
    ),
    reference=_PAPER,
)
@with_docs(SHARED_DOCS)
class ResistivityProfiling(BaseSurveyModel):
    """Find where to drill on an electrical resistivity profile.

    The drilling station is the most conductive one, unless you choose
    it. WATex then describes the conductive anomaly around it.

    Parameters
    ----------
    station : float, optional
        Position of the drilling station, in metres. By default, the
        station with the lowest resistivity.
    constraints : sequence of float or dict, optional
        Positions where drilling is not possible, in metres. A dict
        also gives the reason: ``{120: "waste site"}``.
    buffer : float, optional
        Distance kept around each constraint, in metres. By default,
        three dipole lengths.
    dipole : float, optional
        Dipole length, in metres. By default, the usual distance
        between two stations.
    method : {"shoulders", "watex1"}, default="shoulders"
        How the anomaly is measured. ``"shoulders"`` goes up to the
        shoulder on each side, as in Figure 5 of the paper.
        ``"watex1"`` gives the numbers of WATex 0.3.3, which takes
        three stations on each side.
    %(verbose)s

    Attributes
    ----------
    station_ : float
        Drilling station (m).
    resistivity_ : float
        Resistivity at the drilling station (ohm.m).
    power_ : float
        Width of the anomaly (m).
    magnitude_ : float
        Highest minus lowest resistivity in the anomaly (ohm.m).
    shape_ : {"W", "U", "V", "H", "K", "C", "M"}
        Shape of the anomaly.
    type_ : {"EC", "CB2P", "NC", "CP"}
        Extensive conductive zone, contact between two planes, narrow
        conductive zone or conductive plane.
    sfi_ : float
        Pseudo-fracturing index, from 0 to 1.414.
    zone_ : DataFrame
        Stations of the anomaly.
    coordinates_ : dict
        Coordinates of the drilling station, when the data has them.
    data_ : DataFrame
        The profile, as WATex read it.
    fit_log_ : list of str
        What WATex decided, such as a renamed column.

    References
    ----------
    Kouadio et al. (2022), Water Resources Research,
    doi:10.1029/2021WR031623

    Examples
    --------
    >>> import watex as wx
    >>> line = wx.datasets.load_gbalo(line=3)
    >>> erp = wx.ResistivityProfiling().fit(line)
    >>> erp.station_, erp.power_, erp.shape_
    (360.0, 40.0, 'V')

    Avoid a place where drilling is not possible:

    >>> erp = wx.ResistivityProfiling(constraints=[360]).fit(line)
    >>> erp.station_
    320.0
    """

    _kind = "Electrical resistivity profiling"
    _reader = staticmethod(read_erp)
    _results = {
        "station": "m",
        "resistivity": "ohm.m",
        "power": "m",
        "magnitude": "ohm.m",
        "shape": "",
        "type": "",
        "sfi": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "station": [*NUMBER, None],
        "constraints": "no_validation",
        "buffer": [*NOT_NEGATIVE, None],
        "dipole": [*POSITIVE, None],
        "method": [StrOptions(_METHODS)],
    }

    def __init__(
        self,
        *,
        station: float | None = None,
        constraints: Iterable[float]
        | Mapping[float, str]
        | None = None,
        buffer: float | None = None,
        dipole: float | None = None,
        method: str = "shoulders",
        verbose: int | bool | None = None,
    ) -> None:
        self.station = station
        self.constraints = constraints
        self.buffer = buffer
        self.dipole = dipole
        self.method = method
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike | ArrayLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> ResistivityProfiling:
        """Find the drilling station and measure its anomaly.

        Parameters
        ----------
        %(data_survey)s
            A list of resistivities also works. Stations are then one
            dipole length apart, 10 m by default.
        %(columns)s
        %(sheet)s

        Returns
        -------
        ResistivityProfiling
            The fitted object.
        """
        frame, log = self._read(data, columns, sheet)
        position = frame["station"].to_numpy()
        line = frame["resistivity"].to_numpy()
        if len(line) < 3:
            raise SurveyError(
                f"A profile needs at least 3 stations, got "
                f"{len(line)}."
            )
        dipole = self.dipole or float(np.median(np.diff(position)))
        chosen = self._choose(position, line, dipole, log)

        if self.method == "watex1":
            first, last = _watex1.find_zone(line, chosen)
            values, x = (
                line[first : last + 1],
                position[first : last + 1],
            )
            # WATex 0.3.3 takes the first equal value of the zone.
            inside = int(np.argmax(values == line[chosen]))
            shape = _watex1.anomaly_shape(values, inside)
            kind = _watex1.anomaly_type(line)
            sfi = _watex1.pseudo_fracturing_index(values, x, inside)
        else:
            zone = first, last = _anomaly.find_zone(line, chosen)
            values, x = (
                line[first : last + 1],
                position[first : last + 1],
            )
            shape = _anomaly.anomaly_shape(line, position, zone)
            kind = _anomaly.anomaly_type(
                line, position, chosen, zone, dipole
            )
            sfi = _anomaly.pseudo_fracturing_index(values, x)
            if chosen in (0, len(line) - 1):
                log.append(
                    "The drilling station is at the end of the line, "
                    "so the anomaly may continue. Extend the line."
                )

        self.data_ = frame
        self.zone_ = frame.iloc[first : last + 1].reset_index(
            drop=True
        )
        self.coordinates_ = {
            name: float(frame[name].iloc[chosen])
            for name in frame
            if name not in ("station", "resistivity", *OPERATION)
        }
        self.station_ = float(position[chosen])
        self.resistivity_ = float(line[chosen])
        self.power_ = float(np.ptp(x))
        self.magnitude_ = float(np.ptp(values))
        self.shape_ = shape
        self.type_ = kind
        self.sfi_ = sfi
        return self._finish(log)

    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the profile, its anomaly and the drilling station.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_profile

        self._check_fitted()
        return plot_profile(self, ax)

    def _read(
        self,
        data: SurveyLike | ArrayLike,
        columns: Mapping[str, str] | None,
        sheet: str | int | None,
    ) -> tuple[pd.DataFrame, list[str]]:
        is_values = isinstance(
            data, (list, tuple, np.ndarray, pd.Series)
        )
        if not is_values:
            frame = read_erp(data, columns=columns, sheet=sheet)
            return frame, list(frame.attrs["log"])
        line = check_series(data, "resistivity", positive=True)
        step = self.dipole or _DEFAULT_DIPOLE
        frame = pd.DataFrame(
            {
                "station": np.arange(len(line)) * step,
                "resistivity": line,
            }
        )
        return frame, [f"Stations were set {step:g} m apart."]

    def _choose(
        self,
        position: np.ndarray,
        line: np.ndarray,
        dipole: float,
        log: list[str],
    ) -> int:
        """Return the index of the drilling station."""
        forbidden, reasons = _forbidden(self.constraints)
        buffer = (
            _BUFFER * dipole if self.buffer is None else self.buffer
        )
        distance = np.abs(position[:, None] - forbidden[None, :])
        free = ~(distance <= buffer).any(axis=1)

        if self.station is not None:
            chosen = _find_station(self.station, position)
            if not free[chosen]:
                near = forbidden[int(np.argmin(distance[chosen]))]
                log.append(
                    f"Station {position[chosen]:g} is within "
                    f"{buffer:g} m of the constraint at "
                    f"{near:g}{reasons[near]}."
                )
            return chosen
        if not free.any():
            raise SurveyError(
                "The constraints leave no station to drill. Use a "
                f"smaller `buffer` (now {buffer:g} m), or measure "
                "another line."
            )
        chosen = int(np.argmin(np.where(free, line, np.inf)))
        lowest = int(np.argmin(line))
        if line[lowest] < line[chosen]:
            log.append(
                f"Station {position[lowest]:g} is more conductive, "
                f"but it is within {buffer:g} m of a constraint."
            )
        return chosen


def _forbidden(
    constraints: Any,
) -> tuple[np.ndarray, dict[float, str]]:
    if constraints is None:
        return np.empty(0), {}
    if isinstance(constraints, (str, int, float, np.number)):
        raise ValidationError(
            "`constraints` must be a list of positions in metres, "
            f"such as [120, 250], got {constraints!r}."
        )
    places = check_series(list(constraints), "constraints", min_size=0)
    reasons = dict.fromkeys(places, "")
    if isinstance(constraints, Mapping):
        reasons = {
            place: f" ({text})"
            for place, text in zip(
                places, constraints.values(), strict=True
            )
        }
    return places, reasons


def _find_station(station: float, position: np.ndarray) -> int:
    nearest = int(np.argmin(np.abs(position - station)))
    if not np.isclose(position[nearest], station):
        raise ValidationError(
            f"No station at {station:g} m. The nearest one is at "
            f"{position[nearest]:g} m."
        )
    return nearest
