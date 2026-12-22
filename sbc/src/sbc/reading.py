"""Open the files of the field, and the examples of watex."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

import watex as wx
from watex.exceptions import WatexError

from .project import Item, Line, Profile, Sounding

FILTER = (
    "Field data (*.csv *.txt *.xlsx *.xlsm *.xls *.dat *.wda *.WDA);;"
    "All files (*)"
)
#: Fields that each kind of file can have. The first ones are needed.
FIELDS = {
    "sounding": (["ab2", "resistivity"], ["mn2"]),
    "profile": (["station", "resistivity"], ["easting", "northing"]),
    "line": (
        ["a", "m"],
        [
            *("b", "n", "resistance", "resistivity"),
            *("chargeability", "phase", "error"),
        ],
    ),
}


def open_file(
    path: str | Path,
    kind: str | None = None,
    *,
    columns: Mapping[str, str] | None = None,
    sheet: str | None = None,
) -> list[Item]:
    """Read a file. Without ``kind``, find out what it holds."""
    path = Path(path)
    if kind is None and path.suffix.lower() in (".dat", ".wda"):
        kind = "line"
    if kind is not None:
        return _READERS[kind](path, columns, sheet)
    reasons = []
    # From the most precise columns to the least precise ones.
    for name, read in _READERS.items():
        try:
            return read(path, columns, sheet)
        except WatexError as error:
            reasons.append(f"As a {name}: {error}")
    raise WatexError(
        f"SBC did not recognize {path.name}.\n\n" + "\n".join(reasons)
    )


def _read_line(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    survey = wx.read_ert(path, columns=columns, sheet=sheet)
    line = Line(path.stem, survey)
    if line.is_polarized:
        line.method = "IP"
    return [line]


def _read_soundings(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    found = wx.read_soundings(path, columns=columns, sheet=sheet)
    if len(found) == 1:
        return [Sounding(path.stem, t) for t in found.values()]
    return [Sounding(name, table) for name, table in found.items()]


def _read_profile(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    return [
        Profile(
            path.stem, wx.read_erp(path, columns=columns, sheet=sheet)
        )
    ]


_READERS = {
    "line": _read_line,
    "sounding": _read_soundings,
    "profile": _read_profile,
}


def _boundiali() -> list[Item]:
    table = wx.datasets.load_boundiali(sounding=None)
    return [
        Sounding(f"Boundiali {name}", data)
        for name, data in wx.read_soundings(table).items()
    ]


def _gbalo() -> list[Item]:
    return [
        Profile(
            f"Gbalo line {n}",
            wx.read_erp(wx.datasets.load_gbalo(line=n)),
        )
        for n in (1, 2, 3)
    ]


def _simulated() -> list[Item]:
    """Return a wet fracture and a pocket of clay, as in the README."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, charge = mesh.fill(700), mesh.fill(4)
    rho[mesh.box(x=(40, 52), depth=(4, 40))] = 45
    clay = mesh.box(x=(95, 120), depth=(4, 15))
    rho[clay], charge[clay] = 40, 70
    ground = wx.Ground2D(mesh, rho, chargeability=charge)
    survey = ground.simulate(plan, noise=0.02, random_state=0)
    return [Line("Simulated fracture and clay", survey, method="IP")]


EXAMPLES: dict[str, Callable[[], list[Item]]] = {
    "Four soundings of Boundiali": _boundiali,
    "Three profiles of Gbalo": _gbalo,
    "Simulated ERT and IP line": _simulated,
}


def new_sounding() -> Sounding:
    """Return an empty table to fill by hand."""
    spacings = [
        *(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40, 50),
        *(60, 70, 80, 90, 100),
    ]
    return Sounding("New sounding", pd.DataFrame({"ab2": spacings}))
