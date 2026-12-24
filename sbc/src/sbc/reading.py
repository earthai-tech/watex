"""Open the files of the field, and the examples of watex."""

from __future__ import annotations

import contextlib
import os
import re
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

import watex as wx
from watex.exceptions import SurveyError, WatexError, WatexWarning
from watex.interpretation import check_boreholes
from watex.io import _syscal
from watex.io._table import read_table
from watex.survey import (
    ElectricalSurvey,
    Shot,
    SpectralSurvey,
    SpreadSpectrumSurvey,
    gradient_factor,
)
from watex.utils.validation import find_columns

from . import rivers
from .project import (
    Fence,
    FieldMap,
    Item,
    Line,
    Profile,
    Sounding,
)

FILTER = (
    "Field data (*.csv *.txt *.xlsx *.xlsm *.xls *.dat *.wda *.WDA "
    "*.srs *.SRS *.bin *.BIN *.ws3 *.WS3 *.gdb *.GDB *.xyz *.XYZ);;"
    "All files (*)"
)
#: Fields that each kind of file can have. The first ones are needed.
FIELDS = {
    "sounding": (["ab2", "resistivity"], ["mn2"]),
    "profile": (["station", "resistivity"], ["easting", "northing"]),
    "map": (
        ["line", "station"],
        [
            *("resistivity", "chargeability", "potential"),
            *("voltage", "current", "easting", "northing"),
        ],
    ),
    "boreholes": (
        ["site"],
        [
            *("longitude", "latitude", "easting", "northing"),
            *("elevation", "flow", "depth", "weathered", "bedrock"),
            *("inflow", "static_level", "pump_depth"),
        ],
    ),
    "line": (
        ["a", "m"],
        [
            *("b", "n", "resistance", "resistivity"),
            *("chargeability", "phase", "error", "frequency"),
        ],
    ),
    "river": (
        ["date", "flow"],
        ["concentration", "turbidity", "rain", "site"],
    ),
    "contaminants": (["date"], ["end", "site"]),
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
    if path.suffix.lower() == ".srs":
        return open_together([path])
    if kind is None and path.suffix.lower() == ".dat":
        # Usually Res2dinv, but also the soundings of other programs.
        try:
            return _read_line(path, columns, sheet)
        except WatexError:
            for read in (_read_soundings, _read_profile):
                with contextlib.suppress(WatexError):
                    return read(path, columns, sheet)
            raise
    if path.suffix.lower() in (".map", ".mxd"):
        raise WatexError(_explain(path))
    if path.suffix.lower() in (".grd", ".asc"):
        raise WatexError(
            f"{path.name} is a grid: its measurements are not in it. "
            "Open the table or the database that it was made from."
        )
    if kind is None and path.suffix.lower() in (".gdb", ".xyz"):
        # The lines of Geosoft are usually those of one map.
        with contextlib.suppress(WatexError):
            return _read_map(path, columns, sheet)
    if kind is None and path.suffix.lower() == ".wda":
        kind = "line"
    if kind is None:
        kind = _syscal_kind(path)
        # A map needs several lines. One alone is a profile.
        kind = "profile" if kind == "map" else kind
    if kind is not None:
        return _READERS[kind](path, columns, sheet)
    reasons = []
    # From the most precise columns to the least precise ones.
    for name, read in _FINDERS.items():
        try:
            return read(path, columns, sheet)
        except WatexError as error:
            reasons.append(f"As a {name}: {error}")
    raise WatexError(
        f"SBC did not recognize {path.name}.\n\n" + "\n".join(reasons)
    )


def _explain(path: Path) -> str:
    """Name the files behind a map of Geosoft or ArcGIS."""
    text = f"{path.name} is a drawing, and SBC opens measurements."
    with contextlib.suppress(WatexError):
        links = wx.read_map_links(path)
        links = links[links["kind"].isin(["database", "table"])]
        if len(links):
            names = ", ".join(links["file"])
            text += f" Open what it shows: {names}."
    return text


def _syscal_kind(path: Path) -> str | None:
    """Say what a file of a Syscal holds. None for another file."""
    if path.suffix.lower() not in (".bin", ".txt"):
        return None
    with contextlib.suppress(OSError, WatexError):
        found = _syscal.load(path)
        if found is not None:
            return found.attrs["kind"]
    return None


def _read_line(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    if path.suffix.lower() not in (".dat", ".wda"):
        # A table with a column of frequencies is a SIP line.
        with contextlib.suppress(WatexError):
            found = wx.read_sip(path, columns=columns, sheet=sheet)
            return [Line(path.stem, found)]
    survey = wx.read_ert(path, columns=columns, sheet=sheet)
    return [Line(path.stem, survey)]


def sort_files(
    paths: list[Path],
) -> tuple[list[Path], list[list[Path]]]:
    """Separate single files from those that make one line together.

    The recordings of a folder are one line, and so can be several
    Res2dinv files, one for each frequency. Three lines or more of a
    Syscal, with the same A and B, are one map.
    """
    single, groups = [], {}
    lines = [p for p in paths if _syscal_kind(p) == "map"]
    if len(lines) >= 3:
        paths = [p for p in paths if p not in lines]
        groups[lines[0].parent, "map"] = lines
    for path in paths:
        if path.is_dir():
            inside = sorted(
                p for p in path.iterdir() if p.suffix.lower() == ".srs"
            )
            if not inside:
                raise WatexError(f"{path.name} has no .SRS file.")
            groups.setdefault((path, ".srs"), []).extend(inside)
        elif path.suffix.lower() in (".srs", ".dat"):
            key = path.parent, path.suffix.lower()
            groups.setdefault(key, []).append(path)
        else:
            single.append(path)
    together = []
    for (_, suffix), files in groups.items():
        if suffix == ".dat" and len(files) == 1:
            single += files
        else:
            together.append(files)
    return single, together


def open_together(paths: list[Path]) -> list[Item]:
    """Read recordings, or Res2dinv files, as few lines."""
    if paths[0].suffix.lower() == ".srs":
        return [Line(_shared_name(paths), wx.read_srs(paths))]
    if paths[0].suffix.lower() in (".bin", ".txt"):
        with as_notes() as notes:
            table = wx.read_gradient(paths)
        name = paths[0].parent.name
        return [FieldMap(name, table, notes=notes)]
    surveys = {path: wx.read_ert(path) for path in paths}
    found = _join(surveys)
    if found is not None:
        return [found]
    # Several lines, whose files end with F1, F2 and so on.
    lines: dict[str, dict[Path, ElectricalSurvey]] = {}
    for path, survey in surveys.items():
        name = re.sub(r"\d+$", "", path.stem)
        lines.setdefault(name, {})[path] = survey
    out = []
    for files in lines.values():
        found = _join(files) if len(files) > 1 else None
        if found is not None:
            out.append(found)
        else:
            out += [Line(path.stem, s) for path, s in files.items()]
    return out


def _join(surveys: dict[Path, ElectricalSurvey]) -> Line | None:
    """Make a SIP line. None if these files are not the same line."""
    known = [s.frequency for s in surveys.values()]
    if None in known or len(set(known)) < len(known):
        return None
    try:
        found = SpectralSurvey(
            {s.frequency: s for s in surveys.values()}
        )
    except WatexError:
        return None
    return Line(_shared_name(list(surveys)), found)


def _shared_name(paths: list[Path]) -> str:
    """Return the start that the names share, or the folder."""
    name = os.path.commonprefix([p.stem for p in paths])
    if paths[0].suffix.lower() == ".srs" and len(paths) > 1:
        name = paths[0].parent.name
    return re.sub(r"[\W_]+F?$", "", name) or paths[0].parent.name


def read_ground(
    path: str | Path,
    *,
    columns: tuple[str, str] | None = None,
    sheet: str | None = None,
) -> pd.DataFrame:
    """Read ``x`` and ``elevation``, in order and without repeats.

    ``columns`` has the names of both columns. Without them, watex
    looks for the usual names.
    """
    table, _ = read_table(path, sheet=sheet)
    if columns is None:
        found, _ = find_columns(table, ["x", "elevation"], [])
        columns = found["x"], found["elevation"]
    return clean_ground(
        pd.DataFrame(
            {
                name: pd.to_numeric(
                    table[column], errors="coerce"
                ).to_numpy()
                for name, column in zip(
                    ("x", "elevation"), columns, strict=True
                )
            }
        )
    )


def clean_ground(table: pd.DataFrame) -> pd.DataFrame:
    """Order the points, and take the mean of the repeated ones."""
    table = table.dropna()
    if table["x"].nunique() < 2:
        raise WatexError(
            "A topography needs at least two points, each with a "
            "distance and an elevation."
        )
    return table.groupby("x", as_index=False)["elevation"].mean()


def _read_soundings(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    found = wx.read_soundings(path, columns=columns, sheet=sheet)
    return [
        Sounding(
            path.stem if len(found) == 1 else name,
            table,
            array="wenner" if _is_wenner(table) else "schlumberger",
        )
        for name, table in found.items()
    ]


def _is_wenner(table: pd.DataFrame) -> bool:
    """Tell whether MN is one third of AB at every point."""
    return "mn2" in table and np.allclose(
        table["mn2"], table["ab2"] / 3, rtol=0.02
    )


def _read_profile(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    found = wx.read_profiles(path, columns=columns, sheet=sheet)
    if len(found) == 1:
        return [Profile(path.stem, t) for t in found.values()]
    return [Profile(name, table) for name, table in found.items()]


def _read_map(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    with as_notes() as notes:
        table = wx.read_gradient(path, columns=columns, sheet=sheet)
    if table["line"].nunique() < 3:
        raise WatexError("A map needs at least three lines.")
    if "easting" not in table and not pd.api.types.is_numeric_dtype(
        table["line"]
    ):
        raise WatexError(
            "A map needs the coordinates, or the distance of each "
            "line in the column of the lines."
        )
    return [FieldMap(path.stem, table, notes=notes)]


def _find_map(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    """Read a map if the file has more than some profiles."""
    (found,) = _read_map(path, columns, sheet)
    if not {"chargeability", "voltage"} & set(found.data):
        raise WatexError("There is no voltage or chargeability.")
    return [found]


def _read_boreholes(
    path: Path, columns: Mapping[str, str] | None, sheet: str | None
) -> list[Item]:
    with as_notes() as notes:
        table = wx.read_boreholes(path, columns=columns, sheet=sheet)
    if not {"longitude", "easting"} & set(table):
        raise WatexError("The places of the boreholes are absent.")
    found = FieldMap(path.stem, table, quantity="flow", notes=notes)
    return [found]


@contextlib.contextmanager
def as_notes():
    """Keep the warnings of watex, to write them in the messages."""
    notes: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", WatexWarning)
        yield notes
    notes += [str(w.message) for w in caught]


_READERS = {
    "river": rivers.read_rivers,
    "line": _read_line,
    "sounding": _read_soundings,
    "map": _read_map,
    "profile": _read_profile,
    "boreholes": _read_boreholes,
    "contaminants": rivers.read_analyses,
}
#: A file of an unknown kind must have more to be one of these.
_FINDERS = {
    **_READERS,
    "map": _find_map,
    "contaminants": rivers.find_analyses,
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
    return [Line("Simulated fracture and clay", survey)]


def _mapped() -> list[Item]:
    """Return a wet fracture zone that crosses eleven lines."""
    random = np.random.default_rng(0)
    line, station = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(-500, 501, 100.0), np.arange(-490, 491, 20.0)
        )
    )
    # Distances from a fracture zone, and from a body of clay.
    far = np.abs(0.8 * station + 0.6 * line - 60) / 45
    clay = np.hypot(station + 260, line - 250) / 110
    rho = 4000 / (1 + 5 * np.exp(-(far**2)) + 9 * np.exp(-(clay**2)))
    charge = 3 + 2 * np.exp(-(far**2)) + 9 * np.exp(-(clay**2))
    factor = gradient_factor(station, line, ab=2000, mn=20)
    noise = np.exp(random.normal(0, 0.05, (2, line.size)))
    table = pd.DataFrame(
        {
            "line": line,
            "station": station,
            "voltage": 1000 * 0.5 * rho * noise[0] / factor,
            "current": 0.5,
            "chargeability": charge * noise[1],
            "easting": 460000 + 0.77 * line + 0.64 * station,
            "northing": 790000 + 0.64 * line - 0.77 * station,
        }
    ).sort_values(["line", "station"], ignore_index=True)
    found = wx.read_gradient(table, ab=2000, mn=20)
    return [FieldMap("Simulated map", found)]


def _recorded() -> list[Item]:
    """Return a polarized zone under a hill, measured with SSIP.

    The cables add a phase that grows with the frequency and with
    their length, as in the field.
    """
    random = np.random.default_rng(0)
    plan = wx.make_survey("pole_dipole", n_electrodes=24, spacing=20)
    x = np.arange(0, 461, 20.0)
    hill = pd.DataFrame(
        {
            "x": x,
            "elevation": 100 + 35 * np.exp(-(((x - 230) / 90) ** 2)),
        }
    )
    plan = plan.with_topography(hill)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, m = mesh.fill(300), mesh.fill(0.03)
    zone = mesh.box(x=(200, 270), depth=(15, 60))
    rho[zone], m[zone] = 120, 0.25
    ground = wx.SpectralGround2D(mesh, rho, m, 1.0, 0.2)
    # Between these ones, the spectrum is a smooth curve.
    base = np.array([0.0625, 0.25, 0.5, 1.0])
    line = ground.simulate(plan, base, noise=0, phase_noise=0)
    frequency = 0.0625 * np.arange(1, 17)
    ratio = np.log(line.resistance) + 0.001j * line.phase
    curve = np.polynomial.polynomial.polyfit(np.log(base), ratio.T, 3)
    ratio = np.exp(
        np.polynomial.polynomial.polyval(np.log(frequency), curve)
    )
    place = plan.to_frame()
    far = place[["m", "n"]].mean(axis=1) - place["a"]
    cables = -4e-7 * far.to_numpy()[:, None] ** 2 * frequency
    true = ratio + 1j * np.abs(ratio) * cables
    shots = []
    for a, rows in place.groupby("a").indices.items():
        current = np.full((10, len(frequency)), 2 + 0j)
        voltage = true[rows][:, None] * current
        noise = random.normal(0, 0.002, (2, *voltage.shape))
        shots.append(
            Shot(
                name=f"at {a:g} m",
                a=float(a),
                b=np.inf,
                m=place["m"].to_numpy()[rows],
                n=place["n"].to_numpy()[rows],
                frequency=frequency,
                current=current,
                voltage=voltage * (1 + noise[0] + 1j * noise[1]),
            )
        )
    survey = SpreadSpectrumSurvey(shots, hill)
    return [Line("Simulated SSIP line on a hill", survey)]


def read_places(path: Path, names: list[str]) -> pd.DataFrame:
    """Return points of the lines, from a table or a GPS.

    A point belongs to the line that its name starts with. The order
    of the file is the order on the line.
    """
    try:
        table = wx.read_waypoints(path)
    except (WatexError, ValueError, KeyError, UnicodeError):
        table, _ = read_table(path)
    found, _ = find_columns(table, ["easting", "northing"], ["line"])
    texts = found.get("line")
    if texts is None:
        texts = next(
            (
                c
                for c in table.columns
                if str(c).strip().lower() in ("name", "profile", "nom")
            ),
            None,
        )
    if texts is None:
        raise SurveyError(
            "The table needs a column 'line' with the name of the "
            "line of each point."
        )
    points = table[texts].map(
        lambda v: f"{v:g}" if isinstance(v, float) else str(v)
    )
    plain = points.str.strip().str.lower()
    line = pd.Series(None, index=table.index, dtype=object)
    # `L10` is not a point of `L1`, so the longest name comes first.
    for name in sorted(names, key=len, reverse=True):
        start = plain.str.match(re.escape(name.lower()) + r"(?!\d)")
        line[start & line.isna()] = name
    if line.isna().all():
        raise SurveyError(
            f"No point of {path.name} has the name of a line: "
            f"{', '.join(names)}. Points are called "
            f"{', '.join(points.head(3))}."
        )
    out = pd.DataFrame(
        {
            "line": line,
            "easting": table[found["easting"]].astype(float),
            "northing": table[found["northing"]].astype(float),
        }
    )
    ground, _ = find_columns(table, [], ["elevation"])
    if "elevation" in ground:
        height = table[ground["elevation"]].astype(float)
        # Without all the heights, the ground of the lines is used.
        if height[line.notna()].notna().all():
            out["elevation"] = height
    return out.dropna().reset_index(drop=True)


def read_layers(path: Path) -> pd.DataFrame:
    """Return the boreholes of a view in 3D, if they can be drawn."""
    table, _ = read_table(path)
    # The same check as in the figure, but before it.
    check_boreholes(table)
    return table


def _crossed() -> list[Item]:
    """Return a buried channel of water that four lines cross."""
    lines = []
    places = {
        "West": [(20, 0), (20, 115)],
        "East": [(80, 0), (80, 115)],
        "South": [(0, 25), (115, 25)],
        "North": [(0, 85), (115, 85)],
    }
    plan = wx.make_survey(
        "wenner", n_electrodes=24, spacing=5, dipoles=range(1, 8)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    x, depth = mesh.centers[["x", "depth"]].to_numpy().T
    for i, (name, ends) in enumerate(places.items()):
        a, b = np.array(ends, dtype=float)
        place = a + x[:, None] / 115 * (b - a)
        # The channel goes from the south-west to the north-east.
        away = (place[:, 1] - 0.9 * place[:, 0] - 5) / 1.35
        wet = (away / 18) ** 2 + ((depth - 9) / 6) ** 2 < 1
        rho = np.where(depth > 16, 900, np.where(wet, 45, 260))
        ground = wx.Ground2D(mesh, rho)
        measured = ground.simulate(plan, noise=0.01, random_state=i)
        lines.append(Line(name, measured))
    points = pd.DataFrame(
        [(n, *p) for n, ends in places.items() for p in ends],
        columns=["line", "easting", "northing"],
    )
    return [*lines, Fence("Four lines in 3D", points)]


def _parallel() -> list[Item]:
    """Return gravel under clay, below five parallel lines."""
    from watex.forward import VolumeSolver
    from watex.mesh import Mesh3D

    plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=5)
    x = plan.electrodes["x"].to_numpy()
    apart = 10.0 * np.arange(5)
    place = np.array([(a, b) for b in apart for a in x])
    one = plan.data[list("abmn")].to_numpy()
    count = len(x)
    mesh = Mesh3D.from_places(place, (2.5, 5.0), 25)
    along, across, depth = mesh.centers.T
    # The gravel is thicker in an old river that crosses the lines.
    river = np.exp(-(((along - 30 - 0.8 * across) / 16) ** 2))
    bottom = 6 + 8 * river
    rho = np.where(depth < 3, 70, np.where(depth < bottom, 900, 120))
    solver = VolumeSolver(
        mesh,
        place,
        np.repeat(range(5), count),
        np.vstack([one + i * count for i in range(5)]),
    )
    voltage = solver.measure(rho).reshape(5, -1)
    rng = np.random.default_rng(4)
    voltage *= 1 + 0.02 * rng.standard_normal(voltage.shape)
    names = [f"P{i}" for i in range(1, 6)]
    lines = [
        Line(name, plan.with_data(resistance=some))
        for name, some in zip(names, voltage, strict=True)
    ]
    points = pd.DataFrame(
        {
            "line": np.repeat(names, 2),
            "easting": np.repeat(apart, 2),
            "northing": np.tile([0.0, x[-1]], 5),
        }
    )
    return [
        *lines,
        Fence("Five parallel lines", points, shown="block"),
    ]


EXAMPLES: dict[str, Callable[[], list[Item]]] = {
    "Four soundings of Boundiali": _boundiali,
    "Three profiles of Gbalo": _gbalo,
    "Simulated ERT and IP line": _simulated,
    "Simulated SSIP line on a hill": _recorded,
    "Simulated map of eleven lines": _mapped,
    "Simulated ERT lines that cross": _crossed,
    "Simulated ERT lines in parallel": _parallel,
    "Simulated river, with missing data": rivers.example_station,
    "Turbidity of the Mara River, Kenya": rivers.example_sensor,
    "Simulated basin of three rivers": rivers.example_basin,
}


def new_sounding() -> Sounding:
    """Return an empty table to fill by hand."""
    spacings = [
        *(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40, 50),
        *(60, 70, 80, 90, 100),
    ]
    return Sounding("New sounding", pd.DataFrame({"ab2": spacings}))
