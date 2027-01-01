"""Files to try the commands: field datasets and simulated surveys."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .. import datasets
from ..forward import (
    Ground2D,
    LayeredEarth,
    SpectralGround2D,
    source_response,
)
from ..hydrogeology import simulate_flow_tests
from ..iot import simulate_station
from ..mesh import Mesh2D
from ..survey import make_survey
from ..treatment import simulate_plant
from ..water import simulate_mine_water

#: Dates of the example of ``timelapse``, and how deep the water is.
DATES = {"March": 0.0, "May": 6.0, "July": 12.0}


def make_ert() -> pd.DataFrame:
    """Weathering, with a fracture zone and a pocket of clay."""
    return _two_bodies()[["a", "b", "m", "n", "resistance"]]


def make_ip() -> pd.DataFrame:
    """The same resistivity for clay and for salt water."""
    return _two_bodies()


def _two_bodies() -> pd.DataFrame:
    plan, mesh, resistivity, chargeability = _two_bodies_ground()
    ground = Ground2D(mesh, resistivity, chargeability=chargeability)
    return _table(ground.simulate(plan, random_state=0))


def _two_bodies_ground() -> tuple[Any, ...]:
    plan = make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = Mesh2D.from_survey(plan)
    clay = mesh.box(x=(35, 60), depth=(3, 14))
    salt = mesh.box(x=(95, 120), depth=(3, 14))
    resistivity, chargeability = mesh.fill(200), mesh.fill(5)
    resistivity[clay | salt] = 30
    chargeability[clay] = 60
    return plan, mesh, resistivity, chargeability


def make_landfill() -> pd.DataFrame:
    """Waste on a membrane, with a leak between 105 and 150 m."""
    plan = make_survey(
        "wenner", n_electrodes=48, spacing=5, dipoles=range(1, 15)
    )
    mesh = Mesh2D.from_survey(plan)
    ground = mesh.fill(300)
    ground[mesh.box(depth=(0, 12))] = 30
    ground[mesh.box(depth=(12, 13.5))] = 3000
    ground[mesh.box(x=(120, 126), depth=(11, 14))] = 8
    ground[mesh.box(x=(105, 150), depth=(13.5, 28))] = 8
    return _table(
        Ground2D(mesh, ground).simulate(plan, random_state=1)
    )


def make_target(part: str = "line") -> pd.DataFrame:
    """Leachate, clay and metal in a waste, or logs of wells."""
    if part == "wells":
        rows = [
            ("P1", 55, 0, 6, 0),
            ("P1", 55, 6, 16, 1),
            ("P1", 55, 16, 22, 0),
            ("P2", 70, 0, 6, 0),
            ("P2", 70, 6, 16, 1),
            ("P2", 70, 16, 20, 0),
            ("P3", 128, 0, 20, 0),
            ("P4", 90, 0, 18, 0),
        ]
        names = ["site", "x", "top", "bottom", "target"]
        return pd.DataFrame(rows, columns=names)
    plan = make_survey("dipole_dipole", n_electrodes=48, spacing=5)
    mesh = Mesh2D.from_survey(plan)
    rho, ip = mesh.fill(250), mesh.fill(3)
    waste = mesh.box(depth=(0, 18))
    rho[waste], ip[waste] = 25, 8
    for x, depth, value, size in (
        ((40, 75), (6, 16), 3, 40),
        ((110, 145), (5, 14), 5, 5),
        ((175, 200), (4, 12), 25, 60),
    ):
        body = mesh.box(x=x, depth=depth)
        rho[body], ip[body] = value, size
    ground = Ground2D(mesh, rho, chargeability=ip)
    return _table(ground.simulate(plan, random_state=0))


def make_water_content(part: str = "line") -> pd.DataFrame:
    """Waste with a wet base and a wet place, or samples of it."""
    plan = make_survey("dipole_dipole", n_electrodes=36, spacing=5)
    mesh = Mesh2D.from_survey(plan)
    content = mesh.fill(0.22)
    content[mesh.box(depth=(12, 100))] = 0.48
    content[mesh.box(x=(50, 80), depth=(4, 9))] = 0.40
    if part == "samples":
        rows = [
            (site, x, depth, value)
            for site, x, values in (
                ("B1", 40, (0.20, 0.25, 0.23, 0.46, 0.50)),
                ("B2", 65, (0.24, 0.37, 0.27, 0.44, 0.49)),
            )
            for depth, value in zip(
                (2, 6, 10, 14, 17), values, strict=True
            )
        ]
        names = ["site", "x", "depth", "water_content"]
        return pd.DataFrame(rows, columns=names)
    # Leachate of 0.5 ohm.m, that is 20 000 microS/cm.
    ground = Ground2D(mesh, 1.5 * 0.5 * content**-2.1)
    return _table(ground.simulate(plan, random_state=0))


def make_timelapse(date: str = "March") -> pd.DataFrame:
    """Water that enters the ground between 60 and 80 m."""
    plan = make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = Mesh2D.from_survey(plan)
    ground = mesh.fill(300)
    ground[mesh.box(depth=(0, 3))] = 100
    ground[mesh.box(x=(60, 80), depth=(0, DATES[date]))] *= 0.6
    survey = Ground2D(mesh, ground).simulate(
        plan, noise=0.007, random_state=list(DATES).index(date)
    )
    return _table(survey)


def make_sip() -> pd.DataFrame:
    """Two zones that differ only by their relaxation time."""
    plan = make_survey("dipole_dipole", n_electrodes=24, spacing=5)
    mesh = Mesh2D.from_survey(plan)
    left = mesh.box(x=(25, 45), depth=(3, 12))
    right = mesh.box(x=(70, 90), depth=(3, 12))
    chargeability, time = mesh.fill(0.02), mesh.fill(0.1)
    chargeability[left | right] = 0.25
    time[left], time[right] = 1, 0.03
    ground = SpectralGround2D(mesh, 100, chargeability, time)
    spectra = ground.simulate(plan, [0.05, 0.5, 5, 50], random_state=0)
    return pd.concat(
        [
            _table(survey).assign(frequency=frequency)
            for frequency, survey in zip(
                spectra.frequency, spectra.surveys, strict=True
            )
        ]
    )


def make_sp() -> pd.DataFrame:
    """One body at 15 m, under a potential that drifts."""
    station = np.arange(0, 301, 5.0)
    body = -60 * (1 + ((station - 90) / 15) ** 2) ** -1.5
    noise = np.random.default_rng(3).normal(0, 1.5, station.size)
    potential = (body + 0.03 * station + noise).round(1)
    return pd.DataFrame({"station": station, "potential": potential})


def make_sp_section() -> pd.DataFrame:
    """Water that leaves at 48 m and arrives at 107 m, 8 m deep.

    The ground is that of :func:`make_ert`.
    """
    _, mesh, resistivity, _ = _two_bodies_ground()
    station = np.arange(0, 156, 5.0)
    response = source_response(mesh, np.ravel(resistivity), station)
    current = np.zeros(response.shape[1])
    for x, sign in ((48, -1), (107, 1)):
        body = np.ravel(mesh.box(x=(x - 4, x + 4), depth=(6, 10)))
        current[body] = sign / body.sum()
    potential = response @ current
    potential *= 60 / np.abs(potential).max()
    noise = np.random.default_rng(0).normal(0, 1, station.size)
    potential = (potential - potential[0] + noise).round(1)
    return pd.DataFrame({"station": station, "potential": potential})


def make_hydraulic(part: str = "tests") -> pd.DataFrame:
    """A layer of sand that a channel of clay cuts at 30 m."""
    plan = make_survey("dipole_dipole", n_electrodes=25, spacing=2.5)
    mesh = Mesh2D.from_survey(plan)
    k = mesh.fill(3e-5)
    k[mesh.box(depth=(3, 9))] = 3e-4
    k[mesh.box(x=(30, 60), depth=(3, 9))] = 5e-5
    k[mesh.box(depth=(9, np.inf))] = 1e-5
    if part == "line":
        ground = Ground2D(mesh, 100 * (k / 1e-4) ** 0.4)
        return _table(ground.simulate(plan, random_state=0))
    places = [
        (x, depth)
        for x in (17.5, 30, 42.5)
        for depth in (2.5, 5, 7.5, 10, 12.5)
    ]
    tests = simulate_flow_tests(mesh, k, places, random_state=0)
    return tests.round(4)


#: Places of the campaign: rock, station of the fracture (m), its
#: width (m), its contrast (ohm.m), and depth of the fresh rock (m).
_PLACES = {
    "Village_A": ("GRANITES", 120, 25, 260, 24),
    "Village_B": ("GRANITES", 60, 12, 60, 9),
    "Village_C": ("VOLCANO-SEDIM. SCHISTS", 150, 40, 420, 32),
    "Village_D": ("GNEISS-MIGMATITES", 90, 18, 110, 14),
}


def make_campaign() -> dict[str, pd.DataFrame]:
    """The files of four villages, and the boreholes of Bagoue."""
    random = np.random.default_rng(0)
    station = np.arange(0, 201, 10.0)
    ab2 = np.array(
        [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150.0]
    )
    files = {"known.csv": load_bagoue("known")}
    rows = []
    for name, (rock, place, width, drop, rock_top) in _PLACES.items():
        fracture = drop * np.exp(-(((station - place) / width) ** 2))
        rho = 600 - fracture + random.normal(0, 8, station.size)
        files[f"profiles/{name}.csv"] = pd.DataFrame(
            {"station": station, "resistivity": rho.round()}
        )
        layers = LayeredEarth([250, 60, 1500], [1.5, rock_top - 1.5])
        rho = layers.response(ab2) * random.normal(1, 0.02, ab2.size)
        files[f"soundings/{name}.csv"] = pd.DataFrame(
            {"AB/2": ab2, "resistivity": rho.round(1)}
        )
        rows.append({"site": name, "geology": rock})
    files["places.csv"] = pd.DataFrame(rows)
    return files


def make_erp_map() -> pd.DataFrame:
    """Eleven lines over a fracture zone and a pocket of clay."""
    random = np.random.default_rng(0)
    line, station = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(-500, 501, 100), np.arange(-490, 491, 20)
        )
    )
    band = np.exp(-(((0.8 * station + 0.6 * line - 60) / 45) ** 2))
    clay = np.exp(
        -(((station + 260) ** 2 + (line - 250) ** 2) / 110**2)
    )
    noise = np.exp(random.normal(0, 0.05, (2, line.size)))
    table = pd.DataFrame(
        {
            "line": line,
            "station": station,
            "resistivity": 4000 / (1 + 5 * band + 9 * clay) * noise[0],
            "chargeability": (3 + 2 * band + 9 * clay) * noise[1],
            "easting": 300000 + 0.77 * line + 0.64 * station,
            "northing": 800000 + 0.64 * line - 0.77 * station,
        }
    )
    return table.sort_values(["line", "station"]).round(2)


def make_inflows() -> pd.DataFrame:
    """Fourteen invented boreholes, two of them dry."""
    return pd.DataFrame(
        {
            "borehole": [f"F{i}" for i in range(1, 15)],
            "weathered": [32, 41, 28, 36, 22, 45, 30]
            + [38, 26, 34, 40, 29, 35, 31],
            "depth": [66, 82, 60, 75, 70, 90, 62]
            + [80, 85, 72, 98, 64, 78, 92],
            "inflow": ["48", "58 - 74", "42", "55", None, "71"]
            + ["46 - 57", "62", "38", "51 - 66", "88", "49"]
            + ["60 - 70", None],
            "flow": [2.4, 5, 1.1, 0.8, None, 3, 6]
            + [1.5, 0.7, 4, 0.9, 2, 7, None],
        }
    )


#: Days when the turbidity sensor of ``river`` did not work.
RIVER_GAPS = (
    ("2021-11-20", "2021-12-14"),
    ("2022-06-05", "2022-06-24"),
    ("2022-12-10", "2023-01-08"),
)


def simulate_river() -> pd.DataFrame:
    """Three years of a river, without any gap.

    Its floods wash a stock of loose soil that needs weeks to come
    back, so the same flow does not always carry the same matter.
    """
    random = np.random.default_rng(3)
    dates = pd.date_range("2021-01-01", "2023-12-31", freq="1D")
    day = np.arange(len(dates))
    season = 0.5 + 0.5 * np.cos(2 * np.pi * (day - 20) / 365.25)
    storm = random.random(day.size) < 0.12 + 0.2 * season
    rain = np.round(storm * random.gamma(1.1, 14, day.size), 1)
    flow, matter = np.empty(day.size), np.empty(day.size)
    fast, slow, stock = 0.0, 40.0, 1.0
    for i, water in enumerate(rain):
        fast = 0.45 * fast + water
        slow = 0.96 * slow + water
        flow[i] = 5 + 4 * season[i] + 0.9 * fast + 0.05 * slow
        matter[i] = 25 * (flow[i] / 10) ** 1.5 * stock**1.3
        matter[i] *= np.exp(0.02 * water)
        stock += (1.5 - stock) / 25
        stock *= np.exp(-0.012 * fast)
    matter *= np.exp(random.normal(0, 0.15, day.size))
    return pd.DataFrame(
        {
            "date": dates,
            "flow": flow.round(2),
            "rain": rain,
            "concentration": matter.round(1),
        }
    )


def make_river() -> pd.DataFrame:
    """The same river, with three gaps in its concentration."""
    table = simulate_river()
    for start, end in RIVER_GAPS:
        lost = table["date"].between(start, end)
        table.loc[lost, "concentration"] = np.nan
    return table


#: Usual content of the matter (mg/kg), its spread, its content in a
#: flood compared with low water, and its change each year.
CONTENTS = {
    "As": (14.0, 0.18, 0.95, 0.0),
    "Cd": (0.45, 0.25, 0.85, -0.05),
    "Cr": (75.0, 0.12, 1.0, 0.0),
    "Cu": (42.0, 0.22, 0.80, 0.0),
    "Ni": (41.0, 0.12, 1.0, 0.0),
    "Pb": (31.0, 0.18, 0.90, -0.04),
    "Zn": (135.0, 0.18, 0.85, 0.0),
    "total PCB": (0.030, 0.45, 0.60, -0.14),
}


def simulate_contents() -> pd.DataFrame:
    """Content of the matter of ``river``, for each day (mg/kg).

    It is higher in summer, when little clean soil arrives.
    """
    river = simulate_river()
    random = np.random.default_rng(8)
    date = river["date"]
    highest = river["flow"].groupby(date.dt.year).max().median()
    flood = (river["flow"] > highest / 2).to_numpy()
    day = date.dt.day_of_year.to_numpy()
    summer = np.cos(2 * np.pi * (day - 205) / 365.25)
    years = np.arange(len(date)) / 365.25
    keep = np.exp(-1 / 30)
    out = {"date": date}
    for name, (usual, spread, wet, change) in CONTENTS.items():
        noise = random.normal(size=len(date))
        for i in range(1, len(noise)):
            noise[i] *= np.sqrt(1 - keep**2)
            noise[i] += keep * noise[i - 1]
        level = 0.8 * spread * noise + 0.9 * spread * summer
        level += change * (years - 1.5)
        out[name] = usual * np.exp(level) * np.where(flood, wet, 1)
    return pd.DataFrame(out)


def make_contaminants() -> pd.DataFrame:
    """Samples of a particle trap: four weeks in each five."""
    river, contents = simulate_river(), simulate_contents()
    weight = river["flow"] * river["concentration"]
    random = np.random.default_rng(9)
    rows = []
    for start in pd.date_range("2021-01-04", "2023-11-27", freq="35D"):
        end = start + pd.Timedelta("28D")
        here = river["date"].between(start, end)
        row = {"start": start, "end": end}
        for name in CONTENTS:
            value = np.average(
                contents[name][here], weights=weight[here]
            )
            row[name] = value * np.exp(random.normal(0, 0.05))
        rows.append(row)
    table = pd.DataFrame(rows)
    table["total PCB"] *= 1000
    digits = {"As": 1, "Cd": 2, "Cr": 0, "Cu": 1, "Ni": 1, "Pb": 1}
    table = table.round({**digits, "Zn": 0, "total PCB": 1})
    return table.rename(columns={"total PCB": "total PCB (µg/kg)"})


#: Tributaries of ``basin``: mean flow (m3/s), day of the year with
#: most rain, concentration at this flow (mg/L), lead (mg/kg).
TRIBUTARIES = {
    "alpine": (60, 170, 60, 25),
    "southern": (30, 330, 120, 35),
    "northern": (90, 20, 25, 45),
}


def make_basin() -> dict[str, pd.DataFrame]:
    """Three tributaries, their outlet, and the lead of each one.

    Between them, matter settles at low water and leaves in the
    floods, and a town adds lead.
    """
    random = np.random.default_rng(1)
    dates = pd.date_range("2018-09-01", "2022-08-31")
    number = len(dates)
    day = dates.day_of_year.to_numpy()
    files, lead = {}, {}
    water, flux = np.zeros(number), np.zeros(number)
    metal = np.zeros(number)
    for name, (usual, peak, matter, pb) in TRIBUTARIES.items():
        season = 0.6 + 0.4 * np.cos(2 * np.pi * (day - peak) / 365.25)
        storm = random.random(number) < 0.12 * season
        rain = storm * random.gamma(1, 1.6, number)
        flood = np.zeros(number)
        for i in range(1, number):
            flood[i] = 0.6 * flood[i - 1] + rain[i]
        flow = usual * season * (1 + flood)
        content = matter * (flow / usual) ** 1.3
        content *= np.exp(random.normal(0, 0.2, number))
        files[name] = (flow, content)
        water, flux = water + flow, flux + flow * content
        metal += flow * content * pb
        lead[name] = np.full(number, float(pb))
    calm = water < np.quantile(water, 0.9)
    left, bed = np.empty(number), 0.0
    for i in range(number):
        moved = -0.35 * flux[i] if calm[i] else 0.25 * bed
        bed -= moved
        left[i] = flux[i] + moved
    files["outlet"] = (water, left / water)
    lead["outlet"] = 1.7 * metal / flux
    out, rows = {}, []
    for name, (flow, content) in files.items():
        out[f"{name}.csv"] = pd.DataFrame(
            {
                "date": dates,
                "flow": flow.round(1),
                "concentration": content.round(1),
            }
        )
        for i in range(10, number, 30):
            value = lead[name][i] * np.exp(random.normal(0, 0.1))
            rows.append(
                {"site": name, "date": dates[i], "Pb": round(value, 1)}
            )
    return out | {"lead.csv": pd.DataFrame(rows)}


def make_plant() -> dict[str, pd.DataFrame]:
    """The records of a plant, its jar tests and its hand samples."""
    plant = simulate_plant()
    return {
        "records.csv": plant.records,
        "jar_tests.csv": plant.jars,
        "samples.csv": plant.samples,
    }


def make_pumping() -> pd.DataFrame:
    """The drawdown in a borehole of 0.1 m that gives 6 m3/h."""
    from scipy.special import exp1

    time = np.array(
        [1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, 120]
        + [180, 240, 360, 480, 720]
    )
    transmissivity, storativity = 4e-4, 3e-4
    u = 0.1**2 * storativity / (4 * transmissivity * time * 60)
    drawdown = 6 / 3600 / (4 * np.pi * transmissivity) * exp1(u)
    drawdown += np.random.default_rng(1).normal(0, 0.01, time.size)
    return pd.DataFrame(
        {"time": time, "level": 11.8 + drawdown}
    ).round(2)


def make_step_test() -> pd.DataFrame:
    """Four flows of one hour, with the depth of the water."""
    return pd.DataFrame(
        {"flow": [2, 4, 6, 8], "level": [13.0, 14.6, 16.9, 19.5]}
    )


def make_water() -> pd.DataFrame:
    """Four samples, two of them above a limit."""
    return pd.DataFrame(
        {
            "site": ["F1", "F2", "F3", "F4"],
            "Ca": [48, 60, 9, 75],
            "Mg": [12, 18, 4, 20],
            "Na": [14, 45, 110, 30],
            "K": [2, 6, 3, 4],
            "HCO3": [214, 150, 300, 210],
            "Cl": [12, 85, 15, 25],
            "SO4": [8, 25, 12, 20],
            "NO3": [4, 92, 2, 10],
            "F": [0.4, 0.3, 2.6, 1.2],
        }
    )


def load_bagoue(part: str | None = None) -> pd.DataFrame:
    """The boreholes of Bagoue, or two parts to rank sites.

    The part ``new`` has 20 boreholes, without their flow.
    """
    table = datasets.load_bagoue()
    if part is None:
        return table
    # A draw, because the file follows the order of the surveys.
    chosen = np.random.default_rng(0).permutation(len(table))[:20]
    new = table.index.isin(chosen)
    if part == "known":
        return table[~new]
    return table[new].drop(columns="flow")


def load_gbalo(
    line: int | None = None, sounding: str | None = None
) -> pd.DataFrame:
    """The profiles of Gbalo, or one of its soundings."""
    if sounding is not None:
        return datasets.load_gbalo("ves", sounding=sounding)
    return datasets.load_gbalo(line=line)


FIELD: dict[str, Callable[..., Any]] = {
    name.removeprefix("load_").replace("_", "-"): getattr(
        datasets, name
    )
    for name in datasets.__all__
} | {"bagoue": load_bagoue, "gbalo": load_gbalo}
SIMULATED: dict[str, Callable[..., Any]] = {
    "ert": make_ert,
    "madf": make_landfill,
    "timelapse": make_timelapse,
    "ip": make_ip,
    "target": make_target,
    "water-content": make_water_content,
    "sip": make_sip,
    "sp": make_sp,
    "sp-section": make_sp_section,
    "erp-map": make_erp_map,
    "inflows": make_inflows,
    "pumping": make_pumping,
    "step-test": make_step_test,
    "hydraulic-section": make_hydraulic,
    "water": make_water,
    "river": make_river,
    "contaminants": make_contaminants,
}


def make_mine_water() -> dict[str, pd.DataFrame]:
    """The water of a mine, its daily batches, and invented costs."""
    mine = simulate_mine_water()
    costs = pd.DataFrame(
        [
            ("water sold", "income", "m3", 500, 450, 520, None),
            ("chemicals", "cost", "m3", 190, 150, 260, None),
            ("energy", "cost", "m3", 60, 45, 90, None),
            ("staff", "cost", "year", 24e6, 22e6, 30e6, None),
            ("analyses", "cost", "year", 6e6, 5e6, 9e6, None),
            ("plant", "investment", "", 90e6, 80e6, 130e6, 12),
        ],
        columns=[
            *("name", "kind", "basis", "amount", "low", "high"),
            "life",
        ],
    )
    return {
        "samples.csv": mine.samples,
        "flow.csv": mine.flow,
        "batches.csv": mine.batches,
        "costs.csv": costs,
    }


def make_station() -> dict[str, pd.DataFrame]:
    """One station, a river with three, and the parts of a board."""
    one, river = simulate_station(), simulate_station(sites=3)
    parts = pd.DataFrame(
        [
            ("board asleep", 3.7, 0.5, None, "always"),
            ("board awake", 3.7, 60, 40, "measure"),
            ("probes", 5.0, 120, 30, "measure"),
            ("network", 3.7, 250, 40, "message"),
        ],
        columns=["name", "volts", "current", "seconds", "per"],
    )
    return {
        "records.csv": one.records,
        "visits.csv": one.visits,
        "events.csv": one.events,
        "samples.csv": one.samples,
        "river.csv": river.records,
        "river_visits.csv": river.visits,
        "parts.csv": parts,
    }


#: Examples of several files, that need a folder.
FOLDERS: dict[str, Callable[[], dict[str, pd.DataFrame]]] = {
    "campaign": make_campaign,
    "basin": make_basin,
    "plant": make_plant,
    "mine-water": make_mine_water,
    "station": make_station,
}


def _table(survey: Any) -> pd.DataFrame:
    keep = ["a", "b", "m", "n", "resistance", "chargeability", "phase"]
    table = survey.to_frame()
    return table[[c for c in keep if c in table]].round(6)
