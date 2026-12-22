"""Files to try the commands: field datasets and simulated surveys."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .. import datasets
from ..forward import Ground2D, SpectralGround2D
from ..mesh import Mesh2D
from ..survey import make_survey

#: Dates of the example of ``timelapse``, and how deep the water is.
DATES = {"March": 0.0, "May": 6.0, "July": 12.0}


def make_ert() -> pd.DataFrame:
    """Weathering, with a fracture zone and a pocket of clay."""
    return _two_bodies()[["a", "b", "m", "n", "resistance"]]


def make_ip() -> pd.DataFrame:
    """The same resistivity for clay and for salt water."""
    return _two_bodies()


def _two_bodies() -> pd.DataFrame:
    plan = make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = Mesh2D.from_survey(plan)
    clay = mesh.box(x=(35, 60), depth=(3, 14))
    salt = mesh.box(x=(95, 120), depth=(3, 14))
    resistivity, chargeability = mesh.fill(200), mesh.fill(5)
    resistivity[clay | salt] = 30
    chargeability[clay] = 60
    ground = Ground2D(mesh, resistivity, chargeability=chargeability)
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
    name.removeprefix("load_"): getattr(datasets, name)
    for name in datasets.__all__
} | {"bagoue": load_bagoue, "gbalo": load_gbalo}
SIMULATED: dict[str, Callable[..., Any]] = {
    "ert": make_ert,
    "timelapse": make_timelapse,
    "ip": make_ip,
    "sip": make_sip,
    "sp": make_sp,
    "pumping": make_pumping,
    "step-test": make_step_test,
    "water": make_water,
}


def _table(survey: Any) -> pd.DataFrame:
    keep = ["a", "b", "m", "n", "resistance", "chargeability", "phase"]
    table = survey.to_frame()
    return table[[c for c in keep if c in table]].round(6)
