"""Polarization and temperature in TimeLapse and ZoneWatch."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.geophysics._temperature import factor

ZONE = {"x": (14, 24), "depth": (1, 5)}


def make_lines(phase=False):
    """Leachate that comes at the third date."""
    plan = wx.make_survey("wenner", n_electrodes=20, spacing=2)
    mesh = wx.Mesh2D.from_survey(plan)
    box = mesh.box(**ZONE)
    random = np.random.default_rng(0)
    fixed = 1 + 0.03 * random.normal(size=len(plan))
    drift = random.normal(0, 1, len(plan))
    out = {}
    for seed, date in enumerate(("March", "May", "July")):
        rho, part = mesh.fill(40), mesh.fill(8)
        if date == "July":
            rho[box], part[box] = 15, 24
        kind = "phase" if phase else "chargeability"
        ground = wx.Ground2D(
            mesh, rho, **{kind: -part if phase else part}
        )
        noise = {f"{kind}_noise": 0.1}
        line = ground.simulate(
            plan, noise=0.005, random_state=seed, **noise
        )
        values = {
            "resistance": line.data["resistance"] * fixed,
            kind: line.data[kind] + drift,
        }
        out[date] = plan.with_data(**values)
    return out


@pytest.fixture(scope="module")
def lines():
    return make_lines()


@pytest.fixture(scope="module")
def lapse(lines):
    return wx.TimeLapse(wx.IP()).fit(lines)


def test_both_properties_change(lapse):
    zone = lapse.zone(**ZONE)
    assert zone.loc["July", "change"] < -35
    assert zone.loc["July", "ip_change"] > 60
    assert zone.loc["July", "ip_clear"] > 0.8
    assert abs(zone.loc["May", "ip_change"]) < 5
    assert not lapse.ip_clear_["May"].any()
    away = lapse.ip_changes_["x"] < 8
    assert lapse.ip_changes_[away]["July"].abs().max() < 20
    assert (lapse.quality_["ip_misfit"] < 0.5).all()


def test_the_errors_of_each_date_cancel(lines, lapse):
    alone = wx.IP().fit(lines["May"]).section_["chargeability"]
    first = lapse.ip_sections_["March"]
    apart = 100 * (alone / first - 1).abs().max()
    assert lapse.ip_changes_["May"].abs().max() < apart


def test_a_phase_keeps_its_sign():
    lapse = wx.TimeLapse(wx.IP()).fit(make_lines(phase=True))
    assert (lapse.ip_sections_["July"] < 0).all()
    zone = lapse.zone(**ZONE)
    assert zone.loc["July", "ip_change"] > 60
    lapse.plot("July", kind="ip_section")
    plt.close("all")


def test_one_more_date(lines):
    two = {n: lines[n] for n in ("March", "May")}
    lapse = wx.TimeLapse(wx.IP()).fit(two)
    lapse.add("July", lines["July"])
    assert lapse.zone(**ZONE).loc["July", "ip_change"] > 60


def test_section_goes_to_the_other_methods(lapse):
    table = lapse.section("July")
    assert {"resistivity", "chargeability"} <= set(table)
    assert len(table) < len(lapse.sections_)
    limits = {"resistivity": (None, 25), "polarization": (14, None)}
    found = wx.TargetSection(**limits).fit(
        {date: lapse.section(date) for date in lapse.dates_}
    )
    assert set(found.zones_["line"]) == {"July"}
    assert found.zones_["x_from"].dtype == float
    water = wx.WaterContent(1.0).fit(table)
    assert water.n_blocks_ == len(table)
    with pytest.raises(ValidationError):
        lapse.section("August")


def test_views(lapse):
    lapse.plot(kind="ip_change")
    lapse.plot("July", kind="ip_clear")
    lapse.plot(kind="ip_section")
    with pytest.raises(ValidationError):
        lapse.plot(kind="nothing")
    plt.close("all")


def test_without_polarization(lines):
    lapse = wx.TimeLapse().fit(lines)
    assert lapse.ip_sections_ is None
    assert "ip_change" not in lapse.zone(**ZONE)
    assert any("ert=IP()" in text for text in lapse.fit_log_)
    with pytest.raises(ValidationError):
        lapse.plot(kind="ip_change")
    watch = wx.ZoneWatch(
        {"a": (14, 24, 1, 5)}, n_normal=3, value="polarization"
    )
    with pytest.raises(ValidationError, match="no polarization"):
        watch.fit(lapse)
    bare = lines["May"].to_frame().drop(columns="chargeability")
    with pytest.raises(SurveyError, match="no chargeability"):
        wx.TimeLapse(wx.IP()).fit(
            {"March": lines["March"], "May": bare}
        )


def test_watch_of_the_polarization(lapse):
    """The tables of a longer series, without its inversions."""
    dates = [f"week {i}" for i in range(9)]
    random = np.random.default_rng(0)
    long = wx.TimeLapse(wx.IP())
    vars(long).update(vars(lapse))
    place = lapse.sections_[["x", "depth", "elevation"]]
    inside = place["x"].between(*ZONE["x"])
    inside &= place["depth"].between(*ZONE["depth"])
    rho, part = place.copy(), place.copy()
    for i, date in enumerate(dates):
        rain = random.normal(0, 0.05)
        rho[date] = 40 * np.exp(rain)
        part[date] = 8 * np.exp(rain + 0.6 * (inside & (i > 6)))
    long.dates_, long.sections_, long.ip_sections_ = dates, rho, part
    long.clear_ = long.ip_clear_ = place.assign(
        **dict.fromkeys(dates, False)
    )
    long.quality_ = pd.DataFrame({"misfit": 1.0}, index=dates[1:])
    zones = {"foot": (14, 24, 1, 5)}
    options = {"n_normal": 5, "look_for": "rise"}
    watch = wx.ZoneWatch(zones, value="polarization", **options)
    watch.fit(long)
    assert watch.zones_["state"].tolist() == ["alarm"]
    assert "chargeability" in watch.history_
    same = wx.ZoneWatch(zones, **options).fit(long)
    assert same.zones_["state"].tolist() == ["normal"]


@pytest.fixture(scope="module")
def seasons():
    """The same ground in winter and in summer."""
    plan = wx.make_survey("wenner", n_electrodes=20, spacing=2)
    mesh = wx.Mesh2D.from_survey(plan)
    heat = wx.season_temperature(
        ["2026-01-20", "2026-07-20"], mean=15, swing=12
    )
    middle = (mesh.depth[1:] + mesh.depth[:-1]) / 2
    lines = {}
    for seed, (date, table) in enumerate(heat.groupby("date")):
        warm = np.interp(middle, table["depth"], table["temperature"])
        rho = 50 * np.repeat(factor(warm), len(mesh.x) - 1)
        lines[date] = wx.Ground2D(mesh, rho).simulate(
            plan, noise=0.005, random_state=seed
        )
    return lines, heat


def test_temperature_is_taken_away(seasons):
    lines, heat = seasons
    raw = wx.TimeLapse().fit(lines)
    lapse = wx.TimeLapse().fit(lines, temperatures=heat)
    summer, zone = "2026-07-20", {"x": (10, 28), "depth": (0, 2)}
    assert raw.zone(**zone).loc[summer, "change"] < -15
    assert abs(lapse.zone(**zone).loc[summer, "change"]) < 6
    assert lapse.temperature_effect_[summer].min() < -25
    assert raw.temperature_effect_ is None


def test_temperatures_in_other_forms(seasons):
    lines, heat = seasons
    first, last = lines
    given = {first: 5, last: heat[heat["date"] == last]}
    lapse = wx.TimeLapse().fit(lines, temperatures=given)
    lapse.add("later", lines[first], temperature=5)
    change = lapse.changes_["later"].abs().max()
    assert change < 3
    with pytest.raises(ValidationError, match="for all the dates"):
        lapse.add("last", lines[first])


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"2026-01-20": 5}, "no temperature for 2026-07-20"),
        (12, "dict with the dates"),
        (pd.DataFrame({"depth": [1]}), "columns date"),
        ({"2026-01-20": 5, "2026-07-20": 900}, "between"),
    ],
)
def test_wrong_temperatures(seasons, given, message):
    with pytest.raises(ValidationError, match=message):
        wx.TimeLapse().fit(seasons[0], temperatures=given)


def test_season():
    dates = ["2026-01-19", "2026-07-20"]
    heat = wx.season_temperature(dates, mean=20, swing=5)
    winter, summer = (t for _, t in heat.groupby("date"))
    assert summer["temperature"].iloc[0] == pytest.approx(25)
    assert winter["temperature"].iloc[0] == pytest.approx(15, abs=0.1)
    # Deep in the ground, there is no season.
    assert (
        heat.groupby("date")["temperature"]
        .last()
        .round(1)
        .eq(20)
        .all()
    )
    with pytest.raises(ValidationError, match="2026-07-15"):
        wx.season_temperature(["summer"], mean=20, swing=5)
    with pytest.raises(ValidationError, match="swing"):
        wx.season_temperature(dates, mean=20, swing=-5)
