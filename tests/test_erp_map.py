import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import watex as wx
from watex.exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
)


def simulate(slope=0.3, contrast=3.0, noise=0.05, seed=0):
    """Eleven lines over one straight conductive zone."""
    random = np.random.default_rng(seed)
    line, station = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(-500.0, 501, 100), np.arange(-490.0, 491, 20)
        )
    )
    zone = np.exp(-(((station - slope * line) / 45) ** 2))
    clay = np.exp(
        -((station - slope * line) ** 2 + (line - 300) ** 2) / 90**2
    )
    error = np.exp(random.normal(0, noise, (2, line.size)))
    return pd.DataFrame(
        {
            "line": line,
            "station": station,
            "resistivity": 4000 / (1 + contrast * zone) * error[0],
            "chargeability": (3 + 9 * clay) * error[1],
            "easting": 460000 + line,
            "northing": 790000 + station,
        }
    )


@pytest.fixture(scope="module")
def survey():
    return simulate()


@pytest.fixture(scope="module")
def model(survey):
    return wx.ResistivityMap(n_random=100).fit(survey)


def test_finds_the_zone(model):
    axis = model.axes_.iloc[0]
    assert axis["kind"] == "conductive"
    assert axis["n_lines"] == 11
    assert axis["chance"] < 0.05
    points = model.points_[model.points_["axis"] == 0]
    away = points["station"] - 0.3 * points["line"]
    assert away.abs().max() <= 40
    # Easting is the line here: 0.3 to the north for 1 to the east.
    assert axis["direction"] == pytest.approx(73.3, abs=3)
    assert axis["length"] == pytest.approx(1044, rel=0.05)


def test_place_to_check_avoids_clay(model):
    site = model.sites_.iloc[0]
    assert site["polarization"] != "high"
    assert abs(site["line"] - 300) >= 100
    assert (model.line_, model.station_) == (
        site["line"],
        site["station"],
    )


def test_constraints(survey, model):
    place = (model.line_, model.station_)
    other = wx.ResistivityMap(
        n_random=20, constraints={place: "cemetery"}, buffer=150
    ).fit(survey)
    away = np.hypot(other.line_ - place[0], other.station_ - place[1])
    assert away > 150
    nowhere = wx.ResistivityMap(
        n_random=20, constraints=[(0, 0)], buffer=5000
    ).fit(survey)
    assert nowhere.sites_.empty
    assert np.isnan(nowhere.station_)
    with pytest.raises(ValidationError, match="line, station"):
        wx.ResistivityMap(constraints=[3, 4]).fit(survey)


def test_ground_without_structure():
    """The chance of the best axis is not small by default."""
    chances = []
    for seed in range(12):
        flat = simulate(contrast=0, noise=0.3, seed=seed)
        found = wx.ResistivityMap(n_random=60).fit(
            flat.drop(columns="chargeability")
        )
        axes = found.axes_
        chances.append(axes["chance"].min() if len(axes) else 1.0)
    assert np.median(chances) > 0.2


def test_zone_at_the_end_of_the_lines(survey):
    cut = survey[survey["station"] >= 0.3 * survey["line"]]
    with_end = wx.ResistivityMap(n_random=20).fit(cut)
    points = with_end.points_[with_end.points_["axis"] == 0]
    assert points["at_end"].all()
    assert any("extend" in text for text in with_end.fit_log_)


def test_holes_are_not_smoothed():
    from watex.geophysics.erp._axes import smooth_line

    station = np.r_[0:100:20, 300:400:20].astype(float)
    values = np.r_[np.zeros(5), np.ones(5)]
    smooth = smooth_line(station, values, 40)
    # The last digit depends on the processor.
    np.testing.assert_allclose(smooth, values, atol=1e-12)


def test_without_coordinates_or_chargeability(survey):
    small = survey[["line", "station", "resistivity"]]
    found = wx.ResistivityMap(n_random=20).fit(small)
    assert found.axes_["direction"].isna().all()
    assert "polarization" not in found.sites_
    assert found.plot().get_xlabel() == "Line (m)"
    with pytest.raises(ValidationError, match="color"):
        found.plot(color="chargeability")


def test_errors(survey):
    with pytest.raises(SurveyError, match="ResistivityProfiling"):
        wx.ResistivityMap().fit(survey[survey["line"] <= -400])
    names = survey.assign(line="L" + survey["line"].astype(str))
    with pytest.raises(SurveyError, match="need numbers"):
        wx.ResistivityMap().fit(names)
    with pytest.raises(NotFittedError):
        wx.ResistivityMap().plot()


def test_bad_readings_are_replaced(survey):
    bad = survey.copy()
    bad.loc[3, "chargeability"] = -1
    found = wx.ResistivityMap(n_random=20).fit(bad)
    assert any("chargeability are zero" in t for t in found.fit_log_)
    bad["chargeability"] = -1.0
    found = wx.ResistivityMap(n_random=20).fit(bad)
    assert any("was not used" in text for text in found.fit_log_)
    assert set(found.axes_["kind"]) <= {"conductive", "resistive"}


def test_plot_and_clone(model):
    kinds = ["conductive", "polarizable", "resistive"]
    ax = model.plot(color="chargeability", kinds=kinds)
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Conductive axis" in names
    assert "Place to check" in names
    with pytest.raises(ValidationError, match="kinds"):
        model.plot(kinds="water")
    assert clone(model).get_params() == model.get_params()


def simulate_site(contact=1.6, zone=1.2, noise=0.05):
    """Eight lines over a wide zone, a contact and one pocket."""
    random = np.random.default_rng(0)
    line, station = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(0, 281, 40), np.arange(0, 501, 10)
        )
    )
    wide = 1 / (1 + ((station - 130 - 0.2 * line) / 40) ** 6)
    step = 1 / (1 + np.exp(-(station - 330 - 0.2 * line) / 8))
    pocket = 1.2 * np.exp(-(((station - 240) / 15) ** 2))
    rho = 900 * np.exp(
        -zone * wide - contact * step - pocket * (line == 40)
    )
    rho *= np.exp(random.normal(0, noise, line.size))
    return pd.DataFrame(
        {"line": line, "station": station, "resistivity": rho}
    )


@pytest.fixture(scope="module")
def site():
    return wx.ResistivityMap(n_random=100).fit(simulate_site())


def test_the_shapes_find_a_zone_and_a_contact(site):
    groups = site.shapes_.set_index("family")
    assert groups.loc["wide low", "n_lines"] >= 7
    assert groups.loc["contact", "n_lines"] >= 7
    assert (groups.loc[["wide low", "contact"], "chance"] < 0.05).all()
    found = site.anomalies_
    number = site.shapes_.index[site.shapes_["family"] == "contact"][0]
    steps = found[found["group"] == number]
    true = 330 + 0.2 * steps["line"]
    assert (steps["place"] - true).abs().max() <= 20


def test_a_pocket_on_one_line_stays_alone(site):
    found = site.anomalies_
    here = found[
        (found["line"] == 40) & ((found["station"] - 240).abs() < 20)
    ]
    assert len(here) == 1
    assert (here["group"] == -1).all()


def test_no_shape_continues_in_noise():
    model = wx.ResistivityMap(n_random=50).fit(
        simulate_site(contact=0, zone=0)
    )
    assert not (model.shapes_["chance"] < 0.05).any()


def test_a_step_near_the_end_is_not_a_contact():
    survey = simulate_site(zone=0)
    survey = survey[survey["station"] <= 350]
    model = wx.ResistivityMap(n_random=10).fit(survey)
    last = model.anomalies_[model.anomalies_["line"] == 0]
    last = last[last["place"] > 300]
    assert set(last["family"]) == {"end of line"}
    assert (last["group"] == -1).all()


@pytest.mark.parametrize(
    "kind", ["surface", "profiles", "shapes", "types"]
)
def test_draws_each_kind_of_map(site, kind):
    ax = site.plot(kind=kind)
    assert ax.get_xlabel() == "Line (m)"
    texts = {t.get_text() for t in ax.texts}
    assert ({"H", "EC"} & texts) == {
        "shapes": {"H"},
        "types": {"EC"},
    }.get(kind, set())


def test_refuses_an_unknown_kind_of_map(site):
    with pytest.raises(ValidationError, match="kind"):
        site.plot(kind="fence")
