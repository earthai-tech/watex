"""Self-potential: files, simple sources and sections."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward import source_response

matplotlib.use("Agg")

X = np.arange(0, 201, 5.0)
FADE = {
    "sphere": 1.5,
    "horizontal cylinder": 1.0,
    "vertical cylinder": 0.5,
}


def table(potential, x=X, **more):
    return pd.DataFrame({"station": x, "potential": potential, **more})


def body(place, depth, shape, *, angle=90, size=-60, x=X):
    away = (x - place) / depth
    turn = np.radians(angle)
    wave = away * np.cos(turn) + np.sin(turn)
    return size * wave / (1 + away**2) ** FADE[shape]


def flow(place, depth, current, rho=100, x=X):
    """Potential (mV) of a line of current (mA/m) in uniform ground."""
    away = np.hypot(x - place, depth)
    return -rho * current / np.pi * np.log(away)


# Files
def test_a_file_is_read(tmp_path):
    path = tmp_path / "sp.csv"
    path.write_text("PK;SP;Z\n0;-1,5;10\n20;4;12\n10;2;11\n10;4;11\n")
    line = wx.read_sp(path)
    assert line["station"].tolist() == [0, 10, 20]
    assert line["potential"].tolist() == [-1.5, 3, 4]
    assert line["elevation"].tolist() == [10, 11, 12]
    assert any("averaged" in text for text in line.attrs["log"])


def test_potentials_in_volts_are_noticed():
    line = wx.read_sp(table(0.01 * np.sin(X)))
    assert any("millivolts" in text for text in line.attrs["log"])


def test_one_station_is_not_a_profile():
    with pytest.raises(SurveyError, match="2 stations"):
        wx.read_sp(pd.DataFrame({"station": [1, 1], "sp": [2, 3]}))


# Simple sources
@pytest.mark.parametrize("shape", FADE)
@pytest.mark.parametrize("angle", [60, 90, 130])
def test_an_exact_source_is_found(shape, angle):
    line = table(5 - 0.1 * X + body(85, 17, shape, angle=angle))
    found = wx.SelfPotential().fit(line)
    row = found.sources_.iloc[0]
    assert found.n_sources_ == 1
    assert row["shape"] == shape
    assert row["x"] == pytest.approx(85, abs=0.1)
    assert row["depth"] == pytest.approx(17, rel=0.01)
    # A negative size turns the polarization around.
    assert row["angle"] % 360 == pytest.approx(angle + 180, abs=1)
    assert found.misfit_ < 0.01


@pytest.mark.parametrize("shape", FADE)
def test_the_errors_are_honest(shape):
    rng = np.random.default_rng(4)
    away = []
    for _ in range(15):
        noise = rng.normal(0, 2, X.size)
        line = table(body(100, 20, shape) + noise)
        model = wx.SelfPotential(n_sources=1, shape=shape).fit(line)
        row = model.sources_.iloc[0]
        away.append((row["depth"] - 20) / row["depth_error"])
    assert np.mean(np.abs(away) < 2.2) >= 0.8


def test_two_sources_and_a_wrong_reading():
    x = np.arange(0, 401, 8.0)
    line = body(110, 22, "sphere", x=x)
    line = line + body(280, 30, "horizontal cylinder", size=45, x=x)
    line += np.random.default_rng(0).normal(0, 1, x.size)
    line[25] += 40
    found = wx.SelfPotential().fit(table(line, x))
    assert found.n_sources_ == 2
    assert np.allclose(found.position_, [110, 280], atol=4)
    assert found.peak_[0] < 0 < found.peak_[1]
    assert found.data_["weight"][25] < 0.1
    assert any("count less" in text for text in found.fit_log_)


def test_noise_has_no_source():
    noise = np.random.default_rng(2).normal(0, 2, X.size)
    found = wx.SelfPotential().fit(table(0.2 * X + noise))
    assert found.n_sources_ == 0
    assert found.depth_.size == 0
    assert np.allclose(found.data_["predicted"], found.data_["drift"])
    assert "No source" in " ".join(found.fit_log_)
    assert found.plot().get_title(loc="left").startswith("0 sources")
    matplotlib.pyplot.close("all")


def test_other_shapes_are_listed():
    noise = np.random.default_rng(1).normal(0, 6, X.size)
    line = table(body(100, 20, "sphere") + noise)
    found = wx.SelfPotential(n_sources=1).fit(line)
    assert set(found.alternatives_["shape"]) == set(FADE)
    depth = found.alternatives_.set_index("shape")["depth"]
    assert depth["sphere"] > depth["horizontal cylinder"]
    assert "Several shapes" in " ".join(found.fit_log_)


@pytest.mark.parametrize(
    "options",
    [{"n_sources": 0}, {"n_sources": "two"}, {"shape": "cube"}]
    + [{"max_depth": -1}],
)
def test_wrong_options_are_refused(options):
    with pytest.raises(ValidationError, match=next(iter(options))):
        wx.SelfPotential(**options).fit(table(X))


def test_a_short_profile_is_refused():
    with pytest.raises(SurveyError, match="stations"):
        wx.SelfPotential().fit(table(X[:5], X[:5]))


# Currents
def test_the_response_of_a_uniform_ground_is_exact():
    mesh = wx.Mesh2D.from_stations(X, depth=60)
    response = source_response(mesh, 100, X)
    place = mesh.centers
    for x, depth in ((60, 8), (100, 25), (150, 50)):
        cell = np.hypot(
            place["x"] - x, place["depth"] - depth
        ).idxmin()
        exact = flow(place["x"][cell], place["depth"][cell], 1)
        found = response[:, cell]
        error = (found - found.mean()) - (exact - exact.mean())
        assert np.abs(error).max() < 0.01 * np.ptp(exact)


def test_the_response_needs_a_good_section():
    mesh = wx.Mesh2D.from_stations(X, depth=60)
    with pytest.raises(ValidationError, match="resistivity"):
        source_response(mesh, 0, X)
    with pytest.raises(ValidationError, match="outside"):
        source_response(mesh, 100, [1e6])


def test_the_flow_is_found():
    rng = np.random.default_rng(1)
    ratio = []
    for _ in range(12):
        left, right = rng.uniform(35, 75), rng.uniform(125, 165)
        depth = rng.uniform(8, 25, 2)
        line = flow(left, depth[0], -0.5) + flow(right, depth[1], 0.5)
        line += rng.normal(0, 1.5, X.size)
        found = wx.SPSection().fit(table(line), 100)
        zones = found.zones_.set_index("water")
        assert len(zones) == 2
        assert abs(zones["x"]["leaves"] - left) < 15
        assert abs(zones["x"]["arrives"] - right) < 15
        ratio.append(zones["depth"][["leaves", "arrives"]] / depth)
        assert found.misfit_ < 2.5
    assert 0.7 < np.median(ratio) < 1.4


def test_the_resistivity_section_is_used():
    plan = wx.make_survey(n_electrodes=41, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(300)
    rho[mesh.box(x=(105, 125), depth=(4, 40))] = 40
    ert = wx.ERT().fit(wx.Ground2D(mesh, rho).simulate(plan, noise=0))
    place = mesh.centers
    response = source_response(mesh, rho, X)
    away = np.hypot(place["x"] - 60, place["depth"] - 8)
    line = 0.3 * response[:, away.idxmin()]
    away = np.hypot(place["x"] - 115, place["depth"] - 15)
    line = line - 0.3 * response[:, away.idxmin()]
    found = wx.SPSection().fit(table(line), resistivity=ert)
    zones = found.zones_.set_index("water")
    assert zones["x"]["arrives"] == pytest.approx(60, abs=6)
    assert zones["x"]["leaves"] == pytest.approx(115, abs=8)
    assert found.section_["resistivity"].min() < 100
    with pytest.raises(SurveyError, match="same origin"):
        wx.SPSection().fit(table(line, X + 50), ert)


def test_the_views_are_drawn():
    line = flow(50, 12, -0.4) + flow(140, 12, 0.4)
    hills = 200 + 10 * np.sin(X / 40)
    found = wx.SPSection().fit(table(line, elevation=hills), 100)
    assert len(found.plot(stations=True).axes) == 2
    ax = found.plot("section", title="Line 1")
    assert ax.get_title(loc="left").startswith("Line 1: ")
    assert found.plot("profile").get_ylabel() == "Self-potential (mV)"
    with pytest.raises(ValidationError, match="kind"):
        found.plot("depth")
    one = wx.SelfPotential().fit(table(body(100, 20, "sphere")))
    assert "1 source," in one.plot().get_title(loc="left")
    matplotlib.pyplot.close("all")


@pytest.mark.parametrize("value", [0, -5, "rock", None])
def test_a_wrong_resistivity_is_refused(value):
    with pytest.raises(ValidationError, match="resistivity"):
        wx.SPSection().fit(table(X), value)
