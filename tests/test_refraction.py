"""First arrivals, velocity section, and its join with ERT."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward._rays import RaySolver


def two_layers(x, top, slow, fast):
    """First arrival over a flat rock, by the exact formula (s)."""
    bent = 2 * top * np.sqrt(1 / slow**2 - 1 / fast**2) + x / fast
    return np.minimum(x / slow, bent)


def measure(top=8.0, slope=0.0, noise=0.3):
    plan = wx.make_refraction(24, spacing=4)
    mesh = wx.Mesh2D.from_stations(plan.stations, depth=32)
    place = mesh.centers
    rock = top + slope * (place["x"] - 46)
    speed = np.where(place["depth"] < rock, 500.0, 3000.0)
    return wx.simulate_arrivals(
        plan, mesh, speed, noise=noise, random_state=0
    )


@pytest.fixture(scope="module")
def srt():
    return wx.SRT().fit(measure())


@pytest.fixture(scope="module")
def ert():
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=3)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(2000)
    rho[mesh.box(depth=(0, 8))] = 60
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    return wx.ERT(style="sharp").fit(line)


def test_arrivals_follow_the_exact_formula():
    x = np.arange(0, 101, 2.0)
    depth = np.append(np.arange(0, 10), np.arange(10, 31, 2.0))
    mesh = wx.Mesh2D(x, depth)
    speed = np.where(mesh.centers["depth"] < 10, 600.0, 2500.0)
    places = np.column_stack([x, 0 * x])
    pairs = np.column_stack([0 * x[1:], np.arange(1, len(x))])
    solver = RaySolver(mesh, places, pairs)
    found = solver.times(speed)
    exact = two_layers(x[1:], 10, 600, 2500)
    assert (found >= exact * (1 - 1e-9)).all()
    np.testing.assert_allclose(found, exact, rtol=0.01)
    # The lengths of the rays give the same times.
    times, way = solver.paths(speed)
    np.testing.assert_allclose(times, way @ (1 / speed), rtol=1e-12)


def test_both_directions_take_the_same_time():
    line = measure(slope=0.05, noise=0)
    table = line.data.rename(
        columns={"shot": "geophone", "geophone": "shot"}
    )
    mesh = wx.Mesh2D.from_stations(line.stations, depth=32)
    speed = 500 + 60 * mesh.centers["depth"]
    back = wx.RefractionSurvey(table[["shot", "geophone"]])
    one, two = (
        wx.simulate_arrivals(s, mesh, speed, noise=0)
        for s in (line, back)
    )
    np.testing.assert_allclose(one.data["time"], two.data["time"])


def test_a_valley_makes_the_way_longer():
    plan = wx.make_refraction(12, spacing=5)
    x = np.linspace(-2.5, 57.5, 40)
    flat = wx.Mesh2D.from_stations(plan.stations, depth=20)
    valley = wx.Mesh2D.from_stations(
        plan.stations,
        depth=20,
        topography=(x, 12 * np.cos(2 * np.pi * x / 55)),
    )
    times = [
        wx.simulate_arrivals(plan, m, 1000, noise=0).data["time"]
        for m in (flat, valley)
    ]
    np.testing.assert_allclose(times[0], plan.offset, rtol=0.01)
    assert (times[1] > 0.999 * times[0]).all()
    assert times[1].max() > 1.05 * times[0].max()


def test_a_buried_shot_is_at_its_depth():
    table = pd.DataFrame(
        {"shot": 0.0, "shot_depth": 6.0, "geophone": [0.0, 8, 16]}
    )
    survey = wx.RefractionSurvey(table)
    mesh = wx.Mesh2D.from_stations([0, 4, 8, 12, 16], depth=20)
    found = wx.simulate_arrivals(survey, mesh, 1000, noise=0)
    exact = np.hypot([0, 8, 16], 6)
    np.testing.assert_allclose(found.data["time"], exact, rtol=0.01)


@pytest.mark.parametrize("style", ["smooth", "blocky", "sharp"])
def test_the_rock_is_found(style):
    found = wx.SRT(style=style).fit(measure())
    assert found.misfit_ < 1.0
    rock = found.find_rock()
    assert 500 < rock.attrs["velocity"] < 3000
    middle = rock[rock["x"].between(10, 82)]
    assert middle["depth"].median() == pytest.approx(8, rel=0.15)


def test_a_slope_is_found():
    rock = wx.SRT().fit(measure(top=9, slope=0.08)).find_rock()
    rock = rock[rock["x"].between(10, 82)].dropna()
    fall = np.polyfit(rock["x"], rock["depth"], 1)[0]
    assert fall == pytest.approx(0.08, abs=0.035)


def test_wrong_picks_count_less():
    line = measure()
    time = line.data["time"].to_numpy().copy()
    time[::25] += 25
    found = wx.SRT().fit(line.with_data(time=time))
    assert (found.weight_[::25] < 0.5).all()
    rock = found.find_rock()
    middle = rock[rock["x"].between(10, 82)]
    assert middle["depth"].median() == pytest.approx(8, rel=0.2)


def test_the_section_says_where_there_are_rays(srt):
    table = srt.section_
    assert not table["seen"].all()
    assert (table["seen"] == (table["rays"] > 0)).all()
    shallow = table[(table["depth"] < 2) & table["seen"]]
    assert shallow["velocity"].median() == pytest.approx(500, rel=0.2)


def test_read_a_table_in_seconds(tmp_path):
    line = measure().data
    path = tmp_path / "line.csv"
    table = pd.DataFrame(
        {
            "Source": line["shot"],
            "Receiver": line["geophone"],
            "t": line["time"] / 1000,
        }
    )
    extra = pd.DataFrame({"Source": [10], "Receiver": [10], "t": [0]})
    pd.concat([table, extra]).to_csv(path, index=False)
    found = wx.read_refraction(path)
    assert len(found) == len(line)
    np.testing.assert_allclose(
        found.data["time"], line["time"], atol=1e-5
    )
    assert any("seconds" in one for one in found.log)
    assert any("left out" in one for one in found.log)


@pytest.mark.parametrize(
    "head, rows",
    [
        ("#x y", ["0 10", "5 11", "10 13"]),
        ("# x y z", ["0 0 10", "5 0 11", "10 0 13"]),
    ],
)
def test_read_a_file_of_pygimli(tmp_path, head, rows):
    path = tmp_path / "line.sgt"
    text = ["3 # places", head, *rows, "3", "#s g t valid"]
    text += ["1 2 0.010 1", "1 3 0.018 1", "3 2 0.011 0"]
    path.write_text("\n".join(text))
    found = wx.read_refraction(path)
    assert found.data["geophone"].tolist() == [5, 10]
    assert found.data["time"].tolist() == [10, 18]
    assert found.topography["elevation"].tolist() == [10, 11, 13]


def test_a_wrong_file_is_refused(tmp_path):
    path = tmp_path / "line.sgt"
    path.write_text("nothing here\nat all")
    with pytest.raises(SurveyError, match="pyGIMLi"):
        wx.read_refraction(path)


def test_wrong_lines_are_refused():
    plan = wx.make_refraction(6)
    with pytest.raises(SurveyError, match="no times"):
        wx.SRT().fit(plan)
    with pytest.raises(SurveyError, match="only 3 arrivals"):
        wx.SRT().fit(measure().keep([0, 1, 2]))
    with pytest.raises(SurveyError, match="0 or less"):
        plan.with_data(time=np.zeros(len(plan)))
    with pytest.raises(SurveyError, match="geophone"):
        wx.RefractionSurvey(pd.DataFrame({"shot": [0]}))


@pytest.mark.parametrize("kind", ["section", "rays", "arrivals"])
def test_plots(srt, kind):
    ax = srt.plot(kind, title="Line 1")
    assert "Line 1" in ax.get_title(loc="left")
    plt.close(ax.figure)


def test_an_unknown_plot_is_refused(srt):
    with pytest.raises(ValidationError, match="kind"):
        srt.plot("speed")


def test_both_methods_agree_on_a_clear_rock(ert, srt):
    both = wx.join_sections(ert, srt)
    rock = both.rock_
    assert rock["agree"].sum() > 5
    good = rock[rock["agree"]]
    assert good["depth"].median() == pytest.approx(8, rel=0.15)
    right = (good["low"] <= 8) & (good["high"] >= 8)
    assert right.mean() > 0.9
    kinds = both.summary()
    assert kinds["part"].sum() == pytest.approx(100)
    assert kinds.index[0] == "loose, conductive"
    assert kinds.loc["hard, resistive", "part"] > 20
    assert "blocks" in repr(both)
    ax = both.plot()
    assert len(ax.get_legend().get_texts()) == 2
    plt.close(ax.figure)


def test_one_method_alone_has_a_wider_range(ert, srt):
    rock = wx.join_sections(ert, srt).rock_
    width = np.log(rock["high"] / rock["low"])
    alone = rock["ert"].isna() & rock["depth"].notna()
    assert alone.any()
    np.testing.assert_allclose(width[alone], np.log(1.25 * 1.3))


def test_two_different_limits_give_no_depth(ert, srt):
    # With this limit, refraction reads the soil, and not the rock.
    both = wx.join_sections(ert, srt, velocity=510)
    apart = both.rock_[
        both.rock_[["refraction", "ert"]].notna().all(axis=1)
    ]
    wrong = apart[~apart["agree"]]
    assert wrong["depth"].isna().all()


def test_lines_at_two_places_are_refused(ert):
    line = measure()
    table = line.data.assign(
        shot=line.data["shot"] + 500,
        geophone=line.data["geophone"] + 500,
    )
    far = wx.SRT().fit(wx.RefractionSurvey(table))
    with pytest.raises(SurveyError, match="same start"):
        wx.join_sections(ert, far)
    with pytest.raises(ValidationError, match="fitted SRT"):
        wx.join_sections(ert, ert)
