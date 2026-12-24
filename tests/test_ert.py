"""Inversion of a resistivity section, and the files it reads."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.inversion import solve_smooth
from watex.survey import ElectricalSurvey

matplotlib.use("Agg")

POLES = list("abmn")


def ground_and_plan(elevation=None):
    """Return a weathered layer cut by a conductive zone."""
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=24, separations=range(1, 7)
    )
    if elevation is not None:
        plan = ElectricalSurvey(
            plan.to_frame()[POLES],
            pd.DataFrame({"x": plan.electrodes["x"]}).assign(
                elevation=lambda t: elevation(t["x"])
            ),
        )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 5))] = 150
    rho[mesh.box(x=(65, 80))] = 40
    return wx.Ground2D(mesh, rho), plan


@pytest.fixture(scope="module")
def measured():
    ground, plan = ground_and_plan()
    return ground.simulate(plan, random_state=0)


@pytest.fixture(scope="module")
def fitted(measured):
    return wx.ERT().fit(measured)


def value(ert, x, depth):
    table = ert.section_
    row = np.hypot(table["x"] - x, table["depth"] - depth).idxmin()
    return table["resistivity"][row]


def test_finds_the_ground(fitted):
    assert fitted.misfit_ < 4.5
    assert 0.5 < fitted.abs_error_ < fitted.misfit_
    assert 110 < value(fitted, 30, 2) < 200
    assert value(fitted, 30, 12) > 350
    assert value(fitted, 72, 8) < 80
    assert fitted.n_doubtful_ < 0.1 * fitted.n_data_
    assert "misfit" in str(fitted.summary()).lower()


def test_a_hill_makes_no_false_zone():
    ground, plan = ground_and_plan(
        lambda x: 12 * np.exp(-(((x - 35) / 15) ** 2))
    )
    ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
    assert ert.misfit_ < 4.5
    assert value(ert, 35, 12) > 350
    assert value(ert, 72, 8) < 80
    top = ert.section_.loc[ert.section_["depth"] < 1, "elevation"]
    assert top.max() > 11


def test_bad_measurements_count_less(measured, fitted):
    values = measured.data["resistance"].to_numpy().copy()
    bad = np.arange(5, len(values), 25)
    values[bad] *= 5
    data = measured.with_data(resistance=values)
    ert = wx.ERT().fit(data)
    assert (ert.weight_[bad] < 0.5).all()
    assert ert.n_doubtful_ >= len(bad)
    a, b = np.log(
        [ert.section_["resistivity"], fitted.section_["resistivity"]]
    )
    robust = np.abs(a - b).mean()
    plain = wx.ERT(robust=False).fit(data)
    c = np.log(plain.section_["resistivity"])
    assert robust < 0.5 * np.abs(c - b).mean()


def test_blocky_is_sharper(measured, fitted):
    ert = wx.ERT(style="blocky").fit(measured)
    assert ert.misfit_ < 5

    def small(model):
        step = np.diff(
            np.log(model.section_["resistivity"]).to_numpy()
        )
        return np.median(np.abs(step))

    assert small(ert) < small(fitted)


def test_negative_values_are_left_out(measured, fitted):
    values = measured.data["resistance"].to_numpy().copy()
    # The other way round: the voltage has the wrong sign.
    values[:3] *= -1
    ert = wx.ERT(max_iter=8).fit(measured.with_data(resistance=values))
    assert ert.n_data_ == fitted.n_data_ - 3
    assert any("negative" in line for line in ert.fit_log_)


def test_uniform_ground():
    plan = wx.make_survey("wenner", n_electrodes=16)
    ground = wx.Ground2D(wx.Mesh2D.from_survey(plan), 50)
    ert = wx.ERT().fit(ground.simulate(plan, random_state=1))
    rho = ert.section_["resistivity"]
    assert rho.between(45, 55).all()


def test_checks(measured):
    with pytest.raises(ValidationError, match="style"):
        wx.ERT(style="sharp").fit(measured)
    with pytest.raises(ValidationError, match="3 percent"):
        wx.ERT(error=3).fit(measured)
    with pytest.raises(ValidationError, match="max_iter"):
        wx.ERT(max_iter=0).fit(measured)
    with pytest.raises(SurveyError, match="no measurements"):
        wx.ERT().fit(wx.make_survey())
    few = measured.select(np.arange(len(measured)) < 5)
    with pytest.raises(SurveyError, match="not enough"):
        wx.ERT().fit(few)
    with pytest.raises(ValidationError, match="topography"):
        wx.ERT().fit(measured, topography="hills.csv")


def test_plots(fitted):
    assert "RMS" in fitted.plot().get_title(loc="left")
    figure = fitted.plot("all")
    assert len(figure.axes) >= 3
    for kind in ("coverage", "misfit"):
        fitted.plot(kind)
    ax = fitted.plot(levels=[50, 100, 200, 400], title="Line 1")
    assert ax.get_title(loc="left").startswith("Line 1")
    with pytest.raises(ValidationError, match="kind"):
        fitted.plot("3d")
    matplotlib.pyplot.close("all")


def test_solve_smooth_stops_at_the_errors():
    rng = np.random.default_rng(0)
    change = rng.normal(size=(200, 30))
    data = change @ np.ones(30) + rng.normal(size=200)
    model, amount = solve_smooth(change, data, np.eye(30), least=0.0)
    assert amount > 0
    np.testing.assert_allclose(model, 1, atol=0.35)
    first, more = solve_smooth(change, data, np.eye(30))
    assert more >= amount
    assert np.abs(first).sum() <= np.abs(model).sum() + 1e-9


def test_independent_gives_the_others(measured):
    plan = wx.make_survey("pole_dipole", n_electrodes=12)
    mesh = wx.Mesh2D.from_survey(plan)
    data = wx.Ground2D(mesh, 100).simulate(plan, noise=0)
    table = data.to_frame()[[*POLES, "resistance"]]
    # M1-M3 is the sum of M1-M2 and M2-M3.
    first = table.iloc[[0]].copy()
    second = table[
        (table["a"] == first["a"].iloc[0])
        & (table["m"] == first["n"].iloc[0])
    ].iloc[[0]]
    total = first.assign(
        n=second["n"].to_numpy(),
        resistance=first["resistance"].to_numpy()
        + second["resistance"].to_numpy(),
    )
    more = ElectricalSurvey(pd.concat([table, total]))
    assert len(more.independent()) == len(data.independent())


def test_reads_wda(tmp_path):
    plan = wx.make_survey("wenner", n_electrodes=12, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    data = wx.Ground2D(mesh, 80).simulate(plan, noise=0)
    number = data.data[POLES].to_numpy() + 1
    row = np.zeros(
        len(number),
        np.dtype(
            {
                "names": ["values", "poles"],
                "formats": [("<f4", 4), ("<i4", 4)],
                "offsets": [12, 60],
                "itemsize": 148,
            }
        ),
    )
    current = 0.5
    voltage = data.data["resistance"].to_numpy() * current
    row["values"] = np.column_stack(
        [
            voltage,
            np.full(len(number), current),
            np.zeros(len(number)),
            data.data["resistivity"],
        ]
    )
    row["poles"] = number[:, [0, 2, 3, 1]]
    head = bytearray(524)
    head[:3] = b"WDA"
    head[132:136] = np.float32(5).tobytes()
    path = tmp_path / "line.WDA"
    path.write_bytes(bytes(head) + row.tobytes())
    line = wx.read_ert(path)
    np.testing.assert_allclose(
        line.data["resistivity"], data.data["resistivity"], rtol=1e-4
    )
    assert line.electrodes["x"].max() == 55
    path.write_bytes(b"not a survey" * 80)
    with pytest.raises(SurveyError):
        wx.read_ert(path)


def test_choice_of_views(fitted):
    for kind in ("measured", "calculated"):
        ax = fitted.plot(kind, title="L1")
        text = ax.get_title(loc="left")
        assert text == f"L1: {kind.capitalize()} apparent resistivity"
    figure = fitted.plot(["measured", "section"])
    # Two views with the same unit: one scale, under the last one.
    assert len(figure.axes) == 2
    assert not figure.axes[0].child_axes
    assert len(figure.axes[1].child_axes) == 1
    figure = fitted.plot(["section", "coverage"])
    assert all(len(ax.child_axes) == 1 for ax in figure.axes)
    figure, axes = matplotlib.pyplot.subplots(2, 1)
    out = fitted.plot(["measured", "calculated"], axes)
    assert out is figure
    with pytest.raises(ValidationError, match="2 axes"):
        fitted.plot(["measured", "calculated"], axes[0])
    with pytest.raises(ValidationError, match="different units"):
        fitted.plot(["section", "coverage"], levels=[1, 2])
    with pytest.raises(ValidationError, match="no view"):
        fitted.plot([])
    with pytest.raises(ValidationError, match="kind"):
        fitted.plot(["section", "3d"])
    matplotlib.pyplot.close("all")


def texts(ax):
    return [t.get_text() for t in ax.texts]


def test_distances_and_stations_on_a_hill():
    ground, plan = ground_and_plan(
        lambda x: 12 * np.exp(-(((x - 35) / 15) ** 2))
    )
    ert = wx.ERT(max_iter=2)
    with pytest.warns(match="iterations"):
        ert.fit(ground.simulate(plan, random_state=0))
    ax = ert.plot()
    assert {"0", "20", "100"} <= set(texts(ax))
    over = [t for t in ax.texts if t.get_text() == "40"][0]
    assert over.xy[1] >= 12 * np.exp(-((5 / 15) ** 2)) - 0.1
    assert ax.get_ylim()[1] > 13
    ax = ert.plot(stations=True)
    assert "S1" in texts(ax)
    assert "20" not in texts(ax)
    places = {"BH1": 42, "Village": 100}
    figure = ert.plot("all", stations=places)
    assert {"BH1", "Village"} <= set(texts(figure.axes[2]))
    matplotlib.pyplot.close("all")


def over_ground(ax):
    """Return how far the electrodes are over the ground, in points."""
    line = next(x for x in ax.lines if x.get_marker() in ("|", 3))
    x, y = line.get_xydata()[3]
    place = line.get_transform().transform((x, y))
    ground = ax.transData.transform((x, y))
    return (place - ground) * 72 / ax.figure.dpi


@pytest.mark.parametrize("hill", [0, 12])
def test_space_under_the_distances(hill):
    ground, plan = ground_and_plan(
        lambda x: hill * np.exp(-(((x - 35) / 15) ** 2))
    )
    ert = wx.ERT(max_iter=1)
    with pytest.warns(match="iterations"):
        ert.fit(ground.simulate(plan, random_state=0))
    for gap in (0, 5, 20):
        with wx.option_context(ruler_gap=gap):
            axes = [ert.plot(), ert.plot(stations=True)]
            for ax in axes:
                assert over_ground(ax) == pytest.approx([0, gap])
    name = next(t for t in axes[1].texts if t.get_text() == "S1")
    assert name.xyann == (0, 25)
    matplotlib.pyplot.close("all")


def test_stations_on_flat_ground(fitted):
    count = len(fitted.survey_.electrodes)
    ax = fitted.plot(stations=[f"P{i}" for i in range(count)])
    assert "P0" in texts(ax)
    # The distances go under the section.
    assert ax.xaxis.get_label_position() == "bottom"
    assert ax.get_ylim()[1] == 0
    with pytest.raises(ValidationError, match="names for"):
        fitted.plot(stations=["P1", "P2"])
    with pytest.raises(ValidationError, match="BH9"):
        fitted.plot(stations={"BH9": 1e4})
    matplotlib.pyplot.close("all")


def test_robust_fit_keeps_a_strong_clay():
    """Its measurements fit badly at first, but they are good."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(200.0)
    rho[mesh.box(x=(60, 95), depth=(3, 14))] = 20
    line = wx.Ground2D(mesh, rho).simulate(
        plan, noise=0.02, random_state=0
    )
    section = wx.ERT().fit(line).section_
    x, depth = section["x"], section["depth"]
    clay = x.between(60, 95) & depth.between(3, 14)
    truth = np.where(clay, 20, 200)
    gap = np.log(section["resistivity"] / truth)
    assert np.sqrt(np.mean(gap[depth < 20] ** 2)) < 0.45
    assert section["resistivity"][clay].median() < 30
