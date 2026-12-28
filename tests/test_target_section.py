"""TargetSection: limits, types, wells, prediction and figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.geophysics.target._types import find_types

LEACHATE = {"x": (30, 55), "depth": (4, 12)}
CLAY = {"x": (75, 95), "depth": (4, 12)}


def measure(seed=0, phase=False, hills=False):
    """Leachate and clay in a waste, with the same resistivity."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24)
    if hills:
        x = plan.electrodes["x"]
        plan = plan.with_topography(
            pd.DataFrame(
                {"x": x, "elevation": 100 + 4 * np.sin(x / 30)}
            )
        )
    mesh = wx.Mesh2D.from_survey(plan)
    rho, part = mesh.fill(30), mesh.fill(5)
    rho[mesh.box(**LEACHATE)] = 3
    part[mesh.box(**LEACHATE)] = 40
    rho[mesh.box(**CLAY)] = 3
    given = {"phase": -part} if phase else {"chargeability": part}
    ground = wx.Ground2D(mesh, rho, **given)
    return ground.simulate(plan, random_state=seed)


def make_wells():
    rows = [
        ("P1", 38, 0, 4, 0),
        ("P1", 38, 4, 12, 1),
        ("P2", 48, 0, 4, "no"),
        ("P2", 48, 4, 12, "yes"),
        ("P3", 85, 0, 14, 0),
        ("P4", 65, 0, 14, 0),
    ]
    names = ["Well", "x", "from", "to", "Leachate"]
    return pd.DataFrame(rows, columns=names)


@pytest.fixture(scope="module")
def ip():
    return wx.IP().fit(measure())


@pytest.fixture(scope="module")
def found(ip):
    return wx.TargetSection().fit(ip)


@pytest.fixture(scope="module")
def drilled(ip):
    return wx.TargetSection().fit(ip, wells=make_wells())


def part_in(table, body):
    inside = table["x"].between(*body["x"])
    inside &= table["depth"].between(*body["depth"])
    return table.loc[inside, "found"].mean()


def test_limits_separate_leachate_from_clay(found):
    assert part_in(found.table_, LEACHATE) > 0.5
    assert part_in(found.table_, CLAY) == 0
    assert found.n_zones_ == 1
    zone = found.zones_.loc[1]
    assert zone["x_from"] < 42 < zone["x_to"] < 65
    assert zone["chargeability"] > 10
    assert found.limits_["resistivity"] == (None, 10)
    assert "Usual limits" in " ".join(found.fit_log_)


def test_score_is_a_half_at_the_limit():
    place = np.arange(40)
    table = pd.DataFrame(
        {
            "x": place % 10,
            "depth": 1 + place // 10,
            "resistivity": np.where(place < 20, 10.0, 20.0),
            "Chargeability (mV/V)": 100.0,
        }
    )
    model = wx.TargetSection().fit(table)
    score = model.table_["score"]
    assert score[:20].to_numpy() == pytest.approx(0.5)
    assert score[20:].to_numpy() == pytest.approx(0.0470, abs=1e-3)
    own = wx.TargetSection(
        resistivity=(15, None), polarization=(None, 200)
    ).fit(table)
    assert own.n_found_ == 20


def test_types(ip):
    model = wx.TargetSection(method="types", random_state=0).fit(ip)
    table = model.table_
    assert part_in(table, LEACHATE) > 0.5
    assert part_in(table, CLAY) == 0
    assert model.types_["share"].sum() == pytest.approx(100)
    assert model.types_["resistivity"].is_monotonic_increasing
    assert table["membership"].between(1 / 8, 1).all()
    again = wx.TargetSection(method="types", random_state=0).fit(ip)
    pd.testing.assert_frame_equal(table, again.table_)


def test_no_type_is_the_target(ip):
    model = wx.TargetSection(
        method="types", resistivity=(None, 0.5), random_state=0
    ).fit(ip)
    assert model.n_found_ == 0
    assert "The nearest one is type" in " ".join(model.fit_log_)


def test_fuzzy_types_find_two_groups():
    random = np.random.RandomState(0)
    a = random.normal([0, 0], 0.1, (60, 2))
    b = random.normal([3, 1], 0.1, (30, 2))
    types = find_types(np.vstack([a, b]), 2, 2.0, random)
    share = types.share(np.vstack([a, b]))
    np.testing.assert_allclose(share.sum(axis=1), 1)
    assert (share[:60, 0] > 0.9).all() and (share[60:, 1] > 0.9).all()
    center = types.center(np.vstack([a, b]), share)
    np.testing.assert_allclose(center, [[0, 0], [3, 1]], atol=0.1)


def test_wells_decide(drilled):
    assert drilled.limits_ == {}
    assert part_in(drilled.table_, LEACHATE) > 0.6
    assert part_in(drilled.table_, CLAY) < 0.2
    assert list(drilled.wells_["target"]) == [0, 1, 0, 1, 0, 0]
    assert set(drilled.wells_["site"]) == {"P1", "P2", "P3", "P4"}


def test_straight_border(ip):
    model = wx.TargetSection(rule="lda").fit(ip, wells=make_wells())
    assert part_in(model.table_, LEACHATE) > 0.6
    assert model.table_["score"].between(0, 1).all()
    assert model.check_wells().attrs["accuracy"] > 70


def test_ground_that_no_well_met_is_not_decided(ip):
    few = make_wells().iloc[[0, 1, 5]]
    model = wx.TargetSection().fit(ip, wells=few)
    table = model.table_
    inside = table["x"].between(80, 90) & table["depth"].between(6, 10)
    assert not table.loc[inside, "known"].any()
    assert not table.loc[~table["known"], "found"].any()
    assert "not decided" in " ".join(model.fit_log_)


def test_hidden_wells(drilled, found):
    table = drilled.check_wells()
    assert list(table.index) == ["P1", "P2", "P3", "P4"]
    assert table.attrs["recall"] > 60
    assert table.attrs["accuracy"] > 70
    # The clay well is wrong with the resistivity alone.
    assert (
        table.loc["P3", "right"] > table.loc["P3", "right_resistivity"]
    )
    # Limits were not learned, so they are compared directly.
    direct = found.check_wells(make_wells())
    assert "right_resistivity" not in direct
    assert direct.loc["P3", "false_alarms"] == 0
    with pytest.raises(ValidationError, match="without wells"):
        found.check_wells()


def test_hiding_the_only_well_with_target(ip):
    few = make_wells().iloc[[0, 1, 4, 5]]
    table = wx.TargetSection().fit(ip, wells=few).check_wells()
    assert np.isnan(table.loc["P1", "right"])
    assert table.loc["P1", "not_decided"] == table.loc["P1", "points"]


def test_several_lines_and_prediction(ip, drilled):
    lines = {"A": ip, "B": wx.IP().fit(measure(1))}
    model = wx.TargetSection().fit(lines)
    assert set(model.table_["line"]) == {"A", "B"}
    assert set(model.zones_["line"]) == {"A", "B"}
    model.plot(line="B")
    with pytest.raises(ValidationError, match="no line 'C'"):
        model.plot(line="C")
    with pytest.raises(SurveyError, match="'line'"):
        wx.TargetSection().fit(lines, wells=make_wells())
    named = make_wells().assign(line="B")
    wx.TargetSection().fit(lines, wells=named)
    other = drilled.predict(lines["B"])
    assert part_in(other, LEACHATE) > 0.5
    assert part_in(other, CLAY) < 0.3
    drilled.plot(data=lines["B"])
    plt.close("all")


def test_phase_needs_own_limits():
    survey = measure(phase=True)
    ip = wx.IP().fit(survey)
    with pytest.raises(SurveyError, match="have a phase"):
        wx.TargetSection().fit(ip)
    model = wx.TargetSection(
        resistivity=(None, 10), polarization=(10, None)
    ).fit(ip)
    assert part_in(model.table_, LEACHATE) > 0.5
    model.plot("all")
    plt.close("all")


def test_resistivity_alone(ip):
    ert = wx.ERT().fit(measure())
    with pytest.raises(SurveyError, match="only a resistivity"):
        wx.TargetSection().fit(ert)
    with pytest.raises(SurveyError, match="needs a chargeability"):
        wx.TargetSection(polarization=(10, None)).fit(ert)
    model = wx.TargetSection(resistivity=(None, 10)).fit(ert)
    assert part_in(model.table_, CLAY) > 0.3
    assert "Only the resistivity" in " ".join(model.fit_log_)
    with pytest.raises(SurveyError, match="same properties"):
        wx.TargetSection().fit({"A": ip, "B": ert})


@pytest.mark.parametrize(
    "limits", [(10, 5), (None, None), (0, 5), 3, ("a", 1)]
)
def test_wrong_limits(ip, limits):
    with pytest.raises(ValidationError, match="`resistivity`"):
        wx.TargetSection(resistivity=limits).fit(ip)


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"x": 500}, "outside of the line"),
        ({"to": 0}, "deeper"),
        ({"Leachate": "maybe"}, "must be 1"),
        ({"Leachate": 0}, "target and the other ground"),
        ({"x": None}, "needs a number"),
    ],
)
def test_wrong_wells(ip, change, text):
    wells = make_wells().astype(object).assign(**change)
    with pytest.raises(SurveyError, match=text):
        wx.TargetSection().fit(ip, wells=wells)


@pytest.mark.parametrize("hills", [False, True])
def test_figures(ip, hills):
    line = wx.IP().fit(measure(hills=True)) if hills else ip
    model = wx.TargetSection(method="types", random_state=0).fit(line)
    figure = model.plot("all")
    assert len(figure.axes) >= 3
    model.plot(["type", "membership", "normalized"], stations=True)
    model.plot(smooth=0, contours=False, colors="jet")
    with pytest.raises(ValidationError, match="colormap"):
        model.plot(colors="nothing")
    with pytest.raises(ValidationError):
        wx.TargetSection().fit(line).plot("type")
    plt.close("all")


def test_wells_on_the_figure(drilled):
    ax = drilled.plot()
    assert len([a for a in ax.lines if a.get_gid() == "well"]) == 6
    plt.close("all")


@pytest.fixture(scope="module")
def explored():
    return wx.IP().fit(measure()).explore(20, random_state=0)


def test_chance_and_area_after_explore(explored):
    model = wx.TargetSection().fit(explored)
    table, area = model.table_, model.area_.loc["line"]
    assert table["chance"].between(0, 1).all()
    inside = table["x"].between(35, 50) & table["depth"].between(5, 9)
    clay = table["x"].between(*CLAY["x"])
    assert table["chance"][inside].mean() > 0.7
    assert table["chance"][clay].mean() < 0.1
    assert 0 < area["low"] <= area["median"] <= area["high"]
    assert area["found"] > 0
    assert model.zones_.loc[1, "chance"] > 0.5
    # The two properties of a row are one possible ground.
    both = (explored.sections_ < 10) & (explored.ip_sections_ > 10)
    kept = model._lines["line"].kept
    assert table["chance"].mean() == pytest.approx(
        both[:, kept].mean()
    )
    ax = model.plot("chance")
    assert "Chance" in ax.get_title(loc="left")
    plt.close("all")


def test_chance_with_wells_types_and_another_line(ip, explored):
    drilled = wx.TargetSection().fit(explored, wells=make_wells())
    assert (drilled.table_["chance"] > 0.5).any()
    types = wx.TargetSection(method="types", random_state=0)
    assert (types.fit(explored).table_["chance"] > 0.5).any()
    plain = wx.TargetSection().fit(ip)
    assert plain.area_ is None
    assert "chance" not in plain.table_
    assert "chance" in plain.predict(explored)
    mixed = wx.TargetSection().fit({"A": ip, "B": explored})
    assert list(mixed.area_.index) == ["B"]
    assert mixed.table_.groupby("line")["chance"].count()["A"] == 0
