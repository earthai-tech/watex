"""MADF: detectors, threshold, zones, prediction and figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from sklearn.metrics import roc_auc_score

import watex as wx
from watex.exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
)
from watex.geophysics.madf._detectors import find_threshold
from watex.geophysics.madf._line import make_features, read_line

LEAK = {"x": (65, 85), "depth": (7, 15)}


def measure(leak=True, seed=0, hills=False):
    """Waste of 30 ohm.m on a rock, and leachate under it."""
    plan = wx.make_survey(
        "wenner", n_electrodes=32, dipoles=range(1, 11)
    )
    if hills:
        x = plan.electrodes["x"]
        plan = plan.with_topography(
            pd.DataFrame(
                {"x": x, "elevation": 100 + 4 * np.sin(x / 30)}
            )
        )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(300)
    rho[mesh.box(depth=(0, 7))] = 30
    if leak:
        rho[mesh.box(**LEAK)] = 5
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=seed)


@pytest.fixture(scope="module")
def section():
    return wx.ERT().fit(measure())


@pytest.fixture(scope="module")
def madf(section):
    return wx.MADF(random_state=0).fit(section)


def in_leak(table):
    return table["x"].between(*LEAK["x"]) & table["depth"].between(
        *LEAK["depth"]
    )


def test_finds_the_leak(madf):
    table = madf.table_
    assert roc_auc_score(in_leak(table), table["score"]) > 0.9
    best = madf.zones_.loc[1]
    assert best["x_from"] < 75 < best["x_to"]
    assert best["ratio"] < 0.7
    found = madf.check(**LEAK)
    assert found["sensitivity"] > 0.7
    assert found["false_alarms"] < 0.15
    assert found["youden"] == pytest.approx(
        found["sensitivity"] - found["false_alarms"]
    )


def test_score_is_the_mean_of_the_detectors(section):
    madf = wx.MADF(contrast=1, random_state=0).fit(section)
    table = madf.table_
    parts = table[["forest", "svm", "neighbors"]]
    np.testing.assert_allclose(table["score"], parts.mean(axis=1))
    # Each detector goes from 0 to 1, and calls 10 percent unusual.
    np.testing.assert_allclose(parts.min(), 0, atol=1e-12)
    np.testing.assert_allclose(parts.max(), 1)
    assert table["votes"].sum() == pytest.approx(
        0.3 * len(table), abs=4
    )
    anomaly = table["score"] > madf.threshold_
    assert (table["anomaly"] == anomaly).all()
    assert madf.n_anomalies_ == anomaly.sum()
    voted = table["votes"] >= 2
    assert madf.sensitivity_ == anomaly[voted].mean()
    assert madf.specificity_ == 1 - anomaly[~voted].mean()


def test_section_against_the_measurements(madf):
    first = wx.MADF(
        source="measured",
        background="line",
        contrast=1,
        log=False,
        clean=2,
        random_state=0,
    ).fit(measure())
    table = first.table_
    old = roc_auc_score(in_leak(table), table["score"])
    new = roc_auc_score(in_leak(madf.table_), madf.table_["score"])
    assert new > old + 0.1
    assert "standard deviations" in first.fit_log_[0]


@pytest.mark.parametrize(
    ("target", "sign"), [("low", -1), ("high", 1)]
)
def test_target(section, target, sign):
    madf = wx.MADF(target=target, random_state=0).fit(section)
    picked = madf.table_.query("anomaly")
    assert len(picked)
    assert (sign * np.log(picked["ratio"]) >= 0).all()


def test_small_changes_do_not_count(madf):
    clean = wx.ERT().fit(measure(leak=False))
    none = wx.MADF(random_state=0).fit(clean)
    every = wx.MADF(contrast=1, random_state=0).fit(clean)
    assert none.n_anomalies_ < every.n_anomalies_ / 2
    ratio = madf.table_.loc[madf.table_["score"] > 0, "ratio"]
    assert ((ratio >= 1.2) | (ratio <= 1 / 1.2)).all()


def test_same_seed_same_result(section, madf):
    again = wx.MADF(random_state=0).fit(section)
    pd.testing.assert_frame_equal(again.table_, madf.table_)


def test_file_survey_and_section_agree(section, madf, tmp_path):
    survey = measure()
    file = tmp_path / "line.csv"
    survey.to_frame().to_csv(file, index=False)
    found = wx.MADF(random_state=0).fit(survey)
    pd.testing.assert_frame_equal(found.table_, madf.table_)
    assert "usual settings of ERT" in found.fit_log_[-1]
    measured = wx.MADF(source="measured", random_state=0)
    a = measured.fit(file).table_
    b = measured.fit(section).table_
    np.testing.assert_allclose(
        a["resistivity"], b["resistivity"], rtol=1e-3
    )


def test_section_of_another_program(section):
    table = section.section_.query("x > 5 and x < 150 and depth < 25")
    names = {"rho": "resistivity"}
    table = table.rename(columns={"resistivity": "rho"})
    madf = wx.MADF(random_state=0).fit(table, columns=names)
    assert madf.n_points_ == len(table)
    assert madf.check(**LEAK)["sensitivity"] > 0.5
    madf.plot("all")


def test_predict(section, madf):
    pd.testing.assert_frame_equal(
        madf.predict(section)[["x", "depth", "resistivity", "ratio"]],
        madf.table_[["x", "depth", "resistivity", "ratio"]],
    )
    # A line on clean ground says what is usual.
    clean = wx.ERT().fit(measure(leak=False, seed=1))
    usual = wx.MADF(target="low", random_state=0).fit(clean)
    table = usual.predict(section)
    found = table["anomaly"][in_leak(table)].mean()
    assert found > 0.9
    assert usual.predict(clean)["anomaly"].mean() < 0.2
    ax = usual.plot(data=section)
    assert f"{100 * table['anomaly'].mean():.1f} %" in ax.get_title(
        loc="left"
    )


def test_search_of_the_settings(section):
    madf = wx.MADF(
        tune=2,
        detectors={"svm": {"kernel": "rbf"}},
        random_state=0,
    ).fit(section)
    assert madf.settings_["svm"]["kernel"] == "rbf"
    assert set(madf.settings_["forest"]) == {
        "n_estimators",
        "max_samples",
        "max_features",
    }
    table = madf.table_
    assert roc_auc_score(in_leak(table), table["score"]) > 0.8


def test_thresholds():
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.4, 0.6, 0.8])
    votes = np.array([0, 0, 1, 0, 0, 1, 1], dtype=bool)
    equal = (1, 1)
    # Two of the three votes without any alarm, or all with two.
    assert find_threshold(score, votes, "youden", equal) == 0.5
    assert find_threshold(score, votes, "cost", (5, 1)) == 0.5
    assert find_threshold(
        score, votes, "cost", (1, 5)
    ) == pytest.approx(0.25)
    assert find_threshold(score, votes, 0.7, equal) == 0.7
    assert find_threshold(
        score, votes, "percentile", equal
    ) == np.percentile(score, 95)


def test_a_cost_marks_more(section, madf):
    more = wx.MADF(threshold="cost", cost=(1, 50), random_state=0).fit(
        section
    )
    assert more.n_anomalies_ >= madf.n_anomalies_
    assert more.sensitivity_ == 1


def test_features():
    x, depth = np.meshgrid([0.0, 1, 2], [1.0, 2])
    value = np.array([1.0, 2, 4, 8, 16, 32])
    table = pd.DataFrame(
        {"x": x.ravel(), "depth": depth.ravel(), "resistivity": value}
    )
    table = pd.concat(
        [table.assign(x=table["x"] + 3 * i) for i in range(5)]
    )
    line = read_line(table, "section", log=[])
    _, down, right = make_features(line, line.resistivity).T
    # Resistivity minus the one above, and minus the one on the right.
    np.testing.assert_array_equal(down[:6], [0, 0, 0, 7, 14, 28])
    np.testing.assert_array_equal(right[:6], [-1, -2, 3, -8, -16, 24])


def test_uniform_ground():
    x, depth = np.meshgrid(np.arange(12.0), np.arange(1.0, 6))
    table = pd.DataFrame(
        {"x": x.ravel(), "depth": depth.ravel(), "resistivity": 100}
    )
    with pytest.raises(SurveyError, match="same resistivity"):
        wx.MADF().fit(table)
    with pytest.raises(SurveyError, match="not enough"):
        wx.MADF().fit(table[:20])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"cost": (1, 0)}, "two positive numbers"),
        ({"cost": 3}, "two positive numbers"),
        ({"detectors": {"tree": {}}}, "`detectors` must be"),
        ({"detectors": {"svm": 0.1}}, "`detectors` must be"),
        ({"threshold": 1.5}, "threshold"),
        ({"target": "water"}, "target"),
    ],
)
def test_wrong_options(section, options, message):
    with pytest.raises(ValidationError, match=message):
        wx.MADF(**options).fit(section)


def test_check_needs_a_zone_of_the_line(madf):
    with pytest.raises(ValidationError, match="a part of"):
        madf.check(x=(900, 950), depth=(0, 5))
    with pytest.raises(NotFittedError):
        wx.MADF().check(x=(0, 1), depth=(0, 5))


def test_plot(madf):
    ax = madf.plot(title="G1", stations={"BH": 75})
    title = ax.get_title(loc="left")
    assert title.startswith("G1: MADF, ")
    dots = [
        c
        for c in ax.collections
        if isinstance(c, PathCollection) and c.get_gid() == "anomalies"
    ]
    assert len(dots[0].get_offsets()) == madf.n_anomalies_
    bare = madf.plot(points=False, contours=False, colors="jet")
    assert len(bare.collections) < len(ax.collections)
    for kind, count in (("all", 2), ("detectors", 4)):
        figure = madf.plot(kind)
        assert len(figure.axes) == count
    _, axes = plt.subplots(2)
    madf.plot(["forest", "ratio"], ax=axes, smooth=0)


def test_plot_with_hills():
    madf = wx.MADF(random_state=0).fit(measure(hills=True))
    ax = madf.plot()
    assert ax.get_ylabel() == "Elevation (m)"
    assert ax.get_ylim()[1] > 100


def test_topography_everywhere(tmp_path):
    survey = measure(hills=True)
    ert = wx.ERT().fit(survey)
    ground = survey.topography
    madf = wx.MADF(random_state=0).fit(ert)
    table = madf.table_
    top = np.interp(table["x"], ground["x"], ground["elevation"])
    np.testing.assert_allclose(
        table["elevation"] + table["depth"], top, atol=0.1
    )
    # All the views, the red points too, are under the hills.
    axes = madf.plot(["resistivity", "ratio", "svm", "score"]).axes
    for ax in axes:
        assert ax.get_ylabel() == "Elevation (m)"
    dots = next(
        c for c in axes[-1].collections if c.get_gid() == "anomalies"
    )
    np.testing.assert_allclose(
        dots.get_offsets()[:, 1],
        table.loc[table["anomaly"], "elevation"],
    )
    # The measurements follow the ground too.
    first = wx.MADF(source="measured", random_state=0).fit(survey)
    assert first.plot().get_ylabel() == "Elevation (m)"

    # A section of another program: its elevations, or a file.
    section = ert.section_
    flat = section.drop(columns="elevation")
    file = tmp_path / "ground.csv"
    ground.to_csv(file, index=False)
    for data, hill in ((section, None), (flat, file)):
        other = wx.MADF(random_state=0).fit(data, topography=hill)
        np.testing.assert_allclose(
            other.table_["elevation"], section["elevation"], atol=0.1
        )
        assert other.plot().get_ylabel() == "Elevation (m)"
    level = wx.MADF(random_state=0).fit(flat)
    np.testing.assert_allclose(
        level.table_["elevation"], -level.table_["depth"]
    )
    ax = level.plot(data=flat, topography=file)
    assert ax.get_ylabel() == "Elevation (m)"

    with pytest.raises(ValidationError, match="own topography"):
        madf.predict(ert, topography=file)
    with pytest.raises(ValidationError, match="to `fit`"):
        madf.plot(topography=file)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"kind": "youden"}, "kind"),
        ({"kind": []}, "no view"),
        ({"kind": ["score", "all"]}, "kind"),
        ({"smooth": -1}, "negative"),
        ({"colors": "rainbows"}, "no colormap"),
        ({"kind": "all", "ax": np.array([None])}, "2 axes"),
    ],
)
def test_wrong_figures(madf, options, message):
    with pytest.raises(ValidationError, match=message):
        madf.plot(**options)
