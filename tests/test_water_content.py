"""WaterContent: law, temperature, samples, zones and figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.processing._temperature import factor, read_temperature


def make_table(water=0.5, warm=25.0):
    """A known section: 20 % of water above 45 %, with one law."""
    x, depth = np.meshgrid(
        np.arange(5, 100, 5.0), [1, 3, 5, 8, 12, 17]
    )
    content = np.where(depth < 6, 0.2, 0.45)
    rho = 1.5 * water * factor(warm) * content**-2.1
    return pd.DataFrame(
        {
            "x": x.ravel(),
            "depth": depth.ravel(),
            "resistivity": rho.ravel(),
        }
    ).assign(content=content.ravel())


def make_samples(table, places=(30, 60), size=0.0):
    out = table[table["x"].isin(places)].copy()
    noise = np.random.default_rng(1).normal(0, size, len(out))
    out["water_content"] = out["content"] + noise
    return out[["x", "depth", "water_content"]]


@pytest.fixture(scope="module")
def table():
    return make_table()


@pytest.fixture(scope="module")
def found(table):
    model = wx.WaterContent((0.3, 0.8), random_state=0)
    return model.fit(table)


def test_a_known_law_gives_the_content(table):
    model = wx.WaterContent(0.5, factor=1.5, exponent=2.1).fit(table)
    out = model.table_
    np.testing.assert_allclose(out["water_content"], table["content"])
    np.testing.assert_allclose(out["low"], out["high"])
    zone = model.zone(x=(20, 60), depth=(0, 4))
    assert zone.loc["mean", "median"] == pytest.approx(0.2)
    # Two rows of blocks: 0 to 2 m, and 2 to 4 m.
    assert zone.loc["height", "median"] == pytest.approx(0.8)
    assert zone.loc["volume", "median"] == pytest.approx(9 * 5 * 0.8)


def test_the_range_holds_the_truth(table, found):
    out = found.table_
    assert (out["low"] < table["content"]).all()
    assert (table["content"] < out["high"]).all()
    # The law is the same for all the blocks.
    zone, block = found.zone(depth=(0, 4)).loc["mean"], out.iloc[0]
    assert zone["high"] - zone["low"] == pytest.approx(
        block["high"] - block["low"], rel=0.05
    )
    assert any("explore" in text for text in found.fit_log_)
    assert any("No sample" in text for text in found.fit_log_)


def test_samples_make_the_range_smaller(table, found):
    samples = make_samples(table, size=0.02)
    model = wx.WaterContent((0.3, 0.8), random_state=0)
    model.fit(table, samples=samples)
    wide = found.mean_["high"] - found.mean_["low"]
    assert model.mean_["high"] - model.mean_["low"] < 0.6 * wide
    real = table["content"]
    assert (model.table_["water_content"] - real).abs().max() < 0.06
    assert model.n_samples_ == len(samples)
    assert {"found", "low", "high"} <= set(model.samples_)
    check = model.check_samples()
    assert list(check.index) == ["30 m", "60 m"]
    assert check.attrs["error"] < 0.06
    assert check.attrs["inside"] > 70


def make_waste(ratio=0.1):
    """A waste whose grains carry a part of the current."""
    table = make_table()
    water = 1 / table["resistivity"]
    grains = np.where(table["depth"] < 10, 3.0, 0.5) * water
    table["resistivity"] = 1 / (water + grains)
    part = ratio * grains * table["resistivity"]
    return table.assign(chargeability=1000 * part)


def test_the_polarization_takes_the_grains_away():
    waste = make_waste()
    known = {
        "factor": 1.5,
        "exponent": 2.1,
        "random_state": 0,
    }
    right = wx.WaterContent(0.5, polarization_ratio=0.1, **known)
    right = right.fit(waste)
    truth = waste["content"]
    assert np.allclose(right.table_["water_content"], truth)
    blind = wx.WaterContent(0.5, polarization_ratio=None, **known)
    blind = blind.fit(waste).table_["water_content"]
    assert (blind > 1.15 * truth).all()
    range_ = wx.WaterContent((0.4, 0.6), random_state=0).fit(waste)
    ends = range_.table_
    inside = (ends["low"] <= truth) & (truth <= ends["high"])
    assert inside.mean() > 0.9
    assert "polarization_ratio" in range_.law_.index


def test_grains_that_could_carry_everything():
    water = wx.WaterContent(0.5, random_state=0)
    water.fit(make_waste().assign(chargeability=90.0))
    assert "means not known" in " ".join(water.fit_log_)
    assert (water.table_["low"] == 0).all()


def test_a_phase_is_not_used(table):
    water = wx.WaterContent(0.5, random_state=0)
    water.fit(table.assign(phase=-20.0))
    assert "The phase is not used" in " ".join(water.fit_log_)
    assert "polarization_ratio" not in water.law_.index


def test_warm_ground_looks_wetter(table):
    laws = {"factor": 1.5, "exponent": 2.1}
    cold = wx.WaterContent(0.5, **laws).fit(table)
    warm = wx.WaterContent(0.5, temperature=45, **laws).fit(table)
    assert warm.water_content_ < 0.9 * cold.water_content_
    known = make_table(warm=45)
    right = wx.WaterContent(0.5, temperature=45, **laws).fit(known)
    np.testing.assert_allclose(
        right.table_["water_content"], known["content"]
    )
    deep = pd.DataFrame({"depth": [0, 10], "temperature": [15, 45]})
    both = wx.WaterContent(0.5, temperature=deep, **laws).fit(table)
    top = both.table_["depth"] < 2
    ratio = both.table_["water_content"] / cold.table_["water_content"]
    assert ratio[top].min() > 1 > ratio[~top].min()


def test_effect_of_the_temperature():
    assert factor(25) == 1
    assert factor(75) == pytest.approx(0.5)
    assert factor(25, reference=50) == pytest.approx(1.5)
    depth, low, high = read_temperature((10, 30))
    assert (depth[0], low[0], high[0]) == (0, 10, 30)


def test_sections_of_explore():
    plan = wx.make_survey("wenner", n_electrodes=20)
    mesh = wx.Mesh2D.from_survey(plan)
    content = mesh.fill(0.2)
    content[mesh.box(depth=(5, 60))] = 0.45
    ground = wx.Ground2D(mesh, 0.75 * content**-2.1)
    ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
    law = {"factor": 1.5, "exponent": 2.1, "random_state": 0}
    before = wx.WaterContent(0.5, **law).fit(ert)
    after = wx.WaterContent(0.5, **law).fit(
        ert.explore(20, random_state=0)
    )
    assert before.table_["low"].equals(before.table_["high"])
    assert (after.table_["low"] < after.table_["high"]).mean() > 0.9
    assert not any("explore" in text for text in after.fit_log_)


def test_too_conductive_for_this_water(table):
    model = wx.WaterContent(5.0).fit(table)
    assert model.table_["water_content"].max() <= 0.7
    assert any("conduct more" in text for text in model.fit_log_)


def test_samples_that_no_law_explains(table):
    wrong = make_samples(table).assign(
        water_content=lambda t: 0.65 - t["water_content"]
    )
    model = wx.WaterContent((0.3, 0.8), random_state=0)
    model.fit(table, samples=wrong)
    assert any("No law" in text for text in model.fit_log_)


def test_plots(table, found):
    figure = found.plot("all", title="Cell 3")
    assert len(figure.axes) >= 4
    drilled = wx.WaterContent((0.3, 0.8), random_state=0).fit(
        table, samples=make_samples(table)
    )
    ax = drilled.plot()
    assert "sample" in [a.get_gid() for a in ax.collections]
    with pytest.raises(ValidationError):
        found.plot("nothing")
    with pytest.raises(ValidationError, match="axes"):
        found.plot(["low", "high"], ax=ax)
    plt.close("all")


@pytest.mark.parametrize(
    "options",
    [
        {"water_resistivity": 0},
        {"water_resistivity": (2, 1)},
        {"water_resistivity": "salty"},
        {"water_resistivity": 1, "exponent": (1, 2, 3)},
        {"water_resistivity": 1, "temperature": 200},
        {"water_resistivity": 1, "temperature": (30, 10)},
        {"water_resistivity": 1, "temperature": {"depth": [1]}},
    ],
)
def test_wrong_options(table, options):
    with pytest.raises(ValidationError):
        wx.WaterContent(**options).fit(table)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"water_content": 35}, "fraction"),
        ({"x": 900}, "No sample"),
        ({"depth": 80}, "No sample"),
        ({"water_content": np.nan}, "no number"),
    ],
)
def test_wrong_samples(table, change, message):
    samples = make_samples(table).assign(**change)
    with pytest.raises(SurveyError, match=message):
        wx.WaterContent(0.5).fit(table, samples=samples)


def test_wrong_questions(table, found):
    with pytest.raises(ValidationError, match="no block"):
        found.zone(x=(500, 600))
    with pytest.raises(ValidationError, match="without samples"):
        found.check_samples()
    one = wx.WaterContent(0.5).fit(
        table, samples=make_samples(table, places=(30,))
    )
    with pytest.raises(ValidationError, match="two or more"):
        one.check_samples()
