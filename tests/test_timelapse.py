import matplotlib.pyplot as plt
import numpy as np
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


@pytest.fixture(scope="module")
def lines():
    plan = wx.make_survey("wenner", n_electrodes=20, spacing=2)
    mesh = wx.Mesh2D.from_survey(plan)
    dry = mesh.fill(300)
    wet = dry.copy()
    wet[mesh.box(x=(14, 24), depth=(0, 4))] = 150
    # An error that comes back at each date.
    fixed = 1 + 0.03 * np.random.default_rng(0).normal(size=len(plan))
    out = {}
    for seed, (name, rho) in enumerate(
        {"dry": dry, "same": dry, "wet": wet}.items()
    ):
        line = wx.Ground2D(mesh, rho).simulate(
            plan, noise=0.005, random_state=seed
        )
        value = line.data["resistance"].to_numpy() * fixed
        out[name] = plan.with_data(resistance=value)
    return out


@pytest.fixture(scope="module")
def lapse(lines):
    return wx.TimeLapse().fit(lines)


def test_only_the_real_change_is_found(lapse):
    assert lapse.changes_["same"].abs().max() < 5
    assert not lapse.clear_["same"].any()
    zone = lapse.zone(x=(14, 24), depth=(0, 4))
    assert list(zone.index) == ["dry", "same", "wet"]
    assert -60 < zone.loc["wet", "change"] < -35
    assert zone.loc["wet", "clear"] > 0.9
    away = lapse.changes_[lapse.changes_["x"] < 8]
    assert away["wet"].abs().max() < 10


def test_sections_and_changes_agree(lapse):
    part = lapse.sections_["wet"] / lapse.sections_["dry"]
    np.testing.assert_allclose(
        100 * (part - 1), lapse.changes_["wet"], atol=1e-8
    )
    assert lapse.n_dates_ == 3
    assert lapse.misfit_ < 2
    assert "n_dates" in str(lapse.summary())


def test_missing_measurements_are_matched_by_place(lines, lapse):
    part = lines["wet"]
    short = part.select(np.arange(len(part))[::-1][15:])
    found = wx.TimeLapse().fit([lines["dry"], short])
    assert found.dates_ == ["survey 1", "survey 2"]
    assert found.n_data_ == len(part) - 15
    assert any("Only these" in text for text in found.fit_log_)
    zone = found.zone(x=(14, 24), depth=(0, 4))
    assert -60 < zone["change"].iloc[1] < -35


def test_names_come_from_the_files(lines, monkeypatch):
    from watex.geophysics.ert import _timelapse

    monkeypatch.setattr(
        _timelapse,
        "read_ert",
        lambda path, **_: lines[path.split(".")[0]],
    )
    found = wx.TimeLapse().fit(["dry.dat", "wet.dat"])
    assert found.dates_ == ["dry", "wet"]


@pytest.mark.parametrize("kind", ["change", "clear", "section"])
def test_plots(lapse, kind):
    figure = lapse.plot(kind=kind)
    count = 3 if kind == "section" else 2
    assert len(figure.axes) == count
    ax = lapse.plot("wet", kind=kind, stations={"BH1": 20})
    assert "wet" in ax.get_title(loc="left")
    plt.close("all")


def test_wrong_input(lines):
    model = wx.TimeLapse()
    with pytest.raises(ValidationError, match="At least 2"):
        model.fit([lines["dry"]])
    with pytest.raises(ValidationError, match="as a list"):
        model.fit("dry.dat")
    with pytest.raises(ValidationError, match="own name"):
        model.fit(["a/line.dat", "b/line.dat"])
    with pytest.raises(ValidationError, match="2 percent is 0.02"):
        wx.TimeLapse(change_error=2).fit(lines)
    other = wx.make_survey("wenner", n_electrodes=20, spacing=3)
    other = other.with_data(resistivity=np.full(len(other), 100.0))
    with pytest.raises(SurveyError, match="in common"):
        model.fit([lines["dry"], other])


def test_a_small_change_of_all_the_soil_is_explained():
    """The calculation once stopped at a misfit of 4%."""
    plan = wx.make_survey("wenner", n_electrodes=28, spacing=3)
    mesh = wx.Mesh2D.from_survey(plan)
    lines = {}
    for seed, soil in enumerate((310, 250)):
        ground = mesh.fill(120)
        ground[mesh.box(depth=(0, 2))] = soil
        lines[f"date {seed}"] = wx.Ground2D(mesh, ground).simulate(
            plan, noise=0.007, random_state=seed
        )
    lapse = wx.TimeLapse().fit(lines)
    assert lapse.quality_.loc["date 1", "misfit"] < 1.5
