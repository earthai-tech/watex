"""Mixing with sea water."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.water._sea import SEA, salinity


def estuary(n=10, most=0.06, seed=0, noise=0.03):
    random = np.random.default_rng(seed)
    share = np.linspace(0, most, n)
    fresh = {"chloride": 10, "sodium": 8, "iron": 0.5, "zinc": 0.03}
    table = pd.DataFrame({"site": [f"E{i}" for i in range(n)]})
    for name, content in fresh.items():
        mixed = share * SEA[name] + (1 - share) * content
        table[name] = mixed * np.exp(noise * random.normal(size=n))
    return table, 100 * share


def of(model, name):
    return model.substances_.set_index("substance").loc[name]


def test_salinity_of_the_practical_scale():
    # Checked with the TEOS-10 toolbox gsw 3.6.23.
    found = salinity([200, 1000, 3308, 10000, 53065])
    known = [0.0941, 0.4925, 1.7284, 5.6266, 34.9955]
    assert found == pytest.approx(known, abs=0.005)
    assert salinity(0) == 0


def test_ratio_of_the_sea():
    assert SEA["sodium"] / SEA["chloride"] == pytest.approx(
        0.557, abs=0.001
    )


def test_shares_and_origins():
    table, share = estuary()
    model = wx.SeawaterMixing().fit(table)
    assert model.sea_share_ == pytest.approx(share, abs=0.6)
    assert of(model, "sodium")["origin"] == "sea water"
    assert of(model, "iron")["origin"] == "not the sea water"
    assert of(model, "sodium")["trend"] == "rises"
    assert model.substances_[["above", "below"]].sum().sum() == 0
    assert any("'E0'" in t for t in model.fit_log_)


def test_metal_that_rises_without_the_sea():
    table, share = estuary()
    table["manganese"] = 0.04 + 0.05 * share
    row = of(wx.SeawaterMixing().fit(table), "manganese")
    assert row["trend"] == "rises"
    assert row["origin"] == "not the sea water"
    assert row["above"] >= 7


def test_metal_that_settles():
    table, share = estuary()
    table["iron"] = 0.5 * np.exp(-share)
    row = of(wx.SeawaterMixing().fit(table), "iron")
    assert row["trend"] == "falls"
    assert row["below"] >= 5


def test_few_samples_are_named_wrongly():
    wrong = []
    for seed in range(60):
        table, _ = estuary(seed=seed, noise=0.08)
        found = wx.SeawaterMixing().fit(table).deviations_["result"]
        found = found[found != "fresh reference"]
        wrong.append((found != "follows the mixing").mean())
    assert np.mean(wrong) < 0.07


def test_conductivity_and_chloride_agree():
    share = np.array([0, 0.01, 0.05, 0.2])
    salt = np.interp(
        35 * share,
        salinity(np.arange(0, 6e4, 5)),
        np.arange(0, 6e4, 5),
    )
    table = pd.DataFrame(
        {
            "chloride": share * SEA["chloride"],
            "EC (mS/cm)": salt / 1000,
        }
    )
    a = wx.SeawaterMixing().fit(table)
    b = wx.SeawaterMixing(tracer="conductivity").fit(table)
    assert b.sea_share_ == pytest.approx(a.sea_share_, abs=0.02)


def test_each_river_has_its_fresh_water():
    first, _ = estuary()
    second, _ = estuary(seed=1)
    second["site"] = "W" + second["site"]
    second["iron"] += 3
    both = pd.concat(
        [first.assign(River="A"), second.assign(River="B")]
    )
    model = wx.SeawaterMixing(group="river").fit(both)
    assert of(model, "iron")["above"] == 0
    alone = wx.SeawaterMixing().fit(both.drop(columns="River"))
    assert of(alone, "iron")["above"] >= 9
    model.plot("mixing", substance="iron")
    model.plot("shares")


def test_fresh_water_given_as_samples_or_contents():
    table, share = estuary()
    more = pd.DataFrame(
        {
            "site": ["U1", "U2", "U3"],
            "chloride": [9.0, 10, 11],
            "sodium": [8.0, 8, 8],
            "iron": [0.1, 0.5, 1.9],
            "zinc": [0.03, 0.03, 0.03],
        }
    )
    table = pd.concat([table, more], ignore_index=True)
    model = wx.SeawaterMixing(fresh=["U1", "U2", "U3"]).fit(table)
    assert of(model, "iron")["fresh"] == 0.5
    assert (
        model.deviations_["result"] == "fresh reference"
    ).sum() == 9
    given = wx.SeawaterMixing(fresh={"chloride": 10, "iron": 0.5})
    given.fit(table)
    assert given.sea_share_[:10] == pytest.approx(share, abs=0.6)
    assert of(given, "zinc")["origin"] == "not the sea water"
    assert of(given, "zinc")["above"] == 0
    with pytest.raises(ValidationError, match="must give the chlor"):
        wx.SeawaterMixing(fresh={"iron": 1}).fit(table)
    with pytest.raises(ValidationError, match="fresh"):
        wx.SeawaterMixing(fresh=["nowhere"]).fit(table)


def test_own_sea_water():
    table, share = estuary()
    table["iron"] = 0.5 + 0.2 * share
    model = wx.SeawaterMixing(sea={"iron": 20.5}).fit(table)
    assert of(model, "iron")["above"] == 0
    with pytest.raises(ValidationError, match="from zero for 'iron'"):
        wx.SeawaterMixing(sea={"iron": -1}).fit(table)


def test_hidden_values():
    table, _ = estuary()
    table["Pb"] = ["<0.005"] * 9 + [0.2]
    # The mixing brings far more sodium than this limit.
    table["sodium"] = [*table["sodium"][:9].astype(object), "<1"]
    model = wx.SeawaterMixing().fit(table)
    lead = model.deviations_.query("substance == 'lead'")["result"]
    assert lead.tolist() == (
        ["fresh reference"]
        + ["under the detection limit"] * 8
        + ["above the mixing"]
    )
    assert of(model, "sodium")["below"] == 1
    model.plot("mixing", substance="lead")


def test_row_without_chloride_keeps_the_limits_in_place():
    table, _ = estuary()
    table["Pb"] = [0.1, 0.1, "<0.005", *[0.1] * 7]
    table.loc[1, "chloride"] = np.nan
    model = wx.SeawaterMixing().fit(table)
    lead = model.deviations_.query("substance == 'lead'")
    # Much less than the 0.1 of the fresh water.
    hidden = lead[lead["result"] == "below the mixing"]
    assert hidden["site"].tolist() == ["E2"]
    assert len(model.site_) == 9


def test_sodium_that_looks_wrong():
    table, share = estuary()
    others = {"calcium": 10, "magnesium": 4, "sulfate": 6}
    for name, content in others.items():
        table[name] = content + share / 100 * SEA[name]
    table["bicarbonate"] = 40.0
    good = wx.SeawaterMixing().fit(table)
    assert not any("Sodium" in t for t in good.fit_log_)
    table["sodium"] *= 0.3
    log = wx.SeawaterMixing().fit(table).fit_log_
    assert any("check the sodium" in t for t in log)


def test_warnings_on_the_water():
    table, _ = estuary(most=0.004)
    log = wx.SeawaterMixing().fit(table).fit_log_
    assert any("No sample has 1%" in t for t in log)
    table["chloride"] += 200
    log = wx.SeawaterMixing().fit(table).fit_log_
    assert any("already salty" in t for t in log)
    table.loc[9, "chloride"] = 40000
    log = wx.SeawaterMixing().fit(table).fit_log_
    assert any("saltier than the sea" in t for t in log)


def test_wrong_tables():
    table, _ = estuary()
    table["conductivity"] = 500.0
    with pytest.raises(SurveyError, match="tracer='conductivity'"):
        wx.SeawaterMixing().fit(table.drop(columns="chloride"))
    with pytest.raises(SurveyError, match="as much salt"):
        wx.SeawaterMixing(sea={"chloride": 5}).fit(table)
    table["river"] = ["A"] * 9 + [None]
    with pytest.raises(SurveyError, match="empty cell"):
        wx.SeawaterMixing(group="river").fit(table)
    alone = wx.SeawaterMixing().fit(table[["site", "chloride"]])
    assert alone.substances_.empty
    alone.plot("shares")
    with pytest.raises(SurveyError, match="No substance"):
        alone.plot()


def test_the_default_figure_draws_every_ratio():
    table, _ = estuary()
    table.loc[5:, "iron"] *= 4
    table.loc[5:, "zinc"] /= 4
    model = wx.SeawaterMixing().fit(table)
    ax = model.plot()
    rows = [t.get_text() for t in ax.get_yticklabels()]
    assert set(rows) == {"sodium", "iron", "zinc"}
    lines = {line.get_label(): line for line in ax.lines}
    known = model.deviations_.query("ratio > 0")
    for label, result in (
        ("Above: added on the way", "above the mixing"),
        ("Below: removed on the way", "below the mixing"),
    ):
        drawn = np.sort(lines[label].get_xdata())
        part = known[known["result"] == result]
        assert len(part) >= 4
        assert drawn == pytest.approx(np.sort(part["ratio"]))
