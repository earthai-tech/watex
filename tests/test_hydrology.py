import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

import watex as wx
from watex.cli import main
from watex.exceptions import SurveyError, ValidationError
from watex.hydrology._power import (
    fit_limit,
    fit_power,
    fit_shift,
)
from watex.hydrology._series import (
    Memory,
    bridge,
    draw_errors,
    error_memory,
    travel_time,
)


@pytest.fixture(autouse=True)
def close():
    yield
    plt.close("all")


def make_river(days=700, seed=0):
    """Return a daily river whose matter follows flow and rain."""
    random = np.random.default_rng(seed)
    rain = random.gamma(0.3, 12, days)
    flow = np.empty(days)
    level = 20.0
    for i, r in enumerate(rain):
        level += 0.15 * (12 - level) + 1.2 * r
        flow[i] = level
    noise = random.normal(0, 0.15, days)
    matter = 0.5 * flow**1.4 * np.exp(0.05 * rain + noise)
    return pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=days),
            "flow": flow,
            "rain": rain,
            "concentration": matter,
        }
    )


@pytest.fixture
def river():
    return make_river()


@pytest.fixture
def damaged(river):
    out = river.copy()
    for first in (40, 200, 430):
        out.loc[first : first + 20, "concentration"] = np.nan
    return out


def test_french_file_with_units(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text(
        "Date;Débit;MES\n"
        "13/01/2024 08:00;1500;0,02\n"
        "14/01/2024 08:00;3000;0,05\n"
        "14/01/2024 08:00;5000;0,07\n"
    )
    table = wx.read_river(
        path, flow_unit="L/s", concentration_unit="g/L"
    )
    assert table["flow"].tolist() == pytest.approx([1.5, 4.0])
    assert table["concentration"].tolist() == pytest.approx([20, 60])
    assert table["date"].iloc[0] == pd.Timestamp("2024-01-13 08:00")
    assert any("more than once" in n for n in table.attrs["log"])


def test_several_stations_need_a_name():
    table = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01"],
            "station": ["A", "B"],
            "flow": [1.0, 2.0],
        }
    )
    with pytest.raises((SurveyError, ValidationError), match="A"):
        wx.read_river(table)
    assert wx.read_river(table, site="B")["flow"].tolist() == [2.0]


def test_power_laws_find_their_numbers():
    x = np.geomspace(1, 1000, 200)
    law = fit_power(x, 3 * x**1.5)
    assert law.slopes[0] == pytest.approx(1.5)
    assert law.smearing == pytest.approx(1)
    y = np.where(x < 50, 2 * x**0.5, 2 * 50**-1.5 * x**2)
    law = fit_limit(x, y)
    assert law.slopes == pytest.approx((0.5, 2.0), abs=0.05)
    assert law.limit == pytest.approx(50, rel=0.15)


def _wander(random, number, memory):
    out = np.sqrt(1 - memory**2) * random.normal(size=number)
    for i in range(1, number):
        out[i] += memory * out[i - 1]
    return out


def _river(seed, matter, number=4000):
    random = np.random.default_rng(seed)
    flow = 520 * np.exp(0.5 * _wander(random, number, 0.97))
    noise = np.exp(0.6 * _wander(random, number, 0.9))
    return pd.DataFrame(
        {
            "date": pd.date_range("2012", periods=number),
            "flow": flow,
            "concentration": matter(flow) * noise,
        }
    )


def _jons(flow):
    """Rhône at Jons, as the observatory of the river gives it."""
    high = 3.83e-6 * np.maximum(flow - 40.7, 1) ** 2.37
    return np.where(flow < 606, 3.64e-3 * flow**1.27, high)


def test_two_parts_are_kept_only_when_they_are_there():
    for seed in range(6):
        two = wx.SedimentRating().fit(_river(seed, _jons))
        assert two.limit_ == pytest.approx(606, rel=0.35)
        assert two.power_[1] > two.power_[0] + 0.5
        one = _river(seed, lambda flow: 4e-4 * flow**1.75)
        assert np.isinf(wx.SedimentRating().fit(one).limit_)


def test_shift_of_the_last_part():
    x = np.geomspace(20, 3000, 400)
    y = np.where(
        x < 300, 0.1 * x, 30 * (np.maximum(x, 300) / 100 - 2) ** 1.3
    )
    law = fit_shift(x, y, fit_limit(x, y))
    assert law.shift == pytest.approx(200, rel=0.1)
    assert law.slopes == pytest.approx((1, 1.3), abs=0.05)
    assert law.predict(x) == pytest.approx(y, rel=0.05)
    # The equation of the last part gives the same curve.
    high = x[x > law.limit]
    found = law.last_factor * (high - law.shift) ** law.slopes[1]
    assert found == pytest.approx(law.predict(high))
    order = np.random.default_rng(0).permutation(400)
    river = pd.DataFrame(
        {
            "date": pd.date_range("2020", periods=400),
            "flow": x[order],
            "concentration": y[order],
        }
    )
    rating = wx.SedimentRating().fit(river)
    assert rating.shift_ == pytest.approx(law.shift)
    assert any("bent" in line for line in rating.fit_log_)
    note = rating.plot().texts[0].get_text()
    assert f"(Q - {law.shift:.3g})" in note
    flat = wx.SedimentRating(shift=0).fit(river)
    assert flat.shift_ == 0
    assert np.isnan(rating.predict([np.nan, 50])[0])


def test_shift_with_one_part():
    x = np.geomspace(20, 3000, 200)
    river = pd.DataFrame(
        {
            "date": pd.date_range("2020", periods=200),
            "flow": x,
            "concentration": 0.2 * (x - 15) ** 1.2,
        }
    )
    known = wx.SedimentRating(parts=1, shift=15).fit(river)
    assert known.power_ == pytest.approx([1.2])
    assert known.factor_ == pytest.approx(0.2)
    assert known.predict([10, 15, 115])[:2].tolist() == [0, 0]
    found = wx.SedimentRating(parts=1, shift="find").fit(river)
    assert found.shift_ == pytest.approx(15, rel=0.1)
    with pytest.raises(SurveyError, match="smaller than every flow"):
        wx.SedimentRating(parts=1, shift=25).fit(river)


def test_smearing_gives_the_mean():
    random = np.random.default_rng(0)
    x = random.uniform(1, 100, 20000)
    y = 2 * x * np.exp(random.normal(0, 0.6, x.size))
    law = fit_power(x, y, slope=1.0)
    assert law.predict(x).mean() == pytest.approx(y.mean(), rel=0.03)


def test_curve_of_the_mara_river():
    curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
    assert curve.method_ == "linear"
    # The paper gives 0.9483.
    assert curve.factor_ == pytest.approx(0.9483, rel=0.02)
    assert curve.predict([0.0, 100.0])[0] == 0


@pytest.mark.parametrize(
    ("station", "published"),
    [("Emarti", 220), ("New Mara Bridge", 710)],
)
def test_flux_of_the_mara_river(station, published):
    curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
    river = curve.transform(wx.datasets.load_mara(station))
    flux = wx.SedimentFlux(n_draws=50).fit(river)
    assert flux.daily_ == pytest.approx(published, rel=0.12)
    assert flux.covered_ == pytest.approx(26, abs=2)


def test_drift_of_the_sensor_is_said():
    random = np.random.default_rng(0)
    t = random.uniform(50, 500, 40)
    drift = np.exp(np.linspace(0, 0.8, 40))
    samples = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=40, freq="7D"),
            "turbidity": t,
            "concentration": t * drift,
        }
    )
    curve = wx.TurbidityCurve().fit(samples)
    assert any("drift" in note for note in curve.fit_log_)


def test_flux_of_a_constant_river():
    table = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", "2025-01-01"),
            "flow": 10.0,
            "concentration": 100.0,
        }
    )
    flux = wx.SedimentFlux().fit(table)
    # 1 kg/s during 366 days.
    assert flux.total_ == pytest.approx(86.4 * 366)
    assert flux.water_ == pytest.approx(10 * 86400 * 366)
    assert flux.concentration_ == pytest.approx(100)
    assert flux.half_time_ == pytest.approx(50)
    assert flux.covered_ == pytest.approx(100)
    low, high = flux.total_interval_
    assert low < flux.total_ < high
    months = flux.by("month")
    assert len(months) == 12
    assert months["load"].sum() == pytest.approx(flux.total_)


def test_gap_is_not_in_the_load(river):
    whole = wx.SedimentFlux().fit(river)
    cut = river.copy()
    cut.loc[100:200, "concentration"] = np.nan
    flux = wx.SedimentFlux().fit(cut)
    assert flux.total_ < whole.total_
    assert flux.covered_ < 90
    assert any("not in the total" in n for n in flux.fit_log_)


def test_hydrological_year(river):
    flux = wx.SedimentFlux(year_start=9).fit(river)
    names = flux.yearly_.index.tolist()
    assert names == ["2021-2022", "2022-2023", "2023-2024"]
    months = flux.by("month of the year")
    assert months.index[0] == "Sep"
    assert flux.yearly_["load"].sum() == pytest.approx(flux.total_)


def test_missing_concentration_asks_for_a_curve():
    table = wx.datasets.load_mara()
    with pytest.raises(SurveyError, match="TurbidityCurve"):
        wx.SedimentFlux().fit(table)


def test_gaps_are_estimated_with_their_interval(river, damaged):
    filler = wx.GapFiller(random_state=0).fit(damaged)
    gap = damaged["concentration"].isna().to_numpy()
    data = filler.data_
    assert filler.method_ == "trees"
    assert (data["source"][gap] == "estimated").all()
    assert (data["source"][~gap] == "measured").all()
    kept = data["concentration"][~gap]
    np.testing.assert_allclose(kept, river["concentration"][~gap])
    true = river["concentration"][gap]
    inside = (true >= data["low"][gap]) & (true <= data["high"][gap])
    assert inside.mean() > 0.75
    wrong = np.log(data["concentration"][gap] / true)
    assert np.exp(np.sqrt(np.mean(wrong**2))) < 1.5
    assert len(filler.gaps_) == 3
    assert filler.filled_ == pytest.approx(9, abs=0.1)
    coverage = filler.scores_["coverage"]
    assert coverage.between(80, 97).all()


def test_load_holds_the_error_of_the_gaps(river, damaged):
    filler = wx.GapFiller().fit(damaged)
    exact = {"flow_error": 0.0, "concentration_error": 0.0}
    flux = wx.SedimentFlux(**exact).fit(filler)
    low, high = flux.total_interval_
    assert low < flux.total_ < high
    truth = wx.SedimentFlux(**exact).fit(river).total_
    assert flux.total_ == pytest.approx(truth, rel=0.1)
    # The table alone does not know the errors of its values.
    table = wx.SedimentFlux(**exact).fit(filler.data_)
    assert np.ptp(table.total_interval_) == pytest.approx(0, abs=1e-6)
    assert table.estimated_ == pytest.approx(flux.estimated_)


def test_same_seed_same_result(damaged):
    first, second = (
        wx.SedimentFlux().fit(wx.GapFiller().fit(damaged))
        for _ in range(2)
    )
    np.testing.assert_array_equal(
        first.total_interval_, second.total_interval_
    )


def test_other_station_gives_the_travel_time(river, damaged):
    upstream = river[["date", "concentration"]].copy()
    upstream["date"] -= pd.Timedelta("3D")
    filler = wx.GapFiller(max_travel="10D").fit(
        damaged[["date", "flow", "concentration"]],
        stations={"up": upstream},
    )
    assert filler.travel_time_ == {"up": 72.0}
    assert filler.scores_["error_factor"]["trees"] < 1.3


def test_season_is_used_when_nothing_else_is_known(damaged):
    damaged.loc[200:220, ["flow", "rain"]] = np.nan
    filler = wx.GapFiller().fit(damaged)
    source = filler.data_["source"][200:221]
    assert (source == "season only").all()


def test_column_that_stops_with_the_sensor_is_not_used(damaged):
    damaged["turbidity"] = damaged["concentration"] / 0.9
    filler = wx.GapFiller().fit(damaged)
    assert any("'turbidity' stopped" in n for n in filler.fit_log_)
    without = wx.GapFiller().fit(damaged.drop(columns="turbidity"))
    pd.testing.assert_frame_equal(filler.scores_, without.scores_)


def test_nothing_known_in_the_gaps_leaves_the_season(damaged):
    empty = damaged["concentration"].isna()
    damaged.loc[empty, ["flow", "rain"]] = np.nan
    filler = wx.GapFiller().fit(damaged)
    assert filler.method_ == "season"
    assert any("time of the year" in n for n in filler.fit_log_)


def test_long_gaps_can_stay_empty(damaged):
    damaged.loc[300:380, "concentration"] = np.nan
    filler = wx.GapFiller(max_gap="30D").fit(damaged)
    assert filler.data_["concentration"][300:381].isna().all()
    assert (filler.data_["source"] == "missing").sum() == 81


def test_flood_that_was_never_measured_is_said(river):
    river.loc[river["flow"].idxmax(), "concentration"] = np.nan
    filler = wx.GapFiller("concentration").fit(river)
    assert any("extrapolation" in note for note in filler.fit_log_)


def test_flow_can_be_completed(river):
    table = river[["date", "flow", "rain"]].copy()
    table.loc[100:115, "flow"] = np.nan
    filler = wx.GapFiller("flow").fit(table)
    ratio = (filler.data_["flow"] / river["flow"])[100:116]
    assert ratio.between(0.5, 2).all()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"target": "rainfall"}, "target"),
        ({"max_gap": "long"}, "max_gap"),
        ({"method": "magic"}, "method"),
    ],
)
def test_wrong_options_are_explained(damaged, options, message):
    with pytest.raises(ValidationError, match=message):
        wx.GapFiller(**options).fit(damaged)


def test_too_few_values_are_refused(river):
    with pytest.raises(SurveyError, match="30"):
        wx.GapFiller().fit(river[:20])


def test_memory_of_the_errors():
    random = np.random.RandomState(0)
    errors = draw_errors(20000, Memory(40.0, 0.8), random)
    assert errors.std() == pytest.approx(1, abs=0.1)
    errors[::7] = np.nan
    found = error_memory(errors)
    assert found.steps == pytest.approx(40, rel=0.4)
    assert found.share == pytest.approx(0.8, abs=0.1)


def test_bridge_is_sure_at_its_sides():
    errors = np.full(41, np.nan)
    errors[[0, 40]] = 1.0, -1.0
    known = np.isfinite(errors)
    move, kept = bridge(errors, known, Memory(10.0, 1.0))
    assert move[[0, 40]] == pytest.approx([1, -1])
    assert move[20] == pytest.approx(0)
    assert kept[0] == pytest.approx(0)
    assert kept.argmax() == 20
    assert kept.max() < 1


def test_travel_time():
    random = np.random.default_rng(0)
    there = np.cumsum(random.normal(size=500))
    here = np.r_[np.full(7, np.nan), there[:-7]]
    shift, r = travel_time(here, there, 20, 1)
    assert shift == 7
    assert r == pytest.approx(1)


def test_plots(damaged):
    filler = wx.GapFiller().fit(damaged)
    ax = filler.plot(start="2022-02", end="2022-04")
    assert any(a.get_title(loc="left") for a in ax.figure.axes)
    filler.plot("test")
    flux = wx.SedimentFlux().fit(filler)
    assert len(flux.plot("series")) == 3
    for view in ("years", "months", "total", "time"):
        flux.plot(view)
    wx.SedimentRating().fit(damaged).plot()
    with pytest.raises(ValidationError, match="start"):
        filler.plot(start="soon")
    with pytest.raises(ValidationError, match="No value"):
        filler.plot(end="1999")


def make_laboratory(years=6, change=0.0, seed=0, every=35):
    """Samples with a higher content in summer, and a trend."""
    random = np.random.default_rng(seed)
    dates = pd.date_range(
        "2015-01-10", periods=years * 365 // every, freq=f"{every}D"
    )
    time = np.asarray((dates - dates[0]).days) / 365.25
    summer = np.cos(2 * np.pi * (dates.day_of_year - 200) / 365.25)
    noise = random.normal(0, 0.1, len(dates))
    level = 0.3 * np.asarray(summer) + change * time + noise
    return pd.DataFrame({"date": dates, "Pb": 40 * np.exp(level)})


def test_laboratory_file_with_units_and_limits(tmp_path):
    file = tmp_path / "labo.csv"
    file.write_text(
        "Date début;Date fin;Plomb (mg/kg);Hg (µg/kg);PCB 180 (ng/g)\n"
        "05/01/2017;02/02/2017;31,5;120;4\n"
        "02/02/2017;28/02/2017;28,0;90;<1\n",
        encoding="utf8",
    )
    table = wx.read_contaminants(file)
    assert table["date"].iloc[1] == pd.Timestamp("2017-02-02")
    assert table["end"].iloc[0] == pd.Timestamp("2017-02-02")
    assert table["lead"].tolist() == [31.5, 28.0]
    assert table["mercury"].tolist() == pytest.approx([0.12, 0.09])
    assert table["PCB 180"].tolist() == pytest.approx([4e-3, 5e-4])
    assert len(table.attrs["below"]["PCB 180"]) == 1


def test_place_between_the_limits():
    lab = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=3),
            "Pb": [10.0, 20.0, 30.0],
            "Ni": [30.0, 40.0, 50.0],
            "Cu": [150.0, 200.0, 100.0],
            "Sn": [1.0, 2.0, 3.0],
        }
    )
    quality = wx.SedimentQuality().fit(lab)
    status = dict(
        zip(quality.substances_, quality.status_, strict=True)
    )
    assert status["lead"] == "below the first limit"
    assert status["nickel"] == "between the limits"
    assert status["copper"] == "above the second limit"
    assert status["Sn"] == "no limit"
    assert quality.table_.loc["nickel", "above_pec"] == (
        pytest.approx(100 / 3)
    )
    with pytest.raises(ValidationError, match="smaller one first"):
        wx.SedimentQuality(limits={"lead": (50, 10)}).fit(lab)


def test_trend_without_the_season():
    lab = make_laboratory(change=-0.08)
    row = wx.SedimentQuality().fit(lab).trends_.loc["lead"]
    assert row["trend"] == pytest.approx(-8, abs=2)
    assert row["low"] < row["trend"] < row["high"] < 0
    assert row["season"] == "Jun-Aug"
    assert row["season_ratio"] == pytest.approx(np.exp(0.55), abs=0.3)


def test_false_trends_are_rare():
    from watex.hydrology._trend import quarter_of, seasonal_trend

    found = 0
    for seed in range(60):
        random = np.random.default_rng(seed)
        lab = make_laboratory(every=15, seed=seed)
        # Neighbours look like each other, during about 45 days.
        slow = np.empty(len(lab))
        slow[0] = random.normal()
        for i in range(1, len(slow)):
            slow[i] = 0.72 * slow[i - 1] + 0.7 * random.normal()
        values = lab["Pb"].to_numpy() * np.exp(0.15 * slow)
        time = np.arange(len(lab)) * 15 / 365.25
        trend = seasonal_trend(time, values, quarter_of(lab["date"]))
        found += trend.p_value < 0.1
    assert found <= 9


def test_too_few_samples_give_no_trend():
    lab = make_laboratory(years=1)
    row = wx.SedimentQuality().fit(lab).trends_.loc["lead"]
    assert np.isnan(row["trend"])


def test_flux_of_a_contaminant(river):
    lab = pd.DataFrame(
        {
            "date": river["date"].iloc[::20],
            "Pb": 30.0,
            "Zn": 100.0,
        }
    )
    flux = wx.ContaminantFlux().fit(river, lab)
    tonnes = wx.SedimentFlux().fit(river).total_
    assert flux.table_["load"].tolist() == pytest.approx(
        [30 * tonnes / 1000, 100 * tonnes / 1000]
    )
    for period in ("year", "month", "month of the year"):
        parts = flux.by(period)
        assert parts["lead"].sum() == pytest.approx(flux.total_[0])
    row = flux.table_.loc["lead"]
    assert row["low"] < row["load"] < row["high"]
    assert row["content"] == pytest.approx(30)


def test_flood_takes_the_samples_of_the_floods(river):
    limit = river["flow"].quantile(0.9)
    wet = river["flow"] > limit
    lab = river.loc[::9, ["date"]].copy()
    lab["Pb"] = np.where(wet[::9], 20.0, 40.0)
    lab["end"] = lab["date"] + pd.Timedelta("1D")
    flux = wx.ContaminantFlux(flood_flow=limit).fit(river, lab)
    assert flux.states_.loc["lead", "low water"] == 40
    assert flux.states_.loc["lead", "flood"] == 20
    assert 20 < flux.table_.loc["lead", "content"] < 40
    assert flux.sampled_ < 50
    assert any("passed during a sample" in m for m in flux.fit_log_)


def test_samples_of_another_period_are_refused(river):
    with pytest.raises(SurveyError, match="No sample"):
        wx.ContaminantFlux().fit(river, make_laboratory(years=1))


def test_plots_of_the_contaminants(river):
    lab = river.loc[::20, ["date"]].copy()
    lab["Pb"], lab["Ni"] = 30.0, np.linspace(20, 60, len(lab))
    quality = wx.SedimentQuality().fit(lab)
    for view in ("limits", "trend", "season"):
        quality.plot(view)
    quality.plot("trend", substances=["lead"])
    flux = wx.ContaminantFlux().fit(river, lab)
    for view in ("years", "months", "series"):
        flux.plot(view)
    with pytest.raises(ValidationError, match="gold"):
        flux.plot(substances=["gold"])


def make_stations(change=1.0, days=500, seed=0):
    """Two tributaries, and an outlet that carries their sum."""
    random = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=days)
    inputs, water, flux = {}, 0, 0
    for name, usual in (("North", 20), ("South", 50)):
        flow = random.gamma(2, usual, days)
        matter = 4 * flow**0.8
        inputs[name] = pd.DataFrame(
            {"date": dates, "flow": flow, "concentration": matter}
        )
        water, flux = water + flow, flux + flow * matter
    outlet = pd.DataFrame(
        {
            "date": dates,
            "flow": water,
            "concentration": change * flux / water,
        }
    )
    return outlet, inputs


@pytest.mark.parametrize(
    ("change", "status"),
    [(1.0, "balanced"), (0.5, "storage"), (1.9, "other inputs")],
)
def test_balance_between_stations(change, status):
    outlet, inputs = make_stations(change)
    budget = wx.FluxBudget().fit(outlet, inputs)
    load = wx.SedimentFlux().fit(outlet).total_
    assert budget.outlet_ == pytest.approx(load)
    wanted = (1 - 1 / change) * load
    assert budget.balance_ == pytest.approx(
        wanted, rel=0.02, abs=0.02 * load
    )
    assert budget.status_ == status
    low, high = budget.balance_interval_
    assert low < budget.balance_ < high
    stored = budget.series_["stored"].iloc[-1]
    assert stored == pytest.approx(-budget.balance_, abs=1e-6 * load)


def test_periods_of_the_budget_add_up():
    outlet, inputs = make_stations()
    budget = wx.FluxBudget(year_start=9).fit(outlet, inputs)
    for period in ("year", "month", "month of the year"):
        table = budget.by(period)
        assert table["inputs"].sum() == pytest.approx(budget.inputs_)
        assert table["days"].sum() == budget.days_
    assert list(budget.by("year").index) == ["2020-2021", "2021-2022"]
    assert budget.by("month of the year").index[0] == "Sep"
    alone = wx.SedimentFlux(year_start=9).fit(outlet).by("year")
    assert budget.by("year")["Outlet"].tolist() == pytest.approx(
        alone["load"].tolist(), rel=0.02
    )


def test_only_the_common_days_are_compared():
    outlet, inputs = make_stations()
    inputs["North"].loc[100:199, "concentration"] = np.nan
    budget = wx.FluxBudget().fit(outlet, inputs)
    assert 395 <= budget.days_ <= 400
    assert budget.balance_ == pytest.approx(
        0, abs=0.02 * budget.outlet_
    )
    assert any("'North' has the fewest" in m for m in budget.fit_log_)
    inputs["North"]["date"] += pd.Timedelta("900D")
    with pytest.raises(SurveyError, match="no day in common"):
        wx.FluxBudget().fit(outlet, inputs)


def test_values_each_hour_against_values_each_day():
    outlet, inputs = make_stations(days=60)
    hours = outlet.set_index("date").resample("1h").interpolate()
    budget = wx.FluxBudget().fit(hours.reset_index(), inputs)
    assert budget.days_ >= 58
    assert budget.status_ == "balanced"


def test_budget_holds_the_error_of_the_gaps():
    outlet, inputs = make_stations()
    sure = wx.FluxBudget().fit(outlet, inputs)
    inputs["South"].loc[100:260, "concentration"] = np.nan
    filler = wx.GapFiller(method="season").fit(inputs["South"])
    guess = wx.FluxBudget().fit(outlet, {**inputs, "South": filler})
    assert guess.days_ == sure.days_
    rows = [b.table_.loc["South"] for b in (sure, guess)]
    width = [(r["high"] - r["low"]) / r["load"] for r in rows]
    assert width[1] > width[0]


def test_budget_of_a_contaminant():
    outlet, inputs = make_stations()

    def carry(river, content):
        lab = river.loc[::25, ["date"]].assign(Pb=content)
        return wx.ContaminantFlux().fit(river, lab)

    inputs = {name: carry(r, 30.0) for name, r in inputs.items()}
    budget = wx.FluxBudget().fit(
        carry(outlet, 90.0), inputs, substance="lead"
    )
    assert budget.status_ == "other inputs"
    assert budget.inputs_ / budget.outlet_ == pytest.approx(
        1 / 3, rel=0.02
    )
    assert "kg" in str(budget.summary())
    with pytest.raises(ValidationError, match="ContaminantFlux"):
        wx.FluxBudget().fit(outlet, inputs, substance="lead")


def test_wrong_inputs_of_the_budget():
    outlet, inputs = make_stations()
    with pytest.raises(ValidationError, match="dictionary"):
        wx.FluxBudget().fit(outlet, [inputs["North"]])
    with pytest.raises(ValidationError, match="of the outlet"):
        wx.FluxBudget().fit(outlet, inputs, name="North")


def test_plots_of_the_budget():
    outlet, inputs = make_stations()
    many = {f"R{i}": inputs["North"] for i in range(9)}
    for budget in (
        wx.FluxBudget().fit(outlet, inputs),
        wx.FluxBudget().fit(outlet, many),
    ):
        for view in ("years", "months", "share", "total", "stored"):
            budget.plot(view)


@pytest.fixture(scope="module")
def drawn():
    """One fitted estimator of each kind, with its views."""
    from watex.cli._examples import make_contaminants as contents
    from watex.cli._examples import make_river as station

    river, samples = station(), contents()
    filler = wx.GapFiller().fit(river)
    outlet, inputs = make_stations()
    return [
        (
            wx.TurbidityCurve().fit(wx.datasets.load_mara_samples()),
            [None],
        ),
        (wx.SedimentRating().fit(river), [None]),
        (filler, ["series", "methods", "test"]),
        (
            wx.SedimentFlux().fit(filler),
            "series years months regime total double time".split(),
        ),
        (
            wx.SedimentQuality().fit(samples),
            ["limits", "boxes", "trend", "season"],
        ),
        (
            wx.ContaminantFlux().fit(filler, samples),
            ["years", "months", "regime", "series"],
        ),
        (
            wx.FluxBudget().fit(outlet, inputs),
            "years months share ring river total stored".split(),
        ),
    ]


@pytest.mark.parametrize(
    "style",
    [
        {},
        {
            "language": "fr",
            "frame": "box",
            "letters": True,
            "grid": "light",
            "numbers": False,
            "notes": False,
            "title": False,
            "legend": "right",
        },
    ],
)
def test_every_view_in_two_languages(drawn, style):
    for model, views in drawn:
        for view in views:
            kind = {} if view is None else {"kind": view}
            axes = np.ravel(model.plot(**kind, **style))
            axes[0].figure.canvas.draw()
            plt.close("all")


def test_own_look(drawn):
    flux = drawn[3][0]
    ax = flux.plot(
        "years",
        title="My river",
        labels={"Year": "An"},
        colors={"matter": "navy"},
        size=(9, 5),
    )
    assert tuple(ax.figure.get_size_inches()) == (9, 5)
    faces = {to_hex(p.get_facecolor()) for p in ax.patches}
    assert to_hex("navy") in faces
    titles = [a.get_title(loc="left") for a in ax.figure.axes]
    assert "My river" in titles


def test_look_of_the_session(drawn):
    flux = drawn[3][0]
    first = flux.plot("total").get_title(loc="left")
    try:
        wx.set_plot_style(language="fr")
        french = flux.plot("total").get_title(loc="left")
        again = flux.plot("total", language="en")
        assert french != first
        assert again.get_title(loc="left") == first
    finally:
        wx.set_plot_style()
    assert flux.plot("total").get_title(loc="left") == first
    plt.close("all")


@pytest.mark.parametrize(
    "style",
    [
        {"colour": "red"},
        {"size": 9},
        {"language": "de"},
        {"colors": {"matter": "no color"}},
    ],
)
def test_wrong_look(drawn, style):
    with pytest.raises((ValidationError, TypeError, ValueError)):
        drawn[3][0].plot("years", **style)


def test_figure_of_another_program():
    from matplotlib.figure import Figure

    figure = Figure()
    flux = wx.SedimentFlux().fit(make_river())
    flux.plot("series", figure=figure)
    assert len(figure.axes) >= 3
    with pytest.raises(ValidationError, match="figure"):
        wx.set_plot_style(figure=figure)


def test_shift_from_the_terminal(tmp_path, capsys):
    file = tmp_path / "river.csv"
    _river(0, _jons, 400).to_csv(file, index=False)
    command = ["rating", str(file), "--parts", "2", "--shift"]
    assert main([*command, "40.7"]) == 0
    out = capsys.readouterr().out
    assert "shift" in out and "40.7 m3/s" in out
    assert main([*command, "0"]) == 0
    assert "shift" not in capsys.readouterr().out
