import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import watex as wx
from watex.exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
    WatexWarning,
)
from watex.hydrogeology import _theis

T, S, RATE = 4e-4, 2e-4, 6.0
TIME = np.geomspace(0.5, 1440, 30)


def depth(minutes, radius, storativity=S):
    return _theis.drawdown(
        np.asarray(minutes) * 60,
        RATE / 3600,
        T,
        storativity * radius**2,
    )


def table(drawdown, time=TIME, noise=0.0, seed=0):
    random = np.random.default_rng(seed)
    drawdown = drawdown + random.normal(0, noise, len(time))
    return pd.DataFrame(
        {"time": time, "drawdown": np.maximum(drawdown, 0)}
    )


# --- specific capacity -----------------------------------------------


def test_specific_capacity():
    # Three boreholes with one flow, from the project's hydrogeologist.
    out = wx.specific_capacity(5, 10, [12, 20, 35])
    assert out == pytest.approx([2.5, 0.5, 0.2])
    assert wx.specific_capacity(5, 10, 12) == 2.5
    with pytest.raises(SurveyError, match="Got 9 m and 10 m"):
        wx.specific_capacity(5, 10, [12, 9])
    with pytest.raises(SurveyError, match="`flow`"):
        wx.specific_capacity(0, 10, 12)


# --- Theis solution --------------------------------------------------


def test_well_function_equals_published_values():
    # W(u) for u = 1e-4, 0.01 and 1, from the usual tables.
    u = np.array([1e-4, 0.01, 1])
    out = _theis.drawdown(1 / u, 4 * np.pi * 0.25, 0.25, 1.0)
    assert out == pytest.approx([8.6332, 4.0379, 0.2194], abs=1e-4)


@pytest.mark.parametrize("method", ["theis", "cooper_jacob"])
def test_finds_a_known_aquifer(method):
    test = wx.PumpingTest(method=method)
    test.fit(table(depth(TIME, 20)), pumping_rate=RATE, radius=20)
    rel = 1e-4 if method == "theis" else 0.02
    assert test.transmissivity_ == pytest.approx(T, rel=rel)
    assert test.storativity_ == pytest.approx(S, rel=rel)
    late = [600, 1440]
    assert test.predict(late) == pytest.approx(depth(late, 20), 5e-3)
    assert test.used_.all() == (method == "theis")


@pytest.mark.parametrize("method", ["theis", "cooper_jacob"])
def test_intervals_hold_the_true_aquifer(method):
    inside = []
    for seed in range(100):
        test = wx.PumpingTest(method=method).fit(
            table(depth(TIME, 20), noise=0.02, seed=seed),
            pumping_rate=RATE,
            radius=20,
        )
        for name, true in (("transmissivity", T), ("storativity", S)):
            low, high = test.intervals_[name]
            inside.append(low <= true <= high)
    assert 0.88 < np.mean(inside) <= 1


def test_recovery():
    after = np.geomspace(1, 600, 20)
    left = depth(after + 1440, 0.08) - depth(after, 0.08)
    test = wx.PumpingTest(method="recovery").fit(
        table(left, after), pumping_rate=RATE, pumping_time=1440
    )
    assert test.transmissivity_ == pytest.approx(T, rel=1e-3)
    assert np.isnan(test.storativity_)
    assert test.predict(after) == pytest.approx(left, abs=1e-3)
    assert test.fit_log_ == []
    moved = wx.PumpingTest(method="recovery").fit(
        table(left + 0.6, after), pumping_rate=RATE, pumping_time=1440
    )
    assert "ends at 0.60 m" in moved.fit_log_[0]


def test_units_do_not_change_the_aquifer():
    data = table(depth(TIME, 20))
    data["time"] /= 60
    test = wx.PumpingTest(time_unit="h", flow_unit="L/s")
    test.fit(data, pumping_rate=RATE / 3.6, radius=20)
    assert test.transmissivity_ == pytest.approx(T, rel=1e-4)


def test_field_file_with_water_levels(tmp_path):
    path = tmp_path / "essai.csv"
    levels = pd.DataFrame(
        {"Temps (min)": TIME, "ND (m)": 10 + depth(TIME, 20)}
    )
    levels.to_csv(path, index=False, sep=";", decimal=",")
    test = wx.PumpingTest()
    test.fit(path, pumping_rate=RATE, radius=20, static_level=10)
    assert test.transmissivity_ == pytest.approx(T, rel=1e-3)
    with pytest.raises(SurveyError, match="Add `static_level`"):
        test.fit(path, pumping_rate=RATE)
    with pytest.raises(SurveyError, match="drawdown is negative"):
        test.fit(path, pumping_rate=RATE, static_level=11)


def test_start_leaves_out_the_first_points():
    data = table(depth(TIME, 20))
    data.loc[TIME < 5, "drawdown"] *= 0.3
    test = wx.PumpingTest()
    test.fit(data, pumping_rate=RATE, radius=20, start=5)
    assert test.transmissivity_ == pytest.approx(T, rel=1e-3)
    assert (test.used_ == (TIME >= 5)).all()


# --- long-term yield -------------------------------------------------


def test_long_term_yield():
    # The loss of the borehole adds 3 m at this flow.
    test = wx.PumpingTest().fit(
        table(depth(TIME, 0.08) + 3), pumping_rate=RATE
    )
    assert test.transmissivity_ == pytest.approx(T, rel=1e-3)
    ten_years = 10 * 365.25 * 1440
    final = 3 + depth([ten_years], 0.08)[0]
    flow = test.long_term_yield(final / 2, years=10)
    assert flow == pytest.approx(RATE / 2, rel=1e-3)
    with pytest.warns(WatexWarning, match="more than the flow"):
        test.long_term_yield(2 * final, years=10)


@pytest.mark.parametrize("method", ["theis", "cooper_jacob"])
def test_a_limit_of_the_aquifer_is_seen(method):
    # A tight fault acts like a second well.
    data = table(depth(TIME, 0.08) + depth(TIME, 60))
    test = wx.PumpingTest(method=method).fit(data, pumping_rate=RATE)
    assert "grows faster than the model" in test.fit_log_[-1]
    ten_years = [10 * 365.25 * 1440]
    final = depth(ten_years, 0.08) + depth(ten_years, 60)
    flow = test.long_term_yield(8, years=10)
    assert flow == pytest.approx(RATE * 8 / final[0], rel=0.02)


def test_recharge_is_seen():
    river = table(depth(TIME, 0.08) - depth(TIME, 60))
    test = wx.PumpingTest().fit(river, pumping_rate=RATE)
    assert "may receive water" in test.fit_log_[-1]


def test_yield_needs_the_pumped_borehole():
    data = table(depth(TIME, 20))
    test = wx.PumpingTest().fit(data, pumping_rate=RATE, radius=20)
    with pytest.raises(ValidationError, match="without `radius`"):
        test.long_term_yield(10, years=10)


# --- step test -------------------------------------------------------


def test_steps():
    flow = np.array([2.0, 4, 6, 8])
    q = flow / 3600
    steps = pd.DataFrame(
        {"Q": flow, "rabattement": 3000 * q + 5e5 * q**2}
    )
    test = wx.StepDrawdownTest().fit(steps)
    assert test.aquifer_loss_ == pytest.approx(3000)
    assert test.well_loss_ == pytest.approx(5e5)
    assert test.predict(flow) == pytest.approx(steps["rabattement"])
    assert test.efficiency(flow) == pytest.approx(
        100 * 3000 / (3000 + 5e5 * q)
    )
    with pytest.raises(SurveyError, match="at least 3 flows"):
        test.fit(steps[:2])


def test_steps_that_are_not_physical():
    better = pd.DataFrame({"flow": [2, 4, 6], "drawdown": [3, 5, 6.5]})
    test = wx.StepDrawdownTest().fit(better)
    assert test.well_loss_ == 0
    assert test.efficiency(4) == 100
    assert "no well loss" in test.fit_log_[-1]
    worse = pd.DataFrame({"flow": [2, 4, 6], "drawdown": [1, 7, 20]})
    test = wx.StepDrawdownTest().fit(worse)
    assert test.aquifer_loss_ == 0
    assert "not usual" in test.fit_log_[-1]


# --- estimators ------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "fit", "message"),
    [
        ({"method": "thies"}, {}, "Did you mean 'theis'"),
        ({"flow_unit": "m3/hr"}, {}, "Did you mean 'm3/h'"),
        (
            {},
            {"pumping_rate": -1},
            "`pumping_rate` must be a number",
        ),
        ({}, {"radius": 0}, "`radius` must be a number above 0"),
        ({"method": "recovery"}, {}, "needs `pumping_time`"),
        ({}, {"pumping_time": 10}, "only for method='recovery'"),
        ({}, {"start": 1400}, "at least 4 measurements"),
    ],
)
def test_wrong_options_explain(options, fit, message):
    test = wx.PumpingTest(**options)
    with pytest.raises(ValidationError, match=message):
        test.fit(
            table(depth(TIME, 20)), **{"pumping_rate": RATE, **fit}
        )


def test_wrong_data_explains():
    test = wx.PumpingTest(method="cooper_jacob")
    with pytest.raises(SurveyError, match="too short"):
        early = TIME[:12]
        test.fit(
            table(depth(early, 60), early),
            pumping_rate=RATE,
            radius=60,
        )
    with pytest.raises(SurveyError, match="wrong way"):
        test.fit(table(5 - np.log10(TIME)), pumping_rate=RATE)
    with pytest.raises(SurveyError, match="does not change"):
        test.fit(table(np.full(30, 2.0)), pumping_rate=RATE)


def test_behaves_like_scikit_learn():
    test = wx.PumpingTest(method="cooper_jacob", time_unit="h")
    with pytest.raises(NotFittedError):
        test.long_term_yield(10, years=1)
    assert clone(test).get_params() == test.get_params()
    data = table(depth(TIME, 0.1))
    before = data.copy()
    assert test.fit(data, pumping_rate=RATE) is test
    pd.testing.assert_frame_equal(data, before)
    assert test.to_frame().shape == (1, 3)
    assert "95% interval" in str(test.summary())


def test_plots():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    test = wx.PumpingTest(method="cooper_jacob").fit(
        table(depth(TIME, 20)), pumping_rate=RATE, radius=20
    )
    ax = test.plot()
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Not used" in names
    assert ax.yaxis_inverted() and ax.get_xscale() == "log"
    steps = pd.DataFrame({"flow": [2, 4, 6], "drawdown": [2, 5, 9]})
    ax = wx.StepDrawdownTest().fit(steps).plot()
    assert "Efficiency" in ax.get_title(loc="left")
    plt.close("all")
