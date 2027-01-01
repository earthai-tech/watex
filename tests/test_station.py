"""Stations that measure a water: messages, probes, alerts, power."""

import json

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


@pytest.fixture(scope="module")
def station():
    return wx.simulate_station(90)


@pytest.fixture(scope="module")
def watch(station):
    watch = wx.WaterWatch({"turbidity": 400, "ph": (4, 9)})
    return watch.fit(station.records, visits=station.visits)


def quiet_water(hours=24 * 30, step="1h", seed=0):
    """A water that changes little, every hour."""
    random = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "date": pd.date_range(
                "2026-01-01", periods=hours, freq=step
            ),
            "turbidity": 10 * np.exp(0.05 * random.normal(size=hours)),
            "ph": 7 + 0.02 * random.normal(size=hours),
        }
    )


# --- the messages


def test_messages_from_json_lines(tmp_path):
    lines = [
        {"ts": 1785578400000, "values": {"pH": 7.1, "turb": 12}},
        {"ts": 1785579300000, "values": {"pH": 7.0, "turb": 13}},
        {"ts": 1785581100000, "values": {"pH": 7.0, "turb": 14}},
    ]
    text = "\n".join(map(json.dumps, lines)) + '\n{"ts": 17855'
    file = tmp_path / "log.jsonl"
    file.write_text(text, encoding="utf-8")
    water = wx.read_station(file)
    assert list(water) == ["date", "turbidity", "ph"]
    assert water["date"][0] == pd.Timestamp("2026-08-01 10:00")
    log = " ".join(water.attrs["log"])
    assert "not complete" in log
    assert "milliseconds" in log


def test_a_long_table_and_two_sites():
    table = pd.DataFrame(
        {
            "device": ["A", "A", "B", "B"],
            "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"] * 2,
            "parameter": ["ph", "turbidity"] * 2,
            "value": [7, 12, 6.5, 30],
        }
    )
    water = wx.read_station(table)
    assert water["site"].tolist() == ["A", "B"]
    assert water["turbidity"].tolist() == [12, 30]
    assert len(wx.read_station(table, site="B")) == 1
    with pytest.raises(ValidationError, match="'A', 'B'"):
        wx.read_station(table, site="C")


def test_clock_and_repeated_messages(station):
    water = wx.read_station(station.records)
    assert water["date"].is_monotonic_increasing
    assert water["date"].is_unique
    assert water["date"].min().year == 2026
    assert (water["temperature"].dropna() > 0).all()
    assert 0.95 < water.attrs["received"]["station"] < 1
    # What is read twice stays the same.
    again = wx.read_station(water)
    pd.testing.assert_frame_equal(again, water, check_like=True)


def test_the_last_value_of_a_date_is_kept():
    table = pd.DataFrame(
        {
            "date": ["2026-01-01 00:00"] * 2 + ["2026-01-01 01:00"],
            "ph": [7.0, np.nan, 7.2],
            "turbidity": [np.nan, 5.0, 6.0],
        }
    )
    water = wx.read_station(table)
    assert water[["ph", "turbidity"]].iloc[0].tolist() == [7.0, 5.0]


@pytest.mark.parametrize(
    ("table", "match"),
    [
        ([], "no message"),
        ([{"date": "2026-01-01"}], "no measurement"),
        ([{"date": "1970-01-01", "ph": 7}], "No message has"),
        (5, "Give a file"),
        ([{"date": 12, "ph": 7}], "cannot be read"),
    ],
)
def test_messages_that_cannot_be_used(table, match):
    with pytest.raises(SurveyError, match=match):
        wx.read_station(table)


def test_sensor_check_reads_a_station(station):
    water = wx.read_station(station.records)
    check = wx.SensorCheck(sensors=["conductivity"]).fit(water)
    stuck = check.problems_[check.problems_["problem"] == "stuck"]
    assert stuck["values"].max() > 80
    both = pd.concat([water.assign(site="A"), water.assign(site="B")])
    both.attrs = water.attrs
    with pytest.raises(SurveyError, match="Choose one"):
        wx.SensorCheck().fit(both)


# --- the probes


def test_correction_by_hand():
    date = pd.date_range("2026-01-01", periods=11, freq="D")
    water = pd.DataFrame({"date": date, "conductivity": 100.0})
    visits = pd.DataFrame(
        {
            "date": [date[10]],
            "quantity": ["conductivity"],
            # The river rose by 2 during the cleaning.
            "before": [100],
            "after": [110],
            "field_before": [110],
            "field_after": [112],
            "standard": [1000],
            "reading": [980],
        }
    )
    probe = wx.ProbeCorrection().fit(water, visits)
    row = probe.errors_.iloc[0]
    assert row["fouling"] == pytest.approx(0.08)
    assert row["drift"] == pytest.approx(20 / 980)
    total = 0.08 + 20 / 980
    found = probe.corrected_["conductivity"]
    expected = 100 * (1 + total * np.linspace(0, 1, 11))
    np.testing.assert_allclose(found, expected)
    words = probe.grades_["conductivity"]
    # 3 % is passed after 2.99 days, and 10 % at the last one.
    assert words[:3].tolist() == ["excellent"] * 3
    assert words[3:10].tolist() == ["good"] * 7
    assert words[10] == "fair"


def test_small_errors_stay_and_large_ones_go():
    date = pd.date_range("2026-01-01", periods=21, freq="D")
    water = pd.DataFrame({"date": date, "ph": 7.0, "turbidity": 100.0})
    visits = pd.DataFrame(
        {
            "date": [date[10], date[10]],
            "quantity": ["ph", "turbidity"],
            "before": [7.0, 100],
            "after": [7.1, 160],
        }
    )
    probe = wx.ProbeCorrection().fit(water, visits)
    assert (probe.corrected_["ph"] == 7).all()
    assert np.isnan(probe.corrected_["turbidity"][10])
    assert probe.removed_ == 5
    # Nobody knows yet what happened after the last visit.
    assert (probe.grades_["ph"][11:] == "open").all()
    assert probe.corrected_["turbidity"][11:].eq(100).all()
    always = wx.ProbeCorrection(always=True).fit(water, visits)
    assert always.corrected_["ph"][10] == pytest.approx(7.1)


def test_correction_finds_the_true_water(station):
    probe = wx.ProbeCorrection().fit(station.records, station.visits)
    truth = station.truth.set_index("date")
    for name in ("turbidity", "conductivity"):
        errors = [
            (
                frame.set_index("date")[name]
                / truth[name].reindex(frame["date"])
                - 1
            )
            .abs()
            .median()
            for frame in (probe.data_, probe.corrected_)
        ]
        assert errors[1] < 0.4 * errors[0]


def test_visits_that_cannot_be_used(station):
    probe = wx.ProbeCorrection()
    with pytest.raises(SurveyError, match="no column"):
        probe.fit(station.records, pd.DataFrame({"date": ["2026"]}))
    visit = {"date": ["2026-07-01"], "quantity": ["nitrate"]}
    visit |= {"before": [1], "after": [2]}
    with pytest.raises(SurveyError, match="WATex corrects"):
        probe.fit(station.records, pd.DataFrame(visit))


# --- the alerts


def test_every_state_uses_only_the_past(station, watch):
    cut = len(watch.data_) // 2
    date = watch.data_["date"][cut]
    records = station.records
    past = records[pd.to_datetime(records["date"]) <= date]
    early = wx.WaterWatch(watch.limits).fit(
        past, visits=station.visits
    )
    one = early.states_[["date", "state"]]
    two = watch.states_[["date", "state"]].iloc[: len(one)]
    pd.testing.assert_frame_equal(one, two)


def test_predict_continues_the_record(station, watch):
    water = wx.read_station(station.records)
    first = water[water["date"] < "2026-08-10"]
    later = water[water["date"] >= "2026-08-10"]
    early = wx.WaterWatch(watch.limits)
    early = early.fit(first, visits=station.visits)
    found = early.predict(later)
    whole = watch.states_[watch.states_["date"] >= "2026-08-10"]
    assert found["state"].tolist() == whole["state"].tolist()
    with pytest.raises(ValidationError, match="later than"):
        early.predict(first)


def test_a_pollution_is_one_alert():
    water = quiet_water()
    water.loc[500:511, "turbidity"] *= 4
    watch = wx.WaterWatch().fit(water)
    assert watch.orange_ == 1
    alert = watch.alerts_.iloc[0]
    # The second measurement confirms it.
    assert alert["start"] == water["date"][501]
    assert alert["end"] == water["date"][511]
    assert alert["quantity"] == "turbidity"


def test_one_measurement_is_not_enough_but_a_limit_is():
    water = quiet_water()
    water.loc[500, "turbidity"] *= 6
    assert wx.WaterWatch().fit(water).orange_ == 0
    watch = wx.WaterWatch({"turbidity": 40}).fit(water)
    assert watch.red_ == 1
    assert "limit 40" in watch.alerts_["reason"][0]


def test_a_missing_value_is_never_green():
    water = quiet_water()
    water.loc[500:505, "ph"] = np.nan
    water = water.drop(index=range(600, 605))
    watch = wx.WaterWatch().fit(water)
    states = watch.states_["state"]
    assert (states[500:506] == "grey").all()
    assert (states[600:605] == "grey").all()
    assert watch.grey_ == 2
    assert watch.received_ < 100


def test_a_probe_that_is_stuck_or_impossible():
    water = quiet_water()
    water.loc[400:460, "turbidity"] = 10.0
    water.loc[600:604, "ph"] = 15.0
    watch = wx.WaterWatch().fit(water)
    assert watch.alerts_["state"].tolist() == ["grey", "grey"]
    reasons = " ".join(watch.alerts_["reason"])
    assert "stuck" in reasons
    assert "impossible" in reasons


def test_a_flood_is_not_a_pollution():
    water = quiet_water()
    water["level"] = 1.0
    water.loc[500:540, "turbidity"] *= 5
    assert wx.WaterWatch().fit(water).orange_ == 1
    water.loc[498:560, "level"] = 2.0
    assert wx.WaterWatch().fit(water).orange_ == 0
    limited = wx.WaterWatch({"turbidity": 30}).fit(water)
    assert limited.red_ == 1
    assert limited.alerts_["flood"][0]


def test_a_cleaning_is_not_a_pollution():
    water = quiet_water()
    water.loc[500:, "turbidity"] *= 0.5
    visit = [water["date"][499]]
    assert wx.WaterWatch().fit(water).orange_ == 1
    assert wx.WaterWatch().fit(water, visits=visit).orange_ == 0


def test_a_slow_change_needs_a_limit():
    water = quiet_water(24 * 60)
    water["turbidity"] *= np.linspace(1, 5, len(water))
    assert wx.WaterWatch().fit(water).orange_ == 0
    assert wx.WaterWatch({"turbidity": 30}).fit(water).red_ >= 1


def test_rules_give_the_same_answer(tmp_path):
    """A board with these rules finds what WATex finds."""
    water = quiet_water()
    watch = wx.WaterWatch({"turbidity": 400}).fit(water)
    file = watch.write_rules(tmp_path / "rules.json")
    rules = json.loads(file.read_text(encoding="utf-8"))
    assert rules["every_minutes"] == 60
    rule = rules["quantities"]["turbidity"]
    assert (rule["low"], rule["high"]) == (None, 400)
    last = water["turbidity"].iloc[-rule["before"] :]
    usual = np.exp(np.log(last).median())
    for factor, wanted in ((0.97, "green"), (1.05, "orange")):
        value = usual * rule["change"] * factor
        new = pd.DataFrame(
            {
                "date": water["date"].iloc[-1]
                + pd.to_timedelta([1, 2], unit="h"),
                "turbidity": value,
                "ph": 7.0,
            }
        )
        assert watch.predict(new)["state"].iloc[-1] == wanted


def test_messages_fit_in_an_sms(watch):
    texts = watch.messages()
    assert len(texts) == len(watch.alerts_)
    assert all(len(t) <= 160 and t.isascii() for t in texts)
    assert all(t.startswith("GREY") for t in watch.messages("grey"))


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"limits": {"nitrate": 5}}, "limits"),
        ({"limits": {"ph": (9, 6)}}, "lowest, highest"),
        ({"change": "15min"}, "Use at least"),
        ({"window": "12h"}, "4 times"),
        ({"sensitivity": 0}, "sensitivity"),
    ],
)
def test_wrong_options_of_a_watch(station, options, match):
    with pytest.raises(ValidationError, match=match):
        wx.WaterWatch(**options).fit(station.records)


def test_review_counts(station, watch):
    review = wx.AlertReview()
    review = review.fit(watch, station.events, samples=station.samples)
    assert review.seen_ + review.missed_ == len(station.events)
    assert review.seen_ >= 5
    assert review.seen_low_ < review.seen_ / 6 <= review.seen_high_
    assert 0 <= review.confirmed_ <= 1


def test_review_by_hand():
    alerts = pd.DataFrame(
        {
            "start": ["2026-01-02 02:00", "2026-01-20 00:00"],
            "end": ["2026-01-02 05:00", "2026-01-20 01:00"],
        }
    )
    events = pd.DataFrame({"start": ["2026-01-02", "2026-01-10"]})
    samples = pd.DataFrame(
        {
            "date": ["2026-01-02 06:00", "2026-01-20 02:00"],
            "confirmed": ["oui", "non"],
        }
    )
    period = "2026-01-01", "2026-01-31"
    review = wx.AlertReview().fit(
        alerts, events, samples=samples, period=period
    )
    assert (review.seen_, review.missed_) == (1, 1)
    assert review.false_alerts_ == 1
    assert review.per_month_ == pytest.approx(1)
    assert review.delay_ == 2
    assert review.confirmed_ == 0.5
    none = alerts.iloc[:0]
    empty = wx.AlertReview().fit(none, events, period=period)
    assert empty.seen_ == 0
    assert empty.seen_low_ == 0


# --- the energy, the network and the cost


def test_power_by_hand():
    parts = pd.DataFrame(
        {
            "name": ["board", "probes"],
            "volts": [4.0, 5.0],
            "current": [1, 100],
            "seconds": [None, 36],
            "per": ["always", "measure"],
        }
    )
    power = wx.StationPower(10, 1, reserve=4).fit(parts)
    # 4 mW all day, and 0.5 W during 96 times 36 seconds.
    daily = 0.096 + 0.48
    assert power.daily_ == pytest.approx(daily)
    assert power.lasts_ == pytest.approx(8 / daily)
    assert power.panel_needed_ == pytest.approx(daily / 2.8)
    assert power.enough_
    dark = power.simulate(np.zeros(20))
    assert dark["works"].sum() == int(8 / daily)
    assert power.simulate(np.full(20, 4.0))["works"].all()
    assert not wx.StationPower(1, 1).fit(parts).enough_
    with pytest.raises(SurveyError, match="24 hours"):
        wx.StationPower(10, 1, every="10s").fit(parts)


def test_network_finds_the_reach():
    river = wx.simulate_station(90, sites=3)
    network = wx.StationNetwork(["S1", "S2", "S3"])
    network = network.fit(river.records)
    assert network.reaches_["hours"].between(2.5, 3.5).all()
    found = network.locate(visits=river.visits)
    reaches = {"S1": "above S1", "S2": "S1 to S2", "S3": "S2 to S3"}
    hour = pd.Timedelta("1h")
    for event in river.events.itertuples():
        late = (found["start"] - event.start).abs() <= hour
        assert reaches[event.site] in set(found["reach"][late])


def test_network_without_a_link():
    random = np.random.default_rng(0)
    parts = [quiet_water(seed=s).assign(site=f"S{s}") for s in (1, 2)]
    table = pd.concat(parts)
    table["turbidity"] *= np.exp(random.normal(size=len(table)))
    network = wx.StationNetwork(["S1", "S2"]).fit(table)
    assert np.isnan(network.hours_)
    with pytest.raises(ValidationError, match="Give `hours`"):
        network.locate()
    given = wx.StationNetwork(["S1", "S2"], hours=[2]).fit(table)
    assert given.hours_ == 2


def test_cost_of_a_station():
    lines = pd.DataFrame(
        {
            "name": ["visits", "platform", "probes", "fee"],
            "kind": ["cost", "cost", "investment", "income"],
            "basis": ["station", "year", "", "station"],
            "amount": [20_000, 360_000, 3_600_000, 70_000],
            "life": [None, None, 3, None],
        }
    )
    cost = wx.ServiceCost(3, unit="station").fit(lines)
    # 20 000, and (360 000 + 1 200 000) / 36 months of a station.
    assert cost.cost_ == pytest.approx(20_000 + 1_560_000 / 36)
    assert cost.break_even_ == pytest.approx(1_560_000 / 12 / 50_000)
    assert "per station and month" in str(cost.summary())
    assert "station" in cost.plot().get_xlabel()
    with pytest.raises(SurveyError, match="basis"):
        wx.ServiceCost(3).fit(lines)


def test_figures(station, watch):
    probe = wx.ProbeCorrection().fit(station.records, station.visits)
    review = wx.AlertReview().fit(watch, station.events)
    for figure in (watch, probe, review):
        assert figure.plot().get_title(loc="left")
    assert watch.plot("ph").get_ylabel() == "pH"
    assert probe.plot("ph").get_ylabel() == "pH"


def test_a_pollution_during_an_alert_is_told():
    water = quiet_water()
    water.loc[500:540, "turbidity"] *= 2
    watch = wx.WaterWatch().fit(water)
    assert watch.orange_ == 1
    water.loc[520:540, "turbidity"] *= 4
    watch = wx.WaterWatch({"turbidity": 70}).fit(water)
    assert watch.alerts_["state"].tolist() == ["orange", "red"]
    watch = wx.WaterWatch().fit(water)
    assert watch.orange_ == 2
    start = watch.alerts_["start"].iloc[1]
    assert start - water["date"][520] <= pd.Timedelta("1h")
