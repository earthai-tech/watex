import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError

FOOT = {"foot": (14, 24, 0, 4)}


@pytest.fixture(scope="module")
def ground():
    plan = wx.make_survey("wenner", n_electrodes=20, spacing=2)
    mesh = wx.Mesh2D.from_survey(plan)
    return plan, mesh


def measure(ground, seed, rain=1.0, leak=1.0):
    """The rain changes all the line, the leak only one place."""
    plan, mesh = ground
    rho = mesh.fill(300) * rain
    rho[mesh.box(x=(14, 24), depth=(0, 4))] *= leak
    return wx.Ground2D(mesh, rho).simulate(
        plan, noise=0.005, random_state=seed
    )


@pytest.fixture(scope="module")
def lapse(ground):
    rain = [1, 0.95, 1.05, 1, 0.97, 1.03, 0.6, 0.6, 0.6]
    leak = [1, 1, 1, 1, 1, 1, 1, 0.4, 0.4]
    dates = pd.date_range("2025-01-01", periods=9, freq="30D")
    return wx.TimeLapse().fit(
        {
            f"{day:%Y-%m-%d}": measure(ground, i, rain[i], leak[i])
            for i, day in enumerate(dates)
        }
    )


@pytest.fixture(scope="module")
def watch(lapse):
    return wx.ZoneWatch(FOOT, n_normal=6).fit(lapse)


def test_a_leak_is_an_alarm_at_the_second_date(watch):
    assert watch.history_["state"].tolist() == [
        *["learning"] * 6,
        *("normal", "watch", "alarm"),
    ]
    zone = watch.zones_.iloc[0]
    assert zone["state"] == "alarm"
    assert zone["since"] == watch.lapse_.dates_[-1]
    assert watch.n_alarms_ == 1
    assert len(watch.alarms_) == 1
    assert watch.alarms_["largest"].iloc[0] < -30


def test_rain_is_taken_for_a_leak_without_the_line(lapse):
    alone = wx.ZoneWatch(FOOT, n_normal=6, compare="alone")
    states = alone.fit(lapse).history_["state"].tolist()
    assert states[6:] == ["watch", "alarm", "alarm"]


def test_own_limits(lapse):
    zones = pd.DataFrame(
        [("a", 14, 24, 0, 4, 90), ("b", 14, 24, 0, 4, None)],
        columns=["zone", "x1", "x2", "depth1", "depth2", "limit"],
    )
    found = wx.ZoneWatch(zones, n_normal=6, limit=10).fit(lapse)
    assert found.zones_["state"].tolist() == ["normal", "alarm"]
    np.testing.assert_allclose(found.zones_["fall"], [90, 10])


def test_a_fall_is_not_a_rise(lapse):
    rise = wx.ZoneWatch(FOOT, n_normal=6, look_for="rise")
    assert rise.fit(lapse).n_alarms_ == 0
    assert "alarm" not in set(rise.history_["state"])
    both = wx.ZoneWatch(FOOT, n_normal=6, look_for="both")
    assert both.fit(lapse).n_alarms_ == 1


def test_add_gives_the_same_as_fit(ground, lapse):
    lines = {
        "a": measure(ground, 0),
        "b": measure(ground, 1, leak=0.8),
        "c": measure(ground, 2, leak=0.4),
    }
    whole = wx.TimeLapse().fit(lines)
    last = lines.pop("c")
    part = wx.TimeLapse().fit(lines).add("c", last)
    assert part.dates_ == whole.dates_
    assert part.n_dates_ == 3
    pd.testing.assert_frame_equal(part.changes_, whole.changes_)
    pd.testing.assert_frame_equal(part.clear_, whole.clear_)
    pd.testing.assert_frame_equal(part.quality_, whole.quality_)
    with pytest.raises(ValidationError, match="already a date"):
        part.add("c", last)


def test_what_the_log_says(lapse, watch):
    text = " ".join(watch.fit_log_)
    assert "Only 6 normal dates" in text
    assert "cover 150 days" in text
    bad = copy.copy(lapse)
    bad.quality_ = lapse.quality_.copy()
    bad.quality_.iloc[-1, -1] = 9.0
    again = wx.ZoneWatch(FOOT, n_normal=6).fit(bad)
    assert "not explained well" in " ".join(again.fit_log_)


def test_a_zone_that_the_line_does_not_measure(lapse):
    zones = {"end": (0, 5, 3, 6), **FOOT}
    found = wx.ZoneWatch(zones, n_normal=6).fit(lapse)
    assert found.zones_["seen"].iloc[0] < 0.2
    assert found.zones_["seen"].iloc[1] > 0.7
    assert "end: the line measures only" in " ".join(found.fit_log_)


def test_report_and_figure(watch, tmp_path):
    ax = watch.plot()
    assert ax.get_title(loc="left") == "foot"
    plt.close("all")
    path = watch.write_report(
        tmp_path / "month.html", title="Dam <1>", author="Ana"
    )
    text = path.read_text(encoding="utf-8")
    assert "Dam &lt;1&gt;" in text
    assert "ALARM" in text
    assert "No engineer has checked" in text
    assert "`" not in text


def test_report_without_an_alarm(lapse, tmp_path):
    calm = wx.ZoneWatch(FOOT, n_normal=6, limit=95).fit(lapse)
    path = calm.write_report(tmp_path / "month.html", reviewer="Ben")
    text = path.read_text(encoding="utf-8")
    assert "Continue the usual" in text and "<p>None.</p>" in text
    assert "Checked by Ben" in text and "History of foot" in text


@pytest.mark.parametrize(
    ("zones", "options", "match"),
    [
        ({}, {}, "one zone or more"),
        ({"a": (1, 2, 3)}, {}, "four numbers"),
        ({"a": (9, 2, 0, 3)}, {}, "x1 < x2"),
        (pd.DataFrame({"zone": ["a"]}), {}, "no column"),
        ({"a": (14, 24, 0, 4)}, {"n_normal": 9}, "There are 9"),
        ({"a": (14, 24, 0, 4)}, {"n_normal": 2}, "n_normal"),
    ],
)
def test_wrong_input(lapse, zones, options, match):
    with pytest.raises(ValidationError, match=match):
        wx.ZoneWatch(zones, **{"n_normal": 6, **options}).fit(lapse)


def test_not_a_time_lapse():
    with pytest.raises(ValidationError, match="fitted TimeLapse"):
        wx.ZoneWatch(FOOT).fit([1, 2])
