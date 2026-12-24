"""Steps for soundings and profiles, on data with known errors."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError
from watex.forward import LayeredEarth

AB2 = np.array(
    [1.0, 2, 3, 4, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24]
    + [20, 24, 28, 32, 36, 40, 45, 50, 55, 60]
    + [55, 60, 70, 80, 90, 100, 110]
)
MN2 = np.repeat([0.4, 1.0, 5.0, 10.0], [4, 12, 10, 7])


def make_sounding(random, noise=0.02, jump=0.0):
    count = random.integers(2, 6)
    ground = LayeredEarth(
        np.exp(random.uniform(np.log(10), np.log(3000), count)),
        np.exp(random.uniform(np.log(0.7), np.log(30), count - 1)),
    )
    move = random.normal(0, jump, 4)[
        np.unique(MN2, return_inverse=1)[1]
    ]
    rho = ground.response(AB2, MN2)
    rho *= np.exp(random.normal(0, noise, len(AB2)) + move)
    return pd.DataFrame({"ab2": AB2, "mn2": MN2, "resistivity": rho})


def make_profile(random, noise=0.02, slope=0.0):
    """One or two conductive anomalies on a flat ground."""
    station = 10.0 * np.arange(40)
    log = np.log(200) + slope * station
    for _ in range(random.integers(1, 3)):
        away = (station - random.uniform(40, 350)) / 20
        log -= random.uniform(0.4, 1.2) * np.exp(-(away**2) / 2)
    log += random.normal(0, noise, len(station))
    return pd.DataFrame(
        {"station": station, "resistivity": np.exp(log)}
    )


MAKERS = {"sounding": make_sounding, "profile": make_profile}


def run(data, name, **options):
    return wx.DataProcessor([(name, options)]).fit(data)


@pytest.mark.parametrize("kind", MAKERS)
def test_spikes_are_found_and_good_data_stay(kind):
    random = np.random.default_rng(0)
    good = found = wrong = 0
    for _ in range(30):
        data = MAKERS[kind](random)
        good += run(data, "spikes").n_rejected_
        rows = random.choice(len(data), 2, replace=False)
        size = random.uniform(np.log(1.6), np.log(4), 2)
        size *= random.choice([-1, 1], 2)
        data.loc[rows, "resistivity"] *= np.exp(size)
        lost = np.flatnonzero(~run(data, "spikes").table_["use"])
        found += np.isin(rows, lost).sum()
        wrong += (~np.isin(lost, rows)).sum()
    total = 30 * len(data)
    assert good < 0.01 * total and wrong < 0.02 * total
    assert found >= 0.85 * 60


def test_the_lowest_value_of_a_fracture_stays():
    """It is the place to drill."""
    random = np.random.default_rng(0)
    station = 10.0 * np.arange(40)
    for _ in range(60):
        away = station - random.uniform(60, 340)
        shape = np.exp(-((away / random.uniform(12, 40)) ** 2))
        log = 5.7 - random.uniform(0.4, 1.6) * shape
        rho = np.exp(log + random.normal(0, 0.04, 40))
        data = pd.DataFrame({"station": station, "resistivity": rho})
        assert run(data, "spikes").table_["use"][rho.argmin()]


def test_a_jump_of_mn_is_not_a_spike():
    data = make_sounding(np.random.default_rng(1))
    data.loc[data["mn2"] == 1, "resistivity"] *= 1.5
    assert run(data, "spikes").n_rejected_ == 0


def test_spikes_replaced_or_on_one_side():
    random = np.random.default_rng(0)
    data = make_profile(random)
    true = data["resistivity"].copy()
    data.loc[12, "resistivity"] *= 3
    data.loc[30, "resistivity"] /= 3
    work = run(data, "spikes", action="replace")
    assert work.n_rejected_ == 0
    np.testing.assert_allclose(
        work.table_["resistivity"], true, rtol=0.1
    )
    high = run(data, "spikes", side="high").table_["use"]
    assert not high[12] and high[30]
    low = run(data, "spikes", side="low").table_["use"]
    assert low[12] and not low[30]
    # Too few values to say which one is wrong.
    assert run(data[4:7], "spikes").n_rejected_ == 0


@pytest.mark.parametrize("kind", MAKERS)
def test_smooth_lowers_the_noise_only(kind):
    before, after, changes = [], [], []
    for seed in range(20):
        true, noisy = (
            MAKERS[kind](np.random.default_rng(seed), noise)
            for noise in (0, 0.05)
        )
        first, second = (
            np.log(run(one, "smooth").data_["resistivity"])
            for one in (true, noisy)
        )
        goal = np.log(true["resistivity"])
        changes.extend(first - goal)
        before.extend(np.log(noisy["resistivity"]) - goal)
        after.extend(second - goal)
    assert np.std(changes) < 0.01
    assert np.std(after) < 0.9 * np.std(before)


def test_factor():
    data = make_profile(np.random.default_rng(0))
    new = run(data, "factor", factor=0.5).data_
    np.testing.assert_allclose(
        new["resistivity"], data["resistivity"] / 2
    )


def test_segments_are_joined():
    """A flat ground, so that the length of MN changes nothing."""
    data = pd.DataFrame({"ab2": AB2, "mn2": MN2, "resistivity": 100.0})
    data.loc[data["mn2"] == 1, "resistivity"] = 130.0
    data.loc[data["mn2"] == 10, "resistivity"] = 80.0
    for to, value in (("smallest", 100), ("largest", 80)):
        new = run(data, "segments", to=to).data_["resistivity"]
        np.testing.assert_allclose(new, value)
    work = run(data, "segments")
    mean = np.exp(np.log(data["resistivity"]).mean())
    np.testing.assert_allclose(work.data_["resistivity"], mean)
    assert "MN/2 = 10 m by 1.3" in work.history_["note"][0]
    merged = run(data, "segments", merge=True)
    assert list(merged.data_["ab2"]) == sorted(set(AB2))
    # A small jump stays.
    small = data.assign(
        resistivity=np.where(data["mn2"] == 1, 103.0, 100.0)
    )
    same = run(small, "segments").data_["resistivity"]
    np.testing.assert_allclose(same, small["resistivity"])


def test_segments_without_a_common_spacing():
    ab2 = np.array([1.0, 2, 4, 8, 16, 32, 64])
    data = pd.DataFrame(
        {
            "ab2": ab2,
            "mn2": [0.3] * 4 + [4.0] * 3,
            "resistivity": 10 * ab2**0.5,
        }
    )
    data.loc[4:, "resistivity"] *= 2
    work = run(data, "segments", to="smallest")
    np.testing.assert_allclose(
        work.data_["resistivity"], 10 * ab2**0.5
    )
    assert "share no AB/2" in work.history_["note"][0]


def test_a_rejected_value_follows_its_segment():
    data = pd.DataFrame({"ab2": AB2, "mn2": MN2, "resistivity": 100.0})
    data.loc[data["mn2"] == 1, "resistivity"] = 130.0
    work = wx.DataProcessor().fit(data).apply("reject", rows=8)
    work.apply("segments", to="smallest").apply("restore", rows=8)
    np.testing.assert_allclose(work.data_["resistivity"], 100)


def test_one_segment_or_wenner_has_nothing_to_join():
    data = make_sounding(np.random.default_rng(0))
    wenner = data[MN2 == 1].assign(mn2=lambda t: t["ab2"] / 3)
    for one in (data.drop(columns="mn2"), wenner):
        work = run(one, "segments")
        assert "nothing to join" in work.history_["note"][0]


def test_steep():
    random = np.random.default_rng(2)
    good = found = wrong = 0
    for _ in range(40):
        # An insulating rock: the steepest curve that can exist.
        ground = LayeredEarth(
            [random.uniform(50, 200), random.uniform(5, 30), 1e5],
            [2, random.uniform(5, 20)],
        )
        rho = ground.response(AB2, MN2)
        rho *= np.exp(random.normal(0, 0.02, len(AB2)))
        data = pd.DataFrame(
            {"ab2": AB2, "mn2": MN2, "resistivity": rho}
        )
        good += run(data, "steep").n_rejected_
        row = random.integers(5, 32)
        data.loc[row, "resistivity"] *= 2
        lost = np.flatnonzero(~run(data, "steep").table_["use"])
        found += row in lost
        wrong += len(np.setdiff1d(lost, row))
    assert good + wrong < 0.02 * 80 * len(AB2)
    assert found >= 34


def test_range_of_spacings_and_stations():
    random = np.random.default_rng(0)
    sounding, line = make_sounding(random), make_profile(random)
    kept = run(sounding, "spacings", low=3, high=60).data_["ab2"]
    assert kept.min() == 3 and kept.max() == 60
    assert run(line, "stations", low=100, high=200).n_data_ == 11
    inside = run(line, "stations", low=100, high=200, part="inside")
    assert inside.n_rejected_ == 11
    for data, name in ((sounding, "spacings"), (line, "stations")):
        with pytest.raises(ValidationError, match="at least one end"):
            run(data, name)
        with pytest.raises(ValidationError, match="less than"):
            run(data, name, low=50, high=10)


def test_even_spacings():
    ab2 = np.array([1.0, 2, 3, 5, 8, 14, 30, 60, 100])
    data = pd.DataFrame({"ab2": ab2, "resistivity": 10 * ab2**0.5})
    work = wx.DataProcessor().fit(data).apply("reject", rows=3)
    new = work.apply("even_spacings", per_decade=10).data_
    assert len(new) == 21 and "mn2" not in new
    np.testing.assert_allclose(np.diff(np.log10(new["ab2"])), 0.1)
    np.testing.assert_allclose(
        new["resistivity"], 10 * new["ab2"] ** 0.5
    )
    # The rejected value is still there.
    assert work.n_rejected_ == 1
    wx.VerticalSounding(n_layers=2).fit(new)
    with pytest.raises(ValidationError, match="three AB/2"):
        run(data[:2], "even_spacings")


def test_missing_stations_are_filled():
    station = 10.0 * np.arange(12)
    line = pd.DataFrame(
        {
            "station": station,
            "resistivity": np.exp(station / 50),
            "easting": 500 + station,
            "northing": 900.0,
            "current": 0.2,
        }
    )
    work = wx.DataProcessor().fit(line.drop(index=[2, 6, 7, 8]))
    work.apply("missing")
    data = work.data_
    assert list(data["station"]) == [*range(0, 60, 10), 90, 100, 110]
    np.testing.assert_allclose(
        data["resistivity"], np.exp(data["station"] / 50)
    )
    np.testing.assert_allclose(data["easting"], 500 + data["station"])
    # The current is not known where nothing was measured.
    assert list(np.flatnonzero(data["current"].isna())) == [2]
    even = run(line, "even_stations", distance=5).data_
    assert len(even) == 23 and even["current"].isna().all()
    assert "1 larger hole" in work.history_["note"][0]
    # A rejected station is missing too.
    work = wx.DataProcessor().fit(line).apply("reject", rows=4)
    work.apply("missing")
    assert work.n_data_ == 12 and work.n_rejected_ == 1
    # An irregular distance is not a hole.
    line["station"] = station + np.where(station > 50, 5, 0)
    assert run(line, "missing").n_data_ == 12
    with pytest.raises(ValidationError, match="three stations"):
        run(line[:2], "missing")


def test_trend():
    random = np.random.default_rng(3)
    flat = make_profile(random, slope=0)
    tilted = flat.assign(
        resistivity=flat["resistivity"]
        * np.exp(0.004 * flat["station"])
    )
    new = np.log(run(tilted, "trend").data_["resistivity"])
    away = new - np.log(flat["resistivity"])
    assert np.ptp(away) < 0.2 < 1.5 < 0.004 * 390
    assert np.median(new) == pytest.approx(
        np.log(tilted["resistivity"]).median()
    )
    # Noise alone has no trend.
    noise = flat.assign(resistivity=np.exp(random.normal(5, 0.03, 40)))
    assert "nothing changed" in run(noise, "trend").history_["note"][0]
    # A slow wave, with the anomalies on top.
    before, after = [], []
    for _ in range(20):
        data = make_profile(random)
        goal = np.log(data["resistivity"])
        turn = data["station"] / 120 + random.uniform(0, 6)
        data["resistivity"] *= np.exp(0.5 * np.sin(turn))
        new = run(data, "trend", length=200).data_["resistivity"]
        before.append(np.std(np.log(data["resistivity"]) - goal))
        after.append(np.std(np.log(new) - goal))
    assert np.mean(after) < 0.4 * np.mean(before)
    with pytest.raises(ValidationError, match="60 m or more"):
        run(data, "trend", length=20)


def test_even_stations():
    station = np.array([0.0, 9, 21, 30, 40, 80, 90])
    line = pd.DataFrame(
        {"station": station, "resistivity": np.exp(station / 50)}
    )
    data = run(line, "even_stations").data_
    # Nothing is written in the hole from 40 to 80 m.
    assert list(data["station"]) == [0, 10, 20, 30, 40, 80, 90]
    np.testing.assert_allclose(
        data["resistivity"], np.exp(data["station"] / 50), rtol=0.01
    )
    all_of_it = run(line, "even_stations", distance=5, most=9).data_
    assert len(all_of_it) == 19
    with pytest.raises(ValidationError, match="does not suit"):
        run(line, "even_stations", distance=500)


def test_move_stations():
    line = pd.DataFrame(
        {
            "station": [0.0, 10, 30],
            "resistivity": [1.0, 2, 3],
            "easting": [5.0, 6, 7],
            "northing": 0.0,
        }
    )
    data = run(
        line, "move_stations", shift=100, scale=2, reverse=True
    ).data_
    assert list(data["station"]) == [100, 140, 160]
    assert list(data["resistivity"]) == [3, 2, 1]
    assert list(data["easting"]) == [7, 6, 5]


def test_steps_by_kind():
    random = np.random.default_rng(0)
    sounding = wx.DataProcessor().fit(make_sounding(random))
    line = wx.DataProcessor().fit(make_profile(random))
    both = {"spikes", "smooth", "factor"}
    first = {"segments", "steep", "spacings", "even_spacings"}
    second = {
        "stations",
        "missing",
        "trend",
        "even_stations",
        "move_stations",
    }
    assert both | first <= set(sounding.available().index)
    assert both | second <= set(line.available().index)
    assert not second & set(sounding.available().index)
    assert not first & set(line.available().index)
    # A recipe goes from one line to another.
    line.apply("spikes").apply("missing").apply("smooth")
    other = make_profile(random)
    wx.DataProcessor(line.recipe()).fit(other)
