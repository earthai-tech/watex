"""Tables and figures of the statistics, on data that are known."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError
from watex.processing._work import KINDS
from watex.statistics._common import QUANTITIES, compare
from watex.statistics._registry import GROUPS, VIEWS
from watex.survey import Shot, SpreadSpectrumSurvey


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")
    wx.set_plot_style()


def make_line(array="dipole_dipole", *, body=True, n_electrodes=30):
    """A layer of 5 m and a conductive block, with 3 % of noise."""
    plan = wx.make_survey(array, n_electrodes=n_electrodes)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(100.0)
    if body:
        rho = mesh.fill(800.0)
        rho[mesh.box(depth=(0, 5))] = 80
        rho[mesh.box(x=(60, 85), depth=(5, 60))] = 40
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


def make_recordings(noise=0.005):
    """Pole-dipole on 100 ohm.m, with 10 mrad and 6 repeats."""
    rng = np.random.default_rng(0)
    band = 0.5 * np.arange(1, 17)
    shots = []
    for i in range(13):
        a, m = 5.0 * i, 5.0 * np.arange(i + 1, min(i + 9, 15))
        n = m + 5
        factor = 2 * np.pi / (1 / (m - a) - 1 / (n - a))
        slope = (band / 2) ** (-2 / np.pi * 0.01)
        ratio = 100 / factor[:, None] * slope * np.exp(-0.01j)
        size = (len(m), 6, 16)
        dirt = rng.normal(size=size) + 1j * rng.normal(size=size)
        voltage = 0.5 * ratio[:, None] * (1 + noise * dirt)
        current = np.full((6, 16), 0.5 + 0j)
        shots.append(
            Shot(f"S{i}", a, np.inf, m, n, band, current, voltage)
        )
    return SpreadSpectrumSurvey(shots)


@pytest.fixture(scope="module")
def line():
    return make_line()


@pytest.fixture(scope="module")
def full_line(line):
    """The same line with reciprocals and what an instrument writes."""
    rng = np.random.default_rng(0)
    table = line.to_frame().drop(columns="resistivity")
    count = len(table)
    table["phase"] = -10 + rng.normal(0, 0.5, count)
    table["error"] = 0.01 + 0.02 * rng.random(count)
    table["current"] = 100 + 50 * rng.random(count)
    table["voltage"] = table["resistance"] * table["current"]
    table["deviation"] = rng.exponential(1.0, count)
    table["contact"] = rng.lognormal(0.5, 0.6, count)
    table["stack"] = 4.0
    for end in range(80, 280, 20):
        value = 20 * (end - 10.0) ** -0.5 + rng.normal(0, 0.01, count)
        table[f"decay_{end - 20}_{end}"] = value
    start = pd.Timestamp("2026-01-05 08:00")
    table["date"] = start + pd.to_timedelta(
        20.0 * np.arange(count), unit="s"
    )
    turned = table.sample(100, random_state=1)
    turned[["a", "b", "m", "n"]] = turned[
        ["m", "n", "a", "b"]
    ].to_numpy()
    turned["resistance"] *= 1 + rng.normal(0, 0.03, 100)
    return wx.read_ert(pd.concat([table, turned], ignore_index=True))


@pytest.fixture(scope="module")
def spectral():
    plan = wx.make_survey("dipole_dipole", n_electrodes=16)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = wx.SpectralGround2D(mesh, 100, 0.1, 1.0, 0.5)
    return ground.simulate(plan, [0.1, 0.3, 1, 3, 10], random_state=0)


@pytest.fixture(scope="module")
def data(full_line, spectral):
    return {
        "line": full_line,
        "spectral": spectral,
        "recordings": make_recordings(),
        "profile": wx.datasets.load_tankesse(line=2),
        "sounding": wx.datasets.load_boundiali(),
    }


# -- the list -------------------------------------------------------


def test_statistics_follow_the_processing(line):
    work = wx.DataProcessor().fit(line)
    first = wx.DataStatistics().fit(work)
    work.apply("reject", rows=[0, 1])
    second = wx.DataStatistics().fit(work)
    assert first.n_rejected_ == 0 and second.n_rejected_ == 2
    assert second.summary_.loc["resistivity", "count"] == (
        len(line) - 2
    )
    used = work.table_.query("use")["resistivity"]
    assert second.summary_.loc["resistivity", "median"] == (
        pytest.approx(np.median(used))
    )


@pytest.mark.parametrize("language", ["en", "fr"])
@pytest.mark.parametrize("kind", list(KINDS))
def test_every_view_runs(data, kind, language):
    """In both languages: a text without its French is an error."""
    wx.set_plot_style(language=language)
    work = wx.DataProcessor().fit(data[kind])
    work.apply("reject", rows=[1, 4])
    before = work.table_.copy()
    stats = wx.DataStatistics().fit(work)
    for name, one in stats.available().iterrows():
        if one["makes"] == "table":
            if language == "en":
                table = stats.table(name)
                assert name == "outliers" or len(table)
        else:
            axes = stats.plot(name)
            assert len(axes) == VIEWS[name].panels
            assert axes[0].has_data() or axes[0].patches
            axes[0].figure.canvas.draw()
            plt.close("all")
    pd.testing.assert_frame_equal(stats._work.table, before)


def test_each_view_is_for_some_data(data):
    seen = set()
    for one in data.values():
        work = wx.DataProcessor().fit(one)
        seen |= set(wx.DataStatistics().fit(work).available().index)
    assert seen == set(VIEWS)


@pytest.mark.parametrize("kind", list(KINDS))
def test_every_choice_runs_or_says_why(data, kind):
    """A window offers all the choices, so none can break it."""
    stats = wx.DataStatistics().fit(data[kind])
    for name, one in stats.available().iterrows():
        view = VIEWS[name]
        run = stats.table if one["makes"] == "table" else stats.plot
        for option in view.options:
            for choice in option.choices or ():
                try:
                    run(name, **{option.name: choice})
                except ValidationError as error:
                    assert str(error).endswith(".")
                plt.close("all")


@pytest.mark.parametrize("name", list(VIEWS))
def test_every_view_is_described(name):
    one = VIEWS[name]
    assert one.group in GROUPS and one.tip.endswith(".")
    assert len(one.title) < 40
    for option in one.options:
        assert option.default is not None or option.empty
    one.check({})


def test_wrong_names(line):
    stats = wx.DataStatistics().fit(line)
    with pytest.raises(ValidationError, match="summary"):
        stats.table("sumary")
    with pytest.raises(ValidationError, match="no phase"):
        stats.plot("histogram", column="phase")
    with pytest.raises(ValidationError, match="is a figure: use plot"):
        stats.table("histogram")
    with pytest.raises(ValidationError, match="DataProcessor"):
        stats.table("changes")
    with pytest.raises(ValidationError, match="repeats"):
        stats.table("repeats")
    with pytest.raises(ValidationError, match="needs 2 axes"):
        stats.plot("quantiles", axes=plt.figure().subplots())


@pytest.mark.parametrize("count", [1, 2, 4, 7])
def test_few_measurements(count):
    field = pd.DataFrame(
        {
            "station": 10.0 * np.arange(count),
            "resistivity": 100.0 + np.arange(count),
        }
    )
    stats = wx.DataStatistics().fit(field)
    assert stats.score_ == 100
    for name, one in stats.available().iterrows():
        run = stats.table if one["makes"] == "table" else stats.plot
        try:
            run(name)
        except ValidationError as error:
            assert "too few" in str(error) or "or more" in str(error)
        plt.close("all")


def test_all_values_equal():
    plan = wx.make_survey("wenner", n_electrodes=14)
    stats = wx.DataStatistics().fit(
        plan.with_data(resistivity=np.full(len(plan), 100.0))
    )
    assert len(stats.table("outliers")) == 0
    for name, one in stats.available().iterrows():
        run = stats.table if one["makes"] == "table" else stats.plot
        run(name)
        plt.close("all")


# -- values ---------------------------------------------------------


def test_robust_deviation_resists_an_error():
    rng = np.random.default_rng(0)
    values = rng.normal(100, 5, 200)
    values[:4] = 9000
    field = pd.DataFrame(
        {"station": np.arange(200.0), "resistivity": values}
    )
    row = wx.DataStatistics().fit(field).summary_.loc["resistivity"]
    assert row["robust_deviation"] == pytest.approx(5, rel=0.2)
    assert row["deviation"] > 1000


def test_distribution_finds_a_lognormal():
    rng = np.random.default_rng(0)
    for values, closest in (
        (rng.lognormal(5, 0.7, 400), "lognormal"),
        (rng.normal(100, 25, 400).clip(1), "normal"),
    ):
        field = pd.DataFrame(
            {"station": np.arange(400.0), "resistivity": values}
        )
        table = wx.DataStatistics().fit(field).table("distribution")
        assert table.index[table["closest"]].tolist() == [closest]
        assert table.loc[closest, "fit"] > 0.995


def test_one_extreme_value_does_not_make_many_bars():
    values = np.append(np.random.default_rng(0).normal(0, 1, 300), 1e7)
    plan = wx.make_survey("dipole_dipole", n_electrodes=30)
    survey = plan.select(np.arange(301)).with_data(
        resistivity=np.full(301, 100.0), phase=values
    )
    stats = wx.DataStatistics().fit(survey)
    (ax,) = stats.plot("histogram", column="phase")
    assert len(ax.patches) <= 60


def test_groups_hold_every_measurement(data):
    for kind, one in data.items():
        stats = wx.DataStatistics().fit(one)
        by = ["auto", "position"] if kind != "sounding" else ["auto"]
        for name in by:
            table = stats.table("groups", by=name)
            assert table["count"].sum() == stats.n_data_


# -- quality --------------------------------------------------------


@pytest.mark.parametrize("body", [False, True])
@pytest.mark.parametrize(
    "array",
    ["dipole_dipole", "wenner", "schlumberger", "pole_dipole"],
)
def test_good_lines_are_not_suspicious(array, body):
    stats = wx.DataStatistics().fit(make_line(array, body=body))
    found = stats.table("outliers")
    assert len(found) < 0.02 * stats.n_data_
    assert not stats.table("electrodes")["check"].any()
    assert stats.score_ > 90 and not stats.advice_


def test_good_field_curves_are_not_suspicious():
    found = total = 0
    for load, names in (
        (wx.datasets.load_boundiali, ("SE1", "SE2", "SE3", "SE4")),
        (wx.datasets.load_semien, ("SE1", "SE2", "SE3")),
    ):
        for name in names:
            stats = wx.DataStatistics().fit(load(sounding=name))
            found += len(stats.table("outliers"))
            total += stats.n_data_
    assert found < 0.02 * total


@pytest.mark.parametrize(
    "array", ["dipole_dipole", "schlumberger", "pole_dipole"]
)
def test_spikes_are_found(array):
    line = make_line(array)
    rng = np.random.default_rng(1)
    rows = rng.choice(len(line), len(line) // 20, replace=False)
    values = line.data["resistivity"].to_numpy().copy()
    values[rows] *= np.where(rng.random(len(rows)) < 0.5, 2, 0.5)
    stats = wx.DataStatistics().fit(line.with_data(resistivity=values))
    found = set(stats.table("outliers").index)
    assert len(found & set(rows)) > 0.8 * len(rows)
    assert len(found - set(rows)) < 0.02 * len(line)
    assert stats.score_ < wx.DataStatistics().fit(line).score_
    assert any("Suspicious" in one for one in stats.advice_)


def test_outliers_go_to_the_processor(line):
    values = line.data["resistivity"].to_numpy().copy()
    values[[50, 120, 200]] *= 4
    work = wx.DataProcessor().fit(line.with_data(resistivity=values))
    table = wx.DataStatistics().fit(work).table("outliers")
    assert {50, 120, 200} <= set(table.index)
    work.apply("reject", rows=table.index)
    stats = wx.DataStatistics().fit(work)
    after = stats.table("changes").loc["resistivity"]
    assert (
        after.loc["after", "difference_percent"]
        < after.loc["before", "difference_percent"]
    )
    assert after.loc["after", "suspicious"] < 2


def test_negative_values_are_suspicious(line):
    values = line.data["resistivity"].to_numpy().copy()
    values[[10, 60]] *= -1
    stats = wx.DataStatistics().fit(line.with_data(resistivity=values))
    assert {10, 60} <= set(stats.table("outliers").index)
    quality = stats.table("quality")
    assert quality.loc["Negative resistivities", "score"] < 100


def test_a_steep_sounding_is_named():
    ab2 = np.geomspace(1, 100, 13)
    rho = 100 * np.ones(13)
    rho[8:] = 1000
    field = pd.DataFrame({"ab2": ab2, "mn2": 0.3, "resistivity": rho})
    quality = wx.DataStatistics().fit(field).table("quality")
    assert quality.loc["Rises over 45 degrees", "score"] < 100
    # 45 degrees exactly is allowed.
    field["resistivity"] = 10 * ab2
    quality = wx.DataStatistics().fit(field).table("quality")
    assert quality.loc["Rises over 45 degrees", "score"] == 100


def test_score_of_noise_is_poor(line):
    rng = np.random.default_rng(0)
    values = line.data["resistivity"] * rng.lognormal(0, 1, len(line))
    stats = wx.DataStatistics().fit(line.with_data(resistivity=values))
    assert stats.score_ < 60
    total = stats.table("quality").loc["Total"]
    assert total["score"] == pytest.approx(stats.score_, abs=1)
    assert total["found"].startswith("Weak")


def test_reciprocals_and_repeats(full_line):
    stats = wx.DataStatistics().fit(full_line)
    table = stats.table("repeats")
    assert table.index.tolist() == ["reciprocal"]
    assert table.loc["reciprocal", "pairs"] == 100
    # Differences of 3 % have a median of 2 %.
    assert table.loc["reciprocal", "median_percent"] == (
        pytest.approx(2.0, abs=0.6)
    )
    model = stats.table("error_model").loc["reciprocal"]
    assert model["percent"] == pytest.approx(3 / np.sqrt(2), rel=0.35)


def test_error_model_finds_the_floor():
    """0.002 ohm and 2 %, from 400 pairs."""
    rng = np.random.default_rng(0)
    plan = wx.make_survey("dipole_dipole", n_electrodes=35)
    table = plan.to_frame()[["a", "b", "m", "n"]]
    size = 100 / plan.geometric_factor
    parts = []
    for order in (["a", "b", "m", "n"], ["m", "n", "a", "b"]):
        part = table[order].set_axis(["a", "b", "m", "n"], axis=1)
        noise = rng.normal(size=len(size))
        error = 0.002 + 0.02 * np.abs(size)
        parts.append(part.assign(resistance=size + error * noise))
    both = pd.concat(parts, ignore_index=True)
    stats = wx.DataStatistics().fit(wx.ElectricalSurvey(both))
    model = stats.table("error_model").loc["reciprocal"]
    assert model["floor_ohm"] == pytest.approx(0.002, rel=0.3)
    assert model["percent"] == pytest.approx(2, rel=0.35)


def test_exchanged_dipoles_are_the_same_measurement():
    table = pd.DataFrame(
        {
            "a": [0, 10, 0, 30],
            "b": [10, 0, 10, 20],
            "m": [20, 20, 30, 0],
            "n": [30, 30, 20, 10],
            "resistance": [-1.0, 1.0, 1.0, 1.0],
        }
    )
    stats = wx.DataStatistics().fit(wx.ElectricalSurvey(table))
    found = stats.table("repeats")
    assert found["pairs"].to_dict() == {"repeat": 2, "reciprocal": 1}
    assert (found["median_percent"] < 1e-9).all()


def test_limits_keep_their_share(full_line):
    stats = wx.DataStatistics().fit(full_line)
    table = stats.table("limits_kept", column="geometric_factor")
    share = 100 * table["kept"] / stats.n_data_
    assert (share >= table.index).all()
    limit = float(table.loc[90, "limit"])
    work = wx.DataProcessor().fit(full_line)
    work.apply("geometry", most=limit)
    assert work.n_data_ == table.loc[90, "kept"]


def test_a_bad_frequency_stands_out(spectral):
    work = wx.DataProcessor().fit(spectral).work_
    noise = np.random.default_rng(0).normal(0, 8, len(work.table))
    work.spectra["phase"][:, 2] += noise
    table = wx.DataStatistics().fit(work).table("by_frequency")
    assert table["roughness"].idxmax() == 1.0
    assert table["robust_deviation"].idxmax() == 1.0


# -- operation ------------------------------------------------------


@pytest.mark.parametrize(
    "array", ["dipole_dipole", "schlumberger", "pole_dipole"]
)
def test_bad_electrodes_are_found(array):
    line = make_line(array)
    rng = np.random.default_rng(3)
    values = line.data["resistivity"].to_numpy().copy()
    rows = line.data[["a", "b", "m", "n"]].to_numpy()
    for bad in (7, 21):
        some = (rows == bad).any(axis=1)
        values[some] *= rng.lognormal(0, 0.4, some.sum())
    stats = wx.DataStatistics().fit(line.with_data(resistivity=values))
    table = stats.table("electrodes")
    # Their numbers start at 1.
    assert table.index[table["check"]].tolist() == [8, 22]
    assert any("35, 105 m" in one for one in stats.advice_)


def test_sides_of_a_body_are_not_bad_electrodes():
    """The score must not fall after a good correction."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(900)
    rho[mesh.box(depth=(0, 8))] = 130
    rho[mesh.box(x=(165, 190), depth=(2, 18))] = 25
    ground = wx.Ground2D(mesh, rho)
    line = ground.simulate(plan, noise=0.02, random_state=4)
    table = line.to_frame()
    poles = table[["a", "b", "m", "n"]]
    bad = (poles == 120).any(axis=1).to_numpy()
    rng = np.random.default_rng(8)
    table.loc[bad, "resistance"] *= rng.lognormal(0, 0.5, bad.sum())
    table = table.drop(columns="resistivity")
    work = wx.DataProcessor().fit(table)
    before = wx.DataStatistics().fit(work)
    found = before.table("electrodes")
    assert found["x"][found["check"]].tolist() == [120]
    after = wx.DataStatistics().fit(work.apply("bad_electrodes"))
    assert not after.table("electrodes")["check"].any()
    assert after.score_ > before.score_ + 5


def test_holes_are_found():
    plan = wx.make_survey("wenner", n_electrodes=20)
    keep = np.ones(len(plan), dtype=bool)
    keep[[5, 6, 25]] = False
    line = plan.with_data(resistivity=np.full(len(plan), 100.0))
    place = line.pseudo_position()
    stats = wx.DataStatistics().fit(line.select(keep))
    assert stats.table("coverage")["missing"].sum() == 3
    from watex.statistics._operation import find_missing

    holes = find_missing(stats._work).sort_values(["depth", "x"])
    np.testing.assert_allclose(
        holes.to_numpy(), place[~keep].to_numpy(), atol=1e-6
    )
    whole = wx.DataStatistics().fit(line)
    assert whole.table("coverage")["missing"].sum() == 0


@pytest.mark.parametrize(
    "array", ["pole_dipole", "pole_pole", "gradient", "schlumberger"]
)
def test_no_hole_in_a_complete_line(array):
    plan = wx.make_survey(array, n_electrodes=20)
    line = plan.with_data(resistivity=np.full(len(plan), 100.0))
    keep = np.ones(len(plan), dtype=bool)
    stats = wx.DataStatistics().fit(line)
    assert stats.table("coverage")["missing"].sum() == 0
    keep[7] = False
    stats = wx.DataStatistics().fit(line.select(keep))
    assert stats.table("coverage")["missing"].sum() == 1


def test_missing_stations_of_a_profile():
    x = np.delete(10.0 * np.arange(20), [4, 5, 12])
    field = pd.DataFrame({"station": x, "resistivity": 100.0 + x})
    table = wx.DataStatistics().fit(field).table("coverage")
    assert table.loc["Profile", "missing"] == 3
    assert table.loc["Profile", "used_percent"] == pytest.approx(85)


def test_instrument_and_time(full_line):
    stats = wx.DataStatistics().fit(full_line)
    table = stats.table("instrument")
    assert set(table.index) == {
        *("deviation", "contact", "voltage", "current", "stack")
    }
    assert (table["beyond_percent"] < 5).all()
    day = stats.table("progress").loc["2026-01-05"]
    assert day["start"] == "08:00"
    assert day["measurements"] == stats.n_data_


def test_a_weak_instrument_lowers_the_score(full_line):
    table = full_line.to_frame()
    table["contact"] = table["contact"] * 40
    operation = wx.DataProcessor().fit(full_line).table_
    table["date"] = operation["date"]
    table["contact"] = 40 * operation["contact"]
    stats = wx.DataStatistics().fit(
        wx.read_ert(table.drop(columns="resistivity"))
    )
    assert stats.score_ < 60
    assert stats.advice_[0].startswith("Instrument")
    assert "Water them" in stats.advice_[0]


def test_noisy_recordings():
    quiet, loud = (
        wx.DataStatistics()
        .fit(make_recordings(noise))
        .table("recordings")
        for noise in (0.005, 0.05)
    )
    assert (quiet["difference_percent"] < 1).all()
    assert (loud["difference_percent"] > 5).all()
    assert (quiet["current_ma"].round(6) == 500).all()


# -- space and relations --------------------------------------------


def test_variogram_finds_nugget_and_range():
    """Noise of 20 %, and a ground that changes over 60 m."""
    rng = np.random.default_rng(0)
    x = np.arange(0, 4000, 5.0)
    away = np.abs(x[:, None] - x)
    part = np.minimum(away / 60, 1)
    cover = 0.09 * (1 - 1.5 * part + 0.5 * part**3)
    root = np.linalg.cholesky(cover + 1e-9 * np.eye(len(x)))
    ground = root @ rng.normal(size=len(x))
    values = np.exp(5 + ground + rng.normal(0, 0.2, len(x)))
    values[::100] *= 20
    field = pd.DataFrame({"station": x, "resistivity": values})
    stats = wx.DataStatistics().fit(field)
    good = stats.table("variogram", lags=60)["model"]
    assert good.iloc[-1] == pytest.approx(0.13, rel=0.35)
    plain = stats.table("variogram", lags=60, robust=False)
    # The few errors change the usual one much more.
    assert plain["model"].iloc[-1] > 1.4 * good.iloc[-1]


def test_trend_resists_errors():
    rng = np.random.default_rng(0)
    x = 10.0 * np.arange(60)
    values = 100 * 1.1 ** (x / 100) * rng.lognormal(0, 0.05, 60)
    values[[3, 30]] = 5000
    field = pd.DataFrame({"station": x, "resistivity": values})
    row = wx.DataStatistics().fit(field).table("trend").iloc[0]
    assert row["change_for_100_m"] == pytest.approx(10, abs=1.5)
    assert row["low"] < 10 < row["high"]
    assert row["kendall_p"] < 0.01


def test_a_flat_line_has_no_trend(line):
    """The layers change with the depth, not along the line."""
    row = wx.DataStatistics().fit(line).table("trend").iloc[0]
    assert abs(row["change_for_100_m"]) < 15


def test_correlations(full_line):
    table = wx.DataStatistics().fit(full_line).table("correlations")
    assert set(table) <= set(QUANTITIES)
    assert np.allclose(np.diag(table), 1)
    assert table.loc["depth", "geometric_factor"] > 0.7
    # Stacks are always 4, so they are related to nothing.
    assert "stack" not in table


def test_first_component_is_the_ground(spectral):
    work = wx.DataProcessor().fit(spectral).work_
    size = np.random.default_rng(0).lognormal(0, 0.4, len(work.table))
    work.spectra["phase"] *= size[:, None]
    table = wx.DataStatistics().fit(work).table("components")
    assert table["share_percent"].iloc[0] > 90
    assert table["together_percent"].iloc[-1] == pytest.approx(100)
    assert (table.iloc[0, 2:] > 0).all()


def test_the_value_itself_is_not_its_neighbour():
    """Many repeats are at one place, and only one is wrong."""
    line = wx.make_survey("wenner", n_electrodes=8)
    table = line.to_frame()[["a", "b", "m", "n"]].iloc[[0] * 20]
    table["resistivity"] = 100.0
    table.iloc[5, -1] = 300.0
    near = compare(wx.DataProcessor().fit(table).work_)
    assert np.flatnonzero(near.suspects()).tolist() == [5]
