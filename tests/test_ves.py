import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from sklearn.base import clone

import watex as wx
from watex.exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from watex.forward import LayeredEarth
from watex.geophysics.ves._ohmic import ohmic_area

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "watex1.json").read_text(
        encoding="utf8"
    )
)["ohmic_area"]
AB2 = np.geomspace(1.5, 200, 22)


def table(resistivity, thickness, noise=0.0, seed=0, **more):
    values = LayeredEarth(resistivity, thickness).response(
        AB2, more.get("mn2")
    )
    random = np.random.default_rng(seed)
    values = values * np.exp(random.normal(0, noise, AB2.size))
    return pd.DataFrame({"ab2": AB2, "resistivity": values, **more})


def images(first, second, thickness, spacing, mn2):
    """Two layers, from the series of image sources."""
    n = np.arange(1, 100_000)
    k = ((second - first) / (second + first)) ** n

    def potential(r):
        far = np.sqrt(r**2 + (2 * n * thickness) ** 2)
        return 1 / r + 2 * np.sum(k / far)

    near, far = spacing - mn2, spacing + mn2
    return (
        first
        * (potential(near) - potential(far))
        / (1 / near - 1 / far)
    )


# --- forward ---------------------------------------------------------


@pytest.mark.parametrize("second", [5, 2000])
@pytest.mark.parametrize("part", [0.01, 1 / 3, 0.5])
def test_forward_equals_the_image_series(second, part):
    ab2 = np.geomspace(1, 300, 12)
    expected = [images(100, second, 5, s, part * s) for s in ab2]
    ground = LayeredEarth([100, second], [5])
    assert ground.response(ab2, part * ab2) == pytest.approx(
        expected, rel=1e-3
    )
    if part == 0.01:
        assert ground.response(ab2) == pytest.approx(
            expected, rel=1e-3
        )


def test_forward_limits():
    assert LayeredEarth([70]).response(AB2) == pytest.approx(70)
    same = LayeredEarth([70, 70, 70], [2, 9]).response(AB2)
    assert same == pytest.approx(70)
    extreme = LayeredEarth([1e6, 1e-3, 1e6], [1, 1]).response(AB2)
    assert (extreme > 0).all()


def test_forward_checks_the_layers():
    with pytest.raises(ValidationError, match="3 layers need 2"):
        LayeredEarth([1, 2, 3], [4])
    with pytest.raises(ValidationError, match="smaller than"):
        LayeredEarth([1]).response([10], [10])


# --- inversion -------------------------------------------------------


@pytest.mark.parametrize(
    ("resistivity", "thickness"),
    [
        ([100, 20, 500], [2, 15]),
        ([50, 400, 30], [3, 20]),
        ([200, 40], [6]),
        ([80], []),
    ],
)
def test_finds_a_known_ground(resistivity, thickness):
    ves = wx.VerticalSounding(n_layers=len(resistivity), error=0.01)
    ves.fit(table(resistivity, thickness))
    assert ves.resistivity_ == pytest.approx(resistivity, rel=0.02)
    assert ves.thickness_ == pytest.approx(thickness, rel=0.02)
    assert ves.depth_ == pytest.approx(np.cumsum(thickness), rel=0.02)
    assert ves.misfit_ < 0.2
    assert ves.converged_


def test_intervals_hold_the_true_ground():
    inside = []
    for seed in range(40):
        random = np.random.default_rng(seed)
        resistivity = np.exp(random.uniform(np.log(10), 7.6, 3))
        thickness = [random.uniform(1, 5), random.uniform(5, 40)]
        ves = wx.VerticalSounding(error=0.03).fit(
            table(resistivity, thickness, noise=0.03, seed=seed)
        )
        layers = ves.layers_
        for name, true in (
            ("resistivity", resistivity),
            ("thickness", [*thickness, np.nan]),
        ):
            low, high = layers[f"{name}_low"], layers[f"{name}_high"]
            known = low.notna()
            inside += list(((low <= true) & (true <= high))[known])
    assert 0.88 < np.mean(inside) <= 1


def test_wenner():
    ground = [100, 20, 500], [2, 15]
    data = table(*ground, mn2=AB2 / 3)
    for frame in (data, data.drop(columns="mn2")):
        ves = wx.VerticalSounding(array="wenner", error=0.01)
        ves.fit(frame)
        assert ves.resistivity_ == pytest.approx(ground[0], rel=0.02)
        assert ves.segments_ == {}


def test_joins_segments():
    data = table([100, 20, 500], [2, 15], mn2=np.full(22, 0.4))
    low, high = data.iloc[:13], data.iloc[11:].assign(mn2=5.0)
    high["resistivity"] = LayeredEarth(
        [100, 20, 500], [2, 15]
    ).response(high["ab2"], high["mn2"])
    high["resistivity"] *= 1.2
    ves = wx.VerticalSounding().fit(pd.concat([low, high]))
    assert ves.segments_[5.0] / ves.segments_[0.4] == pytest.approx(
        1.2, rel=0.02
    )
    assert ves.misfit_ < 1
    assert ves.thickness_ == pytest.approx([2, 15], rel=0.1)


def test_says_what_is_not_known():
    # A thin resistive layer: only its product is known.
    ves = wx.VerticalSounding(error=0.03).fit(
        table([50, 1000, 50], [5, 4], noise=0.01)
    )
    note = " ".join(ves.fit_log_)
    assert "resistivity x thickness = 4.0" in note
    thick = ves.layers_.loc[2]
    assert thick["thickness_high"] / thick["thickness_low"] > 4
    few = wx.VerticalSounding(n_layers=2).fit(
        table([100, 5, 900], [2, 15])
    )
    assert "Try n_layers=3" in " ".join(few.fit_log_)


def test_initial_model():
    data = table([100, 20, 500], [2, 15])
    ves = wx.VerticalSounding(initial_model=([80, 30, 300], [3, 10]))
    assert ves.fit(data).thickness_ == pytest.approx([2, 15], rel=0.1)
    with pytest.raises(ValidationError, match="has 2 layers"):
        ves.set_params(initial_model=([80, 30], [3])).fit(data)
    with pytest.raises(ValidationError, match="two lists"):
        ves.set_params(initial_model=[80, 30, 300]).fit(data)


def test_warns_when_not_converged():
    with pytest.warns(ConvergenceWarning, match="Increase `max_iter`"):
        ves = wx.VerticalSounding(max_iter=1).fit(
            wx.datasets.load_semien()
        )
    assert not ves.converged_


# --- ohmic area ------------------------------------------------------


@pytest.mark.parametrize("name", REFERENCE)
def test_watex1_gives_the_old_areas(name):
    kind = ["ves"] if name == "gbalo" else []
    for sounding, areas in REFERENCE[name].items():
        data = getattr(wx.datasets, f"load_{name}")(
            *kind, sounding=sounding
        )
        for depth, area in areas.items():
            ves = wx.VerticalSounding(
                n_layers=1,
                search_depth=float(depth),
                area_method="watex1",
            ).fit(data)
            assert ves.ohmic_area_ == pytest.approx(area, rel=1e-6)


def test_ohmic_area_by_hand():
    ab2 = np.array([10.0, 40.0, 160.0])
    # A flat curve: the area under rho = l, less a rectangle.
    area, ratio = ohmic_area(ab2, np.full(3, 10.0), 10)
    line = (160**2 - 10**2) / 2
    assert area == pytest.approx(line - 10 * 150)
    assert ratio == pytest.approx(area / line)
    # Fresh rock follows the line.
    assert ohmic_area(ab2, 3 * ab2, 10) == pytest.approx(
        (0, 0), abs=1e-3
    )


def test_ohmic_area_equals_a_numerical_integral():
    random = np.random.default_rng(1)
    for _ in range(30):
        curve = np.exp(random.uniform(2, 7, AB2.size))
        x = np.geomspace(20, AB2[-1], 200_001)
        y = np.exp(np.interp(np.log(x), np.log(AB2), np.log(curve)))
        gap = np.maximum(y[0] * x / 20 - y, 0)
        expected = np.sum((gap[1:] + gap[:-1]) / 2 * np.diff(x))
        area, ratio = ohmic_area(AB2, curve, 20)
        assert area == pytest.approx(expected, rel=1e-5, abs=1e-3)
        assert 0 <= ratio < 1
        assert ohmic_area(AB2, 9 * curve, 20)[1] == pytest.approx(
            ratio
        )


def test_no_ohmic_area_when_the_sounding_is_short():
    ves = wx.VerticalSounding(search_depth=500).fit(
        table([100, 20, 500], [2, 15])
    )
    assert np.isnan(ves.ohmic_area_)
    assert "from 1.5 to 200 m" in ves.fit_log_[-1]


# --- estimator -------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"n_layers": 0}, "whole number from 1"),
        ({"n_layers": 3.0}, "whole number from 1"),
        ({"error": 5}, "5 percent is 0.05"),
        ({"error": 0}, "between 0 and 1"),
        ({"search_depth": "45m"}, "number above 0"),
        ({"array": "schlumberge"}, "Did you mean 'schlumberger'"),
        ({"area_method": "old"}, "must be one of"),
    ],
)
def test_wrong_options_explain(options, message):
    with pytest.raises(ValidationError, match=message):
        wx.VerticalSounding(**options).fit(wx.datasets.load_semien())


def test_needs_enough_spacings():
    short = pd.DataFrame({"ab2": [1, 2, 3], "resistivity": [9, 8, 7]})
    with pytest.raises(SurveyError, match="at least 5"):
        wx.VerticalSounding().fit(short)
    assert wx.VerticalSounding(n_layers=2).fit(short).misfit_ < 5


def test_behaves_like_scikit_learn(tmp_path):
    data = wx.datasets.load_boundiali()
    path = tmp_path / "all.csv"
    data.rename(columns={"resistivity": "SE7"}).assign(SE8=9.0).to_csv(
        path, index=False
    )
    ves = wx.VerticalSounding(search_depth=30)
    assert ves.fit(path, sounding="SE7") is ves
    assert clone(ves).get_params() == ves.get_params()
    assert ves.predict(data["ab2"]).shape == data["ab2"].shape
    row = ves.to_frame()
    assert {"resistivity_3", "thickness_2", "ohmic_ratio"} <= set(row)
    assert "95% interval" in str(ves.summary())


def test_plot():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    ves = wx.VerticalSounding().fit(wx.datasets.load_semien())
    ax = ves.plot()
    assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log")
    assert ves.plot(xscale="linear").get_xscale() == "linear"
    with pytest.raises(ValidationError, match="`xscale`"):
        ves.plot(xscale="logs")
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert {"Measured", "Ohmic area"} <= set(names)
    assert any(name.startswith("Layers") for name in names)
    plt.close("all")


@pytest.mark.parametrize(
    ("values", "limits"),
    [
        ([35, 936], (10, 1000)),
        ([95, 1100], (50, 2000)),
        ([40, 90], (10, 100)),
        ([3, 4000], (1, 10_000)),
    ],
)
def test_resistivity_axis_fits_the_values(values, limits):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    from watex.plotting import fit_log_axis

    _, ax = plt.subplots()
    fit_log_axis(ax.yaxis, values)
    assert ax.get_ylim() == pytest.approx(limits)
    ax.figure.canvas.draw()
    names = {t.get_text() for t in ax.get_yticklabels(minor=True)}
    assert ("20" in names) == (limits[1] / limits[0] <= 1000)
    plt.close("all")


# --- other models ----------------------------------------------------


@pytest.mark.parametrize(
    ("resistivity", "thickness"),
    [
        ([80], []),
        ([200, 40], [6]),
        ([100, 20, 500], [2, 15]),
        # Two layers hardly help here, but three do.
        ([100, 900, 100], [3, 12]),
    ],
)
def test_auto_finds_the_number_of_layers(resistivity, thickness):
    data = table(resistivity, thickness, noise=0.03, seed=2)
    ves = wx.VerticalSounding(n_layers="auto", error=0.03).fit(data)
    assert len(ves.resistivity_) == len(resistivity)
    assert ves.choice_["chosen"].idxmax() == len(resistivity)
    assert "explain the data" in " ".join(ves.fit_log_)
    assert len(ves.predict([10, 20])) == 2


def test_auto_follows_the_number_of_readings():
    short = pd.DataFrame({"ab2": [1, 2, 3], "resistivity": [9, 8, 7]})
    ves = wx.VerticalSounding(n_layers="auto").fit(short)
    assert ves.choice_.index.max() <= 2
    with pytest.raises(ValidationError, match="instead of 'auto'"):
        ves.set_params(fixed={"thickness_1": 2}).fit(short)


def test_robust_resists_spikes():
    truth = [100, 20, 500], [2, 15]
    data = table(*truth, noise=0.02, seed=1)
    data.loc[12, "resistivity"] *= 3
    usual = wx.VerticalSounding(error=0.03).fit(data)
    ves = wx.VerticalSounding(error=0.03, robust=True).fit(data)
    assert ves.thickness_ == pytest.approx(truth[1], rel=0.12)
    assert usual.thickness_ != pytest.approx(truth[1], rel=0.12)
    assert np.flatnonzero(ves.weights_ < 0.5).tolist() == [12]
    assert ves.misfit_ < 4
    assert "far from the model" in " ".join(ves.fit_log_)
    # The spike is not in the curve of the ohmic area either.
    assert len(ves._curve) == len(data) - 1


def test_robust_changes_nothing_on_clean_data():
    data = table([100, 20, 500], [2, 15], noise=0.02)
    usual = wx.VerticalSounding().fit(data)
    ves = wx.VerticalSounding(robust=True).fit(data)
    assert ves.weights_.min() == 1
    assert ves.thickness_ == pytest.approx(usual.thickness_, rel=1e-3)


def test_fixed_layers_stay():
    data = table([100, 20, 500], [2, 15], noise=0.02)
    fixed = {"thickness_2": 12, "resistivity_1": 110}
    ves = wx.VerticalSounding(fixed=fixed).fit(data)
    assert ves.thickness_[1] == pytest.approx(12, rel=0.01)
    assert ves.resistivity_[0] == pytest.approx(110, rel=0.01)
    models = ves.equivalents()
    assert models["thickness_2"].to_numpy() == pytest.approx(
        12, rel=0.02
    )
    for wrong, message in (
        ({"thickness_3": 5}, "no parameter 'thickness_3'"),
        ({"thickness_1": -5}, "above 0"),
        ({"thickness_1": "2 m"}, "above 0"),
    ):
        with pytest.raises(ValidationError, match=message):
            ves.set_params(fixed=wrong).fit(data)


def test_equivalent_models_fit_as_well():
    # Only resistivity x thickness of the thin layer is known.
    ves = wx.VerticalSounding(error=0.03).fit(
        table([50, 1000, 50], [5, 4], noise=0.02)
    )
    models = ves.equivalents(20)
    assert len(models) == 20
    assert models["misfit"].max() <= max(
        1.2 * ves.misfit_, ves.misfit_ + 0.5
    )
    product = models["resistivity_2"] * models["thickness_2"]

    def spread(values):
        return np.log(values).std()

    assert spread(product) < 0.5 * spread(models["thickness_2"])
    pd.testing.assert_frame_equal(models, ves.equivalents(20))


@pytest.mark.parametrize("array", ["schlumberger", "wenner"])
def test_smooth_model(array):
    more = {"mn2": AB2 / 3} if array == "wenner" else {}
    data = table([100, 20, 500], [2, 15], noise=0.02, **more)
    ves = wx.VerticalSounding(error=0.03, array=array)
    smooth = ves.fit(data[["ab2", "resistivity"]]).smooth()
    assert len(smooth) == 25
    assert smooth.attrs["misfit"] < 4
    # Low in the middle, high at the bottom.
    rho = smooth.set_index("top")["resistivity"]
    assert rho.loc[5:10].max() < 35
    assert rho.iloc[-1] > 100


# --- interpretation --------------------------------------------------


def test_interpretation_of_a_hard_rock():
    ves = wx.VerticalSounding(error=0.03).fit(
        table([300, 100, 3000], [2, 20], noise=0.01)
    )
    found = ves.interpret()
    assert found.curve_type == "type H"
    grounds = list(found.layers["ground"])
    assert grounds[:2] == ["Soil", "Sand and clay"]
    assert "rock" in grounds[2].lower()
    low, high = found.rock_interval
    assert low < 22 < high and low < found.rock_depth < high
    assert found.conductance == pytest.approx(0.207, rel=0.1)
    assert found.protection == "moderate"
    assert "The rock starts at" in str(found)


def test_interpretation_follows_the_limits_of_the_paper():
    from watex.geophysics.ves._reading import ROCK, WEATHERED, _name

    for classes, value, name in (
        (WEATHERED, 49, "Clay"),
        (WEATHERED, 100, "Sand and clay"),
        (WEATHERED, 200, "Sand and gravel"),
        (WEATHERED, 401, "Hardpan or dry ground"),
        (ROCK, 599, "Fractured rock"),
        (ROCK, 700, "Slightly weathered rock"),
        (ROCK, 1900, "Fresh rock"),
    ):
        assert _name(classes, value, value, value)[0] == name
    # The interval reaches the next one, so it is named too.
    assert _name(ROCK, 550, 400, 900)[2] == "Slightly weathered rock"


@pytest.mark.parametrize(
    ("resistivity", "letters"),
    [
        ([1], "one layer"),
        ([1, 2], "rising curve"),
        ([1, 2, 1], "type K"),
        ([1, 2, 3], "type A"),
        ([3, 2, 1], "type Q"),
        ([5, 2, 4, 1], "type HK"),
    ],
)
def test_curve_types(resistivity, letters):
    from watex.geophysics.ves._reading import curve_type

    assert curve_type(np.array(resistivity)) == letters


def test_interpretation_without_a_rock_and_with_own_ranges():
    ves = wx.VerticalSounding(error=0.03).fit(
        table([50, 400, 30], [3, 20])
    )
    found = ves.interpret()
    assert np.isnan(found.rock_depth)
    assert "did not reach" in str(found)
    own = ves.interpret({"clay": (5, 60), "sand": (100, 1000)})
    assert list(own.layers["ground"]) == ["clay", "sand", "clay"]
    assert set(own.layers["prospect"]) == {""}
    only = ves.interpret({"clay": (5, 60)})
    assert only.layers["ground"][2] == "Not in your table"
    for wrong in ("sand", {}, {"clay": (50, 5)}, {"clay": 5}):
        with pytest.raises(ValidationError, match="`geology`"):
            ves.interpret(wrong)
    one = wx.VerticalSounding(n_layers=1).fit(table([80], []))
    assert one.interpret().curve_type == "one layer"
    assert "1 layer" in one.plot().get_title("left")


def test_views():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    ves = wx.VerticalSounding().fit(wx.datasets.load_semien())
    kinds = ["curve", "model", "smooth", "ground", "conductance"]
    assert len(ves.plot(kind=kinds).axes) == 5
    assert len(ves.plot(kind="all").axes) == 3
    assert len(ves.interpret().plot().axes) == 3
    assert ves.plot(kind="model").yaxis_inverted()
    _, two = plt.subplots(1, 2)
    ves.plot(two, kind=["curve", "ground"])
    with pytest.raises(ValidationError, match="1 view"):
        ves.plot(two)
    with pytest.raises(ValidationError, match="Did you mean"):
        ves.plot(kind="modl")
    plt.close("all")


def test_layers_do_not_look_like_the_grid():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    ves = wx.VerticalSounding().fit(wx.datasets.load_semien())

    def color(**options):
        ax = ves.plot(xscale="linear", **options)
        handles, names = ax.get_legend_handles_labels()
        return handles[names.index("Layers")].get_edgecolor()

    purple = to_rgba("#8e1b8e")
    assert color() != purple
    assert color(grid="paper") == purple
    with wx.option_context(curve_grid="paper"):
        assert color() == purple
    own = {"style": "none", "layers": "navy"}
    assert color(grid=own) == to_rgba("navy")
    plt.close("all")


def test_only_the_curve_takes_the_grid():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    ves = wx.VerticalSounding().fit(wx.datasets.load_semien())
    kinds = ["curve", "model", "smooth", "conductance", "ground"]
    figure = ves.plot(kind=kinds, grid="paper")
    figure.canvas.draw()
    seen = [
        [
            axis.get_minor_ticks()[0].gridline.get_visible()
            for axis in (ax.xaxis, ax.yaxis)
            if axis.get_minor_ticks()
        ]
        for ax in figure.axes
    ]
    assert all(seen[0])
    assert not any(any(one) for one in seen[1:])
    with pytest.raises(ValidationError, match="Did you mean"):
        ves.plot(kind="model", grid="papr")
    plt.close("all")


def test_plot_several_soundings():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    data = wx.datasets.load_semien()
    ves = wx.VerticalSounding().fit(data)
    ax = wx.plot_soundings({"fitted": ves, "table": data})
    assert len(ax.lines) == 3
    texts = ax.get_legend().get_texts()
    assert [t.get_text() for t in texts] == ["fitted", "table"]
    with pytest.raises(ValidationError, match="empty"):
        wx.plot_soundings({})
    plt.close("all")
