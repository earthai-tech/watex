import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import watex as wx
from watex.exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
)
from watex.geophysics.erp._anomaly import pseudo_fracturing_index
from watex.geophysics.erp._line import make_line

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "watex1.json").read_text(
        encoding="utf8"
    )
)["erp"]


def fit(values, **options):
    return wx.ResistivityProfiling(**options).fit(values)


@pytest.fixture
def line():
    return wx.datasets.load_gbalo(line=3)


@pytest.mark.parametrize("name", ["gbalo", "tankesse"])
def test_watex1_gives_the_old_numbers(name):
    data = getattr(wx.datasets, f"load_{name}")()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # These tables join lines.
        erp = fit(data, method="watex1")
    old = REFERENCE[name]
    assert erp.zone_["resistivity"].tolist() == old["conductive_zone"]
    assert erp.station_ == 10 * int(old["sves"][1:])
    assert (erp.power_, erp.magnitude_) == (
        old["power"],
        old["magnitude"],
    )
    assert erp.shape_ == old["shape"]
    # 0.3.3 wrote "PC" where its paper and its data table write "CP".
    assert erp.type_ == old["type"].replace("PC", "CP")
    assert erp.sfi_ == pytest.approx(old["sfi"], rel=1e-6)


X = np.arange(21) * 10.0
DRAWINGS = {
    "V": np.abs(X - 100) / 60,
    "U": ((X - 100) / 60) ** 2,
    "H": (np.abs(X - 100) - 40) / 10,
    "W": np.interp(X, [40, 80, 100, 120, 160], [1, 0, 0.4, 0, 1]),
    "C": (100 - X) / 30,
    "K": np.interp(X, [60, 80, 100, 120, 130], [1, 0, 0.3, 0.1, 0.2]),
}


@pytest.mark.parametrize("shape", DRAWINGS)
@pytest.mark.parametrize("mirrored", [False, True])
def test_shapes_of_figure_4(shape, mirrored):
    values = 100 + 300 * np.clip(DRAWINGS[shape], 0, 1)
    erp = fit(values[::-1] if mirrored else values)
    assert erp.shape_ == shape
    assert fit(values * 7).shape_ == shape


def test_shape_m_is_a_dip_on_a_high():
    values = [50, 60, 200, 400, 300, 420, 220, 70, 55]
    assert fit(values, station=40).shape_ == "M"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([300, 310, 300, 100, 300, 310, 300], "NC"),
        ([300, 310, 200, 150, 100, 150, 200, 310, 300], "EC"),
        ([130, 131, 120, 110, 100, 110, 120, 131, 130], "CP"),
        ([110, 105, 110, 100, 400, 420, 410, 420], "CB2P"),
    ],
)
def test_types_of_figure_4(values, expected):
    assert fit(values).type_ == expected
    assert fit(values[::-1]).type_ == expected


def test_narrow_depends_on_the_dipole():
    values = [300, 310, 200, 150, 100, 150, 200, 310, 300]
    table = pd.DataFrame({"station": X[:9], "resistivity": values})
    assert fit(table).type_ == "EC"
    assert fit(table, dipole=20).type_ == "NC"


def test_zone_goes_to_the_shoulders():
    values = [200, 210, 300, 250, 180, 100, 150, 220, 260, 190, 200]
    erp = fit(values)
    assert erp.zone_["station"].tolist() == [
        20,
        30,
        40,
        50,
        60,
        70,
        80,
    ]
    assert (erp.power_, erp.magnitude_) == (60, 200)


def test_sfi_of_figure_5():
    x = np.array([0.0, 10, 20, 30])
    symmetrical = pseudo_fracturing_index(
        np.array([200.0, 100, 200]), x[:3]
    )
    assert symmetrical == pytest.approx(np.sqrt(2))
    # Level 200 is met half way between 0 and 10 m: Pa* = 25 of 30 m.
    by_hand = np.hypot(25 / 30, 100 / 200)
    value = pseudo_fracturing_index(
        np.array([300.0, 100, 150, 200]), x
    )
    assert value == pytest.approx(by_hand)
    assert pseudo_fracturing_index(x + 1, x) == 0


def test_sfi_stays_in_its_range():
    random = np.random.default_rng(0)
    for _ in range(300):
        size = random.integers(3, 40)
        erp = fit(random.uniform(10, 900, size))
        assert 0 <= erp.sfi_ <= np.sqrt(2) + 1e-12
        assert erp.zone_["station"].between(0, 10 * size).all()


def test_results_do_not_depend_on_direction_or_unit(line):
    there, back = fit(line), fit(line["resistivity"].to_numpy()[::-1])
    for name in ("power_", "magnitude_", "shape_", "type_", "sfi_"):
        assert getattr(there, name) == pytest.approx(
            getattr(back, name)
        )


def test_constraints(line):
    erp = fit(line, constraints={360: "waste site"})
    assert erp.station_ == 320
    assert "Station 360 is more conductive" in erp.fit_log_[-1]
    assert fit(line, constraints=[360], buffer=40).station_ == 420
    assert fit(line, constraints=[]).station_ == 360
    with pytest.raises(SurveyError, match="no station to drill"):
        fit(line, constraints=[360], buffer=500)


def test_chosen_station(line):
    erp = fit(line, station=420, constraints={410: "waste site"})
    assert (erp.station_, erp.resistivity_) == (420, 93)
    assert "constraint at 410 (waste site)" in erp.fit_log_[-1]
    assert erp.coordinates_ == {"easting": 790250, "northing": 1093101}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"station": 361}, "nearest one is at 360 m"),
        ({"station": "S36"}, "must be a number"),
        ({"constraints": 360}, "list of positions"),
        ({"constraints": ["S36"]}, "numbers only"),
        ({"method": "watex"}, "Did you mean 'watex1'"),
        ({"dipole": 0}, "`dipole` must be a number above 0"),
        ({"buffer": -1}, "`buffer` must be a number, 0 or more"),
    ],
)
def test_wrong_options_explain(line, options, message):
    with pytest.raises(ValidationError, match=message):
        fit(line, **options)


def test_edge_cases():
    with pytest.raises(SurveyError, match="at least 3 stations"):
        fit([100, 90])
    edge = fit([50, 100, 200, 180, 190])
    assert (edge.station_, edge.sfi_) == (0, 0)
    assert "end of the line" in edge.fit_log_[-1]
    flat = fit([100, 100, 100, 100])
    assert (flat.magnitude_, flat.shape_, flat.sfi_) == (0, "C", 0)


def test_behaves_like_scikit_learn(line):
    model = wx.ResistivityProfiling(constraints=[360])
    with pytest.raises(NotFittedError):
        model.plot()
    before = line.copy()
    assert model.fit(line) is model
    pd.testing.assert_frame_equal(line, before)
    assert clone(model).get_params() == model.get_params()
    assert model.to_frame().shape == (1, 7)
    assert "320 m" in str(model.summary())


def test_reads_files(tmp_path, line):
    path = tmp_path / "line.csv"
    line.rename(columns={"resistivity": "mine"}).to_csv(
        path, index=False
    )
    erp = wx.ResistivityProfiling()
    erp.fit(path, columns={"mine": "resistivity"})
    assert erp.station_ == 360


def test_plot(line):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    model = fit(line, constraints=[360])
    ax = model.plot()
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert names[-1] == "No drilling"
    assert "Station" in ax.get_xlabel()
    _, mine = plt.subplots()
    assert model.plot(ax=mine) is mine
    plt.close("all")


def test_can_be_cited():
    assert "erp.anomaly" in wx.show_methods("erp")["name"].tolist()
    assert "Kouadio" in wx.cite("erp.anomaly")


def test_values_of_the_instrument_are_not_a_place():
    """A file of a Syscal has the date and the current."""
    line = wx.datasets.load_gbalo(line=3)
    line["current"] = 120.0
    line["date"] = pd.Timestamp("2026-12-24")
    model = wx.ResistivityProfiling().fit(line)
    assert set(model.coordinates_) == {"easting", "northing"}


# --- interpretation --------------------------------------------------


def test_interpretation_ranks_all_the_anomalies(line):
    model = wx.ResistivityProfiling().fit(line)
    found = model.interpret()
    table = found.anomalies
    # The first one is that of `fit`.
    first = table.loc[1]
    assert first["station"] == model.station_
    for name in ("power", "magnitude", "shape", "type", "sfi"):
        assert first[name] == getattr(model, f"{name}_")
    assert table["resistivity"].is_monotonic_increasing
    assert (table["contrast"] > 1).all()
    assert len(model.interpret(1).anomalies) == 1
    assert "Start with a sounding at 360 m" in str(found)


def test_interpretation_avoids_the_constraints(line):
    model = wx.ResistivityProfiling(constraints=[360]).fit(line)
    found = model.interpret()
    assert not found.anomalies.loc[1, "free"]
    assert "no drilling" in str(found)
    assert "Start with a sounding at 320 m" in str(found)
    everywhere = wx.ResistivityProfiling(
        station=360, constraints=[360], buffer=1000
    ).fit(line)
    assert "not possible on any" in str(everywhere.interpret())


def test_interpretation_finds_a_contact():
    random = np.random.default_rng(0)
    level = np.repeat([100.0, 400.0], [12, 18])
    values = level * np.exp(random.normal(0, 0.05, 30))
    zones = fit(values).interpret().zones
    assert list(zones["stations"]) == [12, 18]
    assert zones["end"].iloc[0] == 115
    assert zones["resistivity"].to_numpy() == pytest.approx(
        [100, 400], rel=0.05
    )


def test_interpretation_of_a_uniform_line():
    random = np.random.default_rng(3)
    found = fit(100 * np.exp(random.normal(0, 0.03, 30))).interpret()
    assert found.anomalies.empty
    assert len(found.zones) == 1
    assert "No conductive anomaly" in str(found)
    assert fit([100.0] * 5).interpret().anomalies.empty
    found.plot()


def test_plot_interpretation(line):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    model = wx.ResistivityProfiling(constraints=[360]).fit(line)
    ax = model.interpret().plot(axis_color="navy")
    numbers = [t.get_text() for t in ax.texts]
    assert numbers == ["1", "2", "3"]
    plt.close("all")


def test_smooth_line_adds_no_anomaly():
    station = np.arange(8) * 10.0
    values = np.array([200, 210, 60, 220, 215, 230, 90, 240.0])
    x, y = make_line(station, values, True)
    assert y[np.isin(x, station)] == pytest.approx(values)
    inside = np.interp(x, station, np.arange(8)).astype(int).clip(0, 6)
    pairs = np.stack([values[inside], values[inside + 1]])
    assert (y >= pairs.min(axis=0) - 1e-9).all()
    assert (y <= pairs.max(axis=0) + 1e-9).all()
    _, mean = make_line(station, values, 3)
    assert mean.min() > values.min() and mean.max() < values.max()
    _, flat = make_line(station, np.full(8, 50.0), 5)
    assert flat == pytest.approx(50)


def test_look_of_the_line(line):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    model = wx.ResistivityProfiling().fit(line)
    for drawn in (model, model.interpret()):
        ax = drawn.plot(
            smooth=5, line_color="darkgreen", line_style="dashed"
        )
        lines = {one.get_label(): one for one in ax.lines}
        curve = lines["Smooth line, 5 stations"]
        assert (curve.get_color(), curve.get_linestyle()) == (
            "darkgreen",
            "--",
        )
        points = lines["Apparent resistivity"]
        assert points.get_linestyle() == "None"
        assert points.get_ydata() == pytest.approx(
            model.data_["resistivity"]
        )
        with pytest.raises(ValidationError, match="odd number"):
            drawn.plot(smooth=4)
        with pytest.raises(ValidationError, match="`line_color`"):
            drawn.plot(line_color="bleu")
        with pytest.raises(ValidationError, match="`line_style`"):
            drawn.plot(line_style="dashes")
        with pytest.raises(ValidationError, match="`smooth`"):
            drawn.plot(smooth=1)
    plt.close("all")


def test_profiles_never_take_the_grid_of_the_soundings(line):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    model = wx.ResistivityProfiling().fit(line)
    with wx.option_context(curve_grid="paper"):
        for ax in (model.plot(), model.interpret().plot()):
            ax.figure.canvas.draw()
            assert ax.get_yscale() == "linear"
            grid = ax.yaxis.get_major_ticks()[0].gridline
            assert grid.get_color() == "#d6dbe8"
            assert not ax.spines["top"].get_visible()
    plt.close("all")
