"""Pipelines from field files to a model, and plug-ins."""

import sys
import warnings
from functools import partial

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

import watex as wx
from watex.base import BaseSurveyModel
from watex.exceptions import (
    DependencyError,
    NotFittedError,
    SurveyError,
    ValidationError,
    WatexWarning,
)
from watex.pipeline import _plugins

matplotlib.use("Agg")


class MeanProfile(BaseSurveyModel):
    """Mean resistivity of a line."""

    _kind = "Mean profile"
    _results = {"mean_rho": "ohm.m"}
    _reader = staticmethod(wx.read_erp)

    def __init__(self, *, factor=1.0):
        self.factor = factor

    def fit(self, data, *, columns=None, sheet=None):
        """Compute the mean."""
        frame = wx.read_erp(data, columns=columns, sheet=sheet)
        self.mean_rho_ = self.factor * frame["resistivity"].mean()
        return self._finish(frame.attrs["log"])


class Scale:
    """Multiply the resistivity."""

    def transform(self, data):
        return data.assign(resistivity=data["resistivity"] * 2)


def double(data):
    """Multiply the resistivity by 2."""
    data["resistivity"] *= 2
    return data


@pytest.fixture
def line():
    return wx.datasets.load_gbalo(line=3)


@pytest.fixture(autouse=True)
def session(monkeypatch):
    monkeypatch.setattr(_plugins, "_session", {})


@pytest.fixture
def sites():
    """Make 24 sites whose flow depends on the anomaly."""
    rng = np.random.default_rng(0)
    rows, flow = {}, []
    for i in range(24):
        frame = wx.datasets.load_gbalo(line=i % 3 + 1)
        frame["resistivity"] *= np.exp(rng.normal(0, 0.2, len(frame)))
        frame["easting"] += 500 * i
        rows[f"S{i}"] = {"erp": frame}
        flow.append(wx.ResistivityProfiling().fit(frame).power_ / 20)
    return pd.DataFrame.from_dict(rows, orient="index"), flow


# One survey


def test_same_as_the_separate_steps(line):
    pipeline = wx.SurveyPipeline([double, "erp"]).fit(line)
    alone = wx.ResistivityProfiling().fit(double(line.copy()))
    pd.testing.assert_frame_equal(
        pipeline.to_frame(), alone.to_frame()
    )
    assert pipeline.magnitude_ == alone.magnitude_
    assert pipeline.coordinates_ == alone.coordinates_
    assert "Step 'double' was applied" in str(pipeline.summary())
    assert pipeline.plot() is not None
    matplotlib.pyplot.close("all")


def test_your_data_and_objects_do_not_change(line):
    before = line.copy()
    erp = wx.ResistivityProfiling()
    wx.SurveyPipeline([double, erp]).fit(line)
    pd.testing.assert_frame_equal(line, before)
    assert not hasattr(erp, "fit_log_")


def test_file_is_read_before_the_steps(tmp_path, line):
    path = tmp_path / "line.csv"
    line.rename(columns={"resistivity": "R", "station": "pk"}).to_csv(
        path, index=False
    )
    pipeline = wx.SurveyPipeline([lambda d: d[1:], "erp"])
    pipeline.fit(path, columns={"R": "resistivity"})
    log = pipeline.fit_log_
    assert "'pk' was read as 'station'" in log[0]
    n = len(line)
    assert f"from {n} to {n - 1} rows" in log[1]


def test_your_reader(tmp_path, line):
    path = tmp_path / "line.odd"
    line.to_pickle(path)
    pipeline = wx.SurveyPipeline(["erp"], reader=pd.read_pickle)
    expected = wx.ResistivityProfiling().fit(line).station_
    assert pipeline.fit(path).station_ == expected
    raw = wx.SurveyPipeline([pd.read_pickle, "erp"], reader=None)
    assert raw.fit(path).station_ == expected
    with pytest.raises(ValidationError, match="returned nothing"):
        wx.SurveyPipeline(["erp"], reader=lambda p: None).fit(path)
    with pytest.raises(ValidationError, match="`reader` must be"):
        wx.SurveyPipeline(["erp"], reader="csv").fit(path)


def test_options_go_to_the_reader_or_the_method():
    time = np.geomspace(1, 600, 20)
    table = pd.DataFrame({"time": time, "level": 12 + np.log(time)})
    options = {"pumping_rate": 6, "static_level": 10}
    alone = wx.PumpingTest().fit(table, **options)
    pipeline = wx.SurveyPipeline([lambda d: d, "pumping"])
    pipeline.fit(table, **options)
    assert pipeline.transmissivity_ == alone.transmissivity_
    # The functions of the method are there too.
    np.testing.assert_allclose(
        pipeline.predict([5, 50]), alone.predict([5, 50])
    )


def test_options_of_the_steps(line):
    erp = wx.ResistivityProfiling()
    pipeline = wx.SurveyPipeline([Scale(), ("best", erp)])
    pipeline.set_params(best__constraints=[360])
    assert pipeline.get_params()["best__constraints"] == [360]
    assert erp.constraints is None
    assert pipeline.fit(line).station_ == 320
    other = clone(pipeline)
    assert not hasattr(other, "method_")
    assert other.fit(line).station_ == 320
    pipeline.set_params(scale=double, best="ves")
    assert dict(pipeline.steps) == {"scale": double, "best": "ves"}
    with pytest.raises(ValidationError, match="no option 'ves'"):
        pipeline.set_params(ves__n_layers=2)
    with pytest.raises(ValidationError, match="is a function"):
        pipeline.set_params(scale__factor=2)


def test_names_of_the_steps():
    cut = partial(double)
    steps = wx.SurveyPipeline([double, cut, Scale(), "erp"])._parts()
    assert list(steps) == ["double", "double_2", "scale", "erp"]


def test_before_fit():
    pipeline = wx.SurveyPipeline(["erp"])
    with pytest.raises(NotFittedError, match="after `fit`"):
        pipeline.station_  # noqa: B018
    with pytest.raises(NotFittedError):
        pipeline.summary()
    with pytest.raises(AttributeError, match="after `fit`"):
        pipeline.plot  # noqa: B018


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ([], "is empty"),
        ("erp", "must be a list"),
        ([double], "is not a method"),
        (["erp", "ves"], "must be the last step"),
        (["pumpin"], "Did you mean 'pumping'"),
        ([3, "erp"], "is not a step"),
        ([lambda d: None, "erp"], "returned nothing"),
        ([("a", double), ("a", double), "erp"], "Two steps"),
        ([("a__b", double), "erp"], "cannot be the name"),
        ([("a", double, 1), "erp"], "is a pair"),
    ],
)
def test_wrong_steps(steps, message, line):
    with pytest.raises(ValidationError, match=message):
        wx.SurveyPipeline(steps).fit(line)


def test_section_with_several_steps():
    survey = wx.make_survey("wenner", n_electrodes=16, spacing=5)
    mesh = wx.Mesh2D.from_survey(survey)
    data = wx.Ground2D(mesh, mesh.fill(100)).simulate(survey)
    seen = []

    def look(section):
        seen.append(type(section).__name__)
        return section

    ert = wx.SurveyPipeline([look, "ert"]).fit(data)
    assert seen == ["ElectricalSurvey"]
    assert ert.misfit_ < 5
    with pytest.raises(ValidationError, match="gives no feature"):
        wx.collect_features({"S1": ert})


# Many sites


def test_from_files_to_a_model(sites):
    X, flow = sites
    model = make_pipeline(
        wx.SurveyFeatures(),
        wx.GroundwaterRegressor("ridge", features=["power"]),
    )
    model.fit(X, flow)
    table = wx.collect_features(
        {
            s: wx.ResistivityProfiling().fit(d)
            for s, d in X["erp"].items()
        }
    )
    alone = wx.GroundwaterRegressor("ridge", features=["power"])
    np.testing.assert_allclose(
        model.predict(X), alone.fit(table, flow).predict(table)
    )
    assert cross_val_score(model, X, flow, cv=3).min() > 0.9


def test_measure_only_once(sites, monkeypatch):
    X, flow = sites
    features = wx.SurveyFeatures()
    measured = features.measure(X)
    assert not hasattr(features, "methods_")
    assert measured.loc["S3", "erp"].power_ > 0
    expected = features.fit_transform(X)

    def fail(*args, **kwargs):
        raise AssertionError("measured again")

    monkeypatch.setattr(wx.ResistivityProfiling, "fit", fail)
    pd.testing.assert_frame_equal(
        features.fit_transform(measured), expected
    )


def test_search_the_options_of_a_method(sites):
    X, flow = sites
    model = make_pipeline(
        wx.SurveyFeatures({"erp": "erp"}),
        wx.GroundwaterRegressor("ridge", features=["power"]),
    )
    key = "surveyfeatures__erp__method"
    search = GridSearchCV(
        model, {key: ["watex1", "shoulders"]}, cv=3
    ).fit(X, flow)
    # The flow was made with "shoulders".
    assert search.best_params_ == {key: "shoulders"}


def test_new_sites_get_the_same_columns(line):
    ves = wx.datasets.load_gbalo("ves")
    known = pd.DataFrame(
        {"erp": [line, line], "ves": [ves, None], "rock": ["a", "b"]}
    )
    features = wx.SurveyFeatures({"erp": "erp", "ves": "ves"})
    table = features.fit_transform(known)
    assert list(features.get_feature_names_out()) == list(table)
    assert table["ohmic_ratio"].isna().tolist() == [False, True]
    new = features.transform(
        pd.DataFrame({"erp": [None], "ves": [ves], "rock": ["a"]})
    )
    assert list(new) == list(table)
    assert new["shape"].isna().all()
    model = wx.GroundwaterRegressor("ridge").fit(table, [1.0, 2.0])
    assert np.isfinite(model.predict(new)).all()


def test_two_lines_at_a_site(line):
    row = {"ns": line, "ew": wx.datasets.load_gbalo(line=1)}
    X = {"S1": row}
    methods = {"ns": "erp", "ew": "erp"}
    with pytest.raises(ValidationError, match="prefix=True"):
        wx.SurveyFeatures(methods).fit(X)
    table = wx.SurveyFeatures(methods, prefix=True).fit_transform(X)
    assert {"ns_power", "ew_power", "easting"} <= set(table)
    assert "ns_easting" not in table


def test_names_and_places_of_the_table(line):
    X = pd.DataFrame(
        {"site": ["A", "B"], "easting": [1.0, 2.0], "erp": [line] * 2}
    )
    table = wx.SurveyFeatures().fit_transform(X)
    assert list(table.index) == ["A", "B"]
    assert table["easting"].tolist() == [1, 2]
    assert "site" not in table
    # Two sites can have one name, as in a bootstrap.
    twice = pd.concat([X, X])
    assert len(wx.SurveyFeatures().fit_transform(twice)) == 4


def test_a_survey_that_fails(tmp_path, line):
    X = {"A": {"erp": line}, "B": {"erp": tmp_path / "none.csv"}}
    with pytest.raises(SurveyError, match="Site 'B', 'erp'"):
        wx.SurveyFeatures().fit(X)
    with pytest.warns(WatexWarning, match="1 survey"):
        table = wx.SurveyFeatures(on_error="skip").fit_transform(X)
    assert table["power"].isna().tolist() == [False, True]


def test_all_the_surveys_fail(tmp_path):
    X = {"B": {"erp": tmp_path / "none.csv"}}
    with (
        pytest.warns(WatexWarning),
        pytest.raises(SurveyError, match="nothing to learn"),
    ):
        wx.SurveyFeatures(on_error="skip").fit(X)


def test_several_processors(sites):
    X, _ = sites
    pd.testing.assert_frame_equal(
        wx.SurveyFeatures(n_jobs=2).fit_transform(X),
        wx.SurveyFeatures().fit_transform(X),
    )


@pytest.mark.parametrize(
    ("options", "X", "message"),
    [
        ({}, pd.DataFrame({"a": [1]}), "No column has the name"),
        ({}, [1, 2], "Give a DataFrame"),
        ({}, {"S1": "a.csv"}, "by name"),
        ({}, pd.DataFrame(), "no sites"),
        ({"methods": {"b": "erp"}}, {"S": {"a": 1}}, "is not in"),
        ({"methods": "erp"}, {"S": {"a": 1}}, "must be a dict"),
        ({"on_error": "no"}, {"S": {"erp": 1}}, "on_error"),
        (
            {},
            {"S": {"erp": wx.ResistivityProfiling()}},
            "not fitted yet",
        ),
    ],
)
def test_wrong_sites(options, X, message):
    with pytest.raises(ValidationError, match=message):
        wx.SurveyFeatures(**options).fit(X)


# Plug-ins


def test_register(line):
    assert wx.register_plugin("mean", MeanProfile) is MeanProfile
    wx.register_plugin("double")(double)
    pipeline = wx.SurveyPipeline(["double", "mean"]).fit(line)
    assert pipeline.mean_rho_ == 2 * line["resistivity"].mean()
    table = wx.show_plugins()
    assert table.loc["mean", "kind"] == "method"
    assert table.loc["double", "kind"] == "step"
    # The cell of a notebook runs again.
    wx.register_plugin("mean", MeanProfile)
    with pytest.raises(ValidationError, match="already the name"):
        wx.register_plugin("mean", Scale)
    with pytest.raises(ValidationError, match="is a step, not"):
        wx.SurveyPipeline(["double"]).fit(line)


@pytest.mark.parametrize(
    ("name", "plugin", "message"),
    [
        ("erp", MeanProfile, "a name of WATex"),
        ("a__b", MeanProfile, "single underscores"),
        ("a b", MeanProfile, "single underscores"),
        ("number", 3, "must be a function"),
        ("frame", pd.Timestamp, "must be a function"),
    ],
)
def test_register_rejects(name, plugin, message):
    with pytest.raises(ValidationError, match=message):
        wx.register_plugin(name, plugin)


@pytest.fixture
def install(tmp_path, monkeypatch):
    """Put packages with plug-ins on the Python path."""
    monkeypatch.syspath_prepend(tmp_path)

    def add(package, code, methods="", steps=""):
        (tmp_path / f"{package}.py").write_text(code)
        info = tmp_path / f"{package}-1.2.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {package}\nVersion: 1.2\n"
        )
        (info / "entry_points.txt").write_text(
            f"[watex.methods]\n{methods}\n[watex.steps]\n{steps}\n"
        )
        monkeypatch.delitem(sys.modules, package, raising=False)

    return add


CODE = """
from watex.base import BaseSurveyModel

class Lowest(BaseSurveyModel):
    "Lowest resistivity."
    _kind = "Lowest"
    _results = {"lowest": "ohm.m"}

    def fit(self, data):
        self.lowest_ = float(data["resistivity"].min())
        return self._finish([])

def halve(data):
    "Divide by 2."
    data["resistivity"] /= 2
    return data
"""


def test_plugin_of_a_package(install, line):
    install(
        "wx_low", CODE, "low = wx_low:Lowest", "halve = wx_low:halve"
    )
    row = wx.show_plugins().loc["low"]
    assert (row["package"], row["version"]) == ("wx_low", "1.2")
    # The package is found, not imported.
    assert "wx_low" not in sys.modules
    lowest = line["resistivity"].min()
    pipeline = wx.SurveyPipeline(["halve", "low"]).fit(line)
    assert pipeline.lowest_ == lowest / 2
    X = pd.DataFrame({"low": [line], "erp": [line]})
    table = wx.SurveyFeatures().fit_transform(X)
    assert table["lowest"].tolist() == [lowest]
    wx.check_plugin("low", line)


def test_broken_plugin_harms_nobody_else(install, line):
    install("wx_bad", "import nothing_here", "bad = wx_bad:Bad")
    assert "bad" in wx.show_plugins().index
    assert wx.SurveyPipeline(["erp"]).fit(line).station_ == 360
    with pytest.raises(DependencyError, match="package wx_bad"):
        wx.SurveyPipeline(["bad"]).fit(line)


def test_plugins_with_one_name(install, line):
    install("wx_one", CODE, "low = wx_one:Lowest")
    install("wx_two", CODE, "low = wx_two:Lowest\nerp = wx_two:Lowest")
    table = wx.show_plugins()
    problems = table.loc["erp"].set_index("package")["problem"]
    assert problems["watex"] == ""
    assert "watex already has" in problems["wx_two"]
    assert wx.SurveyPipeline(["erp"]).fit(line).station_ == 360
    with pytest.raises(ValidationError, match="Several packages"):
        wx.SurveyPipeline(["low"]).fit(line)


def test_exploration_with_a_plugin(sites):
    X, flow = sites
    wx.register_plugin("mean", MeanProfile)
    surveys = {s: {"erp": d, "mean": d} for s, d in X["erp"].items()}
    known = pd.DataFrame({"site": list(surveys), "flow": flow})
    study = wx.GroundwaterExploration(
        "ridge", features=["power", "mean_rho"]
    ).fit(surveys, known)
    assert len(study.predict(surveys)) == 24


# Rules for the methods of WATex and of others


def data_of(name):
    """Return a small survey, and the options of ``fit``."""
    if name == "erp":
        return wx.datasets.load_gbalo(line=3), {}
    if name == "ves":
        return wx.datasets.load_gbalo("ves"), {}
    if name == "pumping":
        time = np.geomspace(1, 600, 20)
        table = {"time": time, "drawdown": 1 + np.log(time)}
        return pd.DataFrame(table), {"pumping_rate": 6}
    if name == "step_test":
        table = {"flow": [2, 4, 6], "drawdown": [1.1, 2.4, 3.9]}
        return pd.DataFrame(table), {}
    survey = wx.make_survey("wenner", n_electrodes=12, spacing=5)
    if name.startswith("sp"):
        x = np.arange(0, 200, 5.0)
        table = {
            "station": x,
            "potential": -60 / (1 + ((x - 90) / 15) ** 2),
        }
        options = {"resistivity": 100} if "_" in name else {}
        return pd.DataFrame(table), options
    mesh = wx.Mesh2D.from_survey(survey)
    ground = mesh.fill(100.0)
    if name in ("ert", "madf"):
        # Without any noise, all the ground would be the same.
        ground[mesh.box(x=(20, 30), depth=(1, 5))] = 20
        return wx.Ground2D(mesh, ground).simulate(survey), {}
    if name == "target":
        part = mesh.fill(5.0)
        ground[mesh.box(x=(20, 30), depth=(1, 5))] = 3
        part[mesh.box(x=(20, 30), depth=(1, 5))] = 40
        made = wx.Ground2D(mesh, ground, chargeability=part)
        return made.simulate(survey), {}
    phase = mesh.fill(-10.0)
    if name == "ip":
        return wx.Ground2D(mesh, ground, phase).simulate(survey), {}
    spectral = wx.SpectralGround2D(mesh, ground, 0.2, 0.1, 0.5)
    return spectral.simulate(survey, np.geomspace(0.1, 100, 5)), {}


@pytest.mark.parametrize(
    "name",
    [
        "erp",
        "ves",
        "pumping",
        "step_test",
        "sp",
        "sp_section",
        "ert",
        "madf",
        "ip",
        "target",
        "sip",
    ],
)
def test_methods_follow_the_rules(name):
    data, options = data_of(name)
    wx.check_plugin(name, data, **options)


def test_every_method_has_a_name():
    """A new method needs a line in ``_BUILT_IN``."""
    targets = {
        _plugins._importer(t)() for t in _plugins._BUILT_IN.values()
    }
    public = {getattr(wx, name) for name in wx._PUBLIC}
    methods = {
        m
        for m in public
        if isinstance(m, type) and issubclass(m, BaseSurveyModel)
    }
    assert methods - targets == {
        wx.GroundwaterExploration,
        wx.SurveyPipeline,
        # They read a block, not the file of a site.
        wx.QuarryEstimate,
        wx.OreEstimate,
        # It reads blasts.
        wx.BlastVibration,
        wx.BlastSurroundings,
        wx.BlastZones,
        wx.MapShift,
        wx.PlantSites,
        wx.TargetBodies,
        # They read several surveys.
        wx.ERT3D,
        wx.IP3D,
        wx.TimeLapse,
        wx.TimeLapse3D,
        # It reads the changes of a TimeLapse.
        wx.ZoneWatch,
        # It simulates a survey, before there is a file.
        wx.LineDesign,
        # It reads the times of a wave, and not a resistivity.
        wx.SRT,
        # They prepare the data of all the methods.
        wx.DataProcessor,
        wx.DataStatistics,
        # It compares groups of samples.
        wx.GroupComparison,
        # It learns from a first campaign.
        wx.FieldEstimator,
        # It reads any table of a laboratory.
        wx.LabCheck,
        # They plan the water of a mine, not a site.
        wx.BatchRelease,
        wx.IrrigationPlan,
        wx.PitInflow,
        wx.ServiceCost,
        wx.TreatmentTrain,
        wx.WaterShares,
        wx.WaterSource,
        # They follow a station that measures a water.
        wx.AlertReview,
        wx.ProbeCorrection,
        wx.StationNetwork,
        wx.StationPower,
        wx.WaterWatch,
        # They read a treatment plant, not a site.
        wx.AdviceReview,
        wx.DoseAdvisor,
        wx.DoseCurve,
        wx.DosePlan,
        wx.JarTest,
        wx.TurbidityForecast,
        wx.SensorCheck,
        # It needs several samples of the same water body.
        wx.SeawaterMixing,
        # They compare villages.
        wx.PriorityIndex,
        wx.SupplyForecast,
        wx.WaterPoints,
        wx.HouseholdSurvey,
        # It needs a value at several dates.
        wx.WaterTrend,
    }
    assert all(m._reader is not None for m in targets)
    assert wx.SSIP._reader is wx.read_srs


def test_check_finds_what_is_wrong(line):
    class Wrong(BaseSurveyModel):
        _results = {"power": "m"}

        def __init__(self, factor=1):
            self.factor = factor

        def fit(self, data):
            self.factor = 2
            data["resistivity"] = 0
            self.power_ = 1.0
            self._finish([])

    with pytest.raises(ValidationError) as error:
        wx.check_plugin(Wrong, line)
    for part in (
        "no docstring",
        "`_kind`",
        "return self",
        "changes the options",
        "changes the data",
    ):
        assert part in str(error.value)


def test_check_of_steps(line):
    wx.check_plugin(Scale, line)
    with pytest.raises(ValidationError, match="changes the data"):
        wx.check_plugin(double, line)

    def silent(data):
        """Return nothing."""

    with pytest.raises(ValidationError, match="returned nothing"):
        wx.check_plugin(silent, line)

    class NoDefault(MeanProfile):
        """A method."""

        def __init__(self, factor):
            self.factor = factor

    with pytest.raises(ValidationError, match="need a default"):
        wx.check_plugin(NoDefault, line)


def test_no_warning_for_missing_surveys(line):
    X = pd.DataFrame({"erp": [line, None, np.nan]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = wx.SurveyFeatures().fit_transform(X)
    assert table["power"].isna().tolist() == [False, True, True]


def test_water_of_each_site():
    lab = pd.DataFrame(
        {
            "site": ["F1", "F2"],
            "Ca": [48, 60],
            "Mg": [12, 18],
            "Na": [14, 45],
            "HCO3": [214, 150],
            "Cl": [12, 85],
            "SO4": [8, 25],
        }
    )
    model = wx.SurveyPipeline(["water"]).fit(lab)
    assert "Ca-HCO3" in repr(model.summary())
    X = pd.DataFrame({"water": [lab[:1], lab[1:]]}, index=["F1", "F2"])
    table = wx.SurveyFeatures().fit_transform(X)
    assert "hardness" in table
    assert not {"site", "balance_error"} & set(table)
    # Taking the first sample would give one site the water of another.
    with pytest.raises(ValidationError, match="has 2 rows"):
        wx.collect_features({"F1": wx.WaterQuality().fit(lab)})
