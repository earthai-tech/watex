import matplotlib
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
)

matplotlib.use("Agg")

FEATURES = ["power", "magnitude", "shape"]


@pytest.fixture(scope="module")
def tables():
    known = wx.datasets.load_bagoue()
    known = known[known["flow"] > 0]
    return known[:250], known[250:]


@pytest.fixture(scope="module")
def study(tables):
    model = wx.GroundwaterExploration("ridge", features=FEATURES)
    return model.fit(tables[0])


def test_ranking(study, tables):
    new = tables[1]
    out = study.predict(new.drop(columns="flow"))
    assert out["rank"].tolist() == list(range(1, len(new) + 1))
    assert (np.diff(out["chance"]) <= 0).all()
    assert (out["low"] <= out["flow"]).all()
    assert (out["flow"] <= out["high"]).all()
    # The first half must be better than the second one.
    truth = new.set_index("borehole")["flow"].reindex(out.index)
    half = len(out) // 2
    good = truth > study.minimum_flow
    assert good[:half].mean() > good[half:].mean() + 0.3
    inside = (out["low"] <= truth) & (truth <= out["high"])
    assert inside.mean() > 0.8


def test_same_as_the_separate_steps(study, tables):
    known, new = (t.set_index("borehole") for t in tables)
    model = wx.GroundwaterRegressor("ridge", features=FEATURES)
    model.fit(known, known["flow"])
    out = study.predict(tables[1])
    np.testing.assert_allclose(
        out["flow"], model.predict(new.loc[out.index]).clip(0)
    )


def test_summary(study):
    text = str(study.summary())
    assert "n_boreholes     250" in text
    assert "tested in areas" in text
    assert list(study.validation_.index)[-1] == "new areas"
    assert 0.8 < study.real_coverage_ <= 1


def test_two_files(tmp_path, tables, study):
    known = tables[0]
    surveys = known.drop(columns="flow")
    results = known[["borehole", "flow"]].rename(
        columns={"borehole": "Forage", "flow": "Débit (m3/h)"}
    )
    results["depth"] = 60
    surveys.to_csv(tmp_path / "surveys.csv", index=False)
    results[5:].to_csv(tmp_path / "holes.csv", index=False)
    other = wx.GroundwaterExploration("ridge", features=FEATURES)
    other.fit(tmp_path / "surveys.csv", tmp_path / "holes.csv")
    assert other.n_boreholes_ == 245
    log = " ".join(other.fit_log_)
    assert "5 surveyed site(s) have no borehole" in log
    assert "depth of the boreholes were not used" in log
    assert "depth" not in other.data_


def test_surveys_of_each_site(tmp_path):
    lines = {i: wx.datasets.load_gbalo(line=i) for i in (1, 2, 3)}
    lines[1].to_csv(tmp_path / "one.csv", index=False)
    rng = np.random.default_rng(0)
    sites, flows = {}, []
    for i in range(24):
        frame = lines[i % 3 + 1].copy()
        frame["resistivity"] *= np.exp(rng.normal(0, 0.2, len(frame)))
        frame["easting"] += 500.0 * i
        erp = wx.ResistivityProfiling().fit(frame)
        sites[f"S{i}"] = [erp]
        flows.append(erp.power_ / 20)
    known = pd.DataFrame({"site": list(sites), "flow": flows})
    study = wx.GroundwaterExploration("ridge", features=["power"])
    study.fit(sites, known)
    new = {"A": {"erp": tmp_path / "one.csv"}, "B": sites["S0"]}
    out = study.predict(new)
    assert set(out.index) == {"A", "B"}
    with pytest.raises(ValidationError, match="unknown survey 'mt'"):
        study.predict({"A": {"mt": "x.csv"}})


def test_names_in_the_index(study, tables):
    new = tables[1][:3].drop(columns=["borehole", "flow"])
    assert set(study.predict(new).index) == {1, 2, 3}
    new.index = ["Gbalo", "Kouto", "Tingrela"]
    assert set(study.predict(new).index) == set(new.index)
    new.loc["Empty"] = np.nan
    assert set(study.predict(new).index) == set(new.index[:3])


def test_longitude_and_latitude(tables):
    known = tables[0].drop(columns=["easting", "northing"])
    rng = np.random.default_rng(0)
    known["lon"] = rng.uniform(-6.8, -6.2, len(known))
    known["lat"] = rng.uniform(9.2, 9.8, len(known))
    study = wx.GroundwaterExploration("ridge", features=FEATURES)
    study.fit(known)
    assert "changed to UTM" in " ".join(study.fit_log_)
    assert study.data_["northing"].between(1.0e6, 1.1e6).all()


def test_without_coordinates(tables):
    known = tables[0].drop(columns=["easting", "northing"])
    study = wx.GroundwaterExploration("ridge", features=FEATURES)
    study.fit(known)
    assert study.validation_ is None
    assert "too optimistic" in " ".join(study.fit_log_)
    assert "easting" not in study.predict(known)


def test_caution_and_bad_model(tables):
    known = tables[0].copy()
    known["noise"] = np.random.default_rng(0).normal(size=len(known))
    study = wx.GroundwaterExploration("ridge", features=["noise"])
    study.fit(known)
    assert "Do not choose a site with it" in " ".join(study.fit_log_)
    study.set_params(features=FEATURES).fit(known)
    odd = known[:3].copy()
    odd["power"] = [5000.0, np.nan, odd["power"].iloc[2]]
    odd["shape"] = [odd["shape"].iloc[0], odd["shape"].iloc[1], "?"]
    notes = study.predict(odd)["caution"].reindex(odd["borehole"])
    assert notes.tolist() == ["power", "power", "shape"]


def test_plots(study, tables):
    out = study.predict(tables[1])
    ax = study.plot(out, n_sites=5)
    assert len(ax.get_yticks()) == 5
    assert "R2" in study.plot().get_title(loc="left")
    with pytest.raises(ValidationError, match="n_sites"):
        study.plot(out, n_sites=0)
    matplotlib.pyplot.close("all")


def test_errors(tables):
    known = tables[0]
    study = wx.GroundwaterExploration("ridge")
    with pytest.raises(NotFittedError):
        study.predict(known)
    with pytest.raises(SurveyError, match="flow of the boreholes"):
        study.fit(known.drop(columns="flow"))
    with pytest.raises(SurveyError, match="not enough to learn"):
        study.fit(known[:10])
    with pytest.raises(SurveyError, match="twice"):
        study.fit(pd.concat([known, known]))
    with pytest.raises(SurveyError, match="same name"):
        study.fit(
            known.drop(columns="flow"),
            pd.DataFrame({"site": ["z"], "flow": [1.0]}),
        )
    hole = known.copy()
    hole.loc[hole.index[0], "easting"] = np.nan
    with pytest.raises(SurveyError, match="no coordinates"):
        study.fit(hole)
