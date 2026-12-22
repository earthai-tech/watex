import matplotlib
import numpy as np
import pandas as pd
import pytest
import sklearn.exceptions
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

import watex as wx
from watex.exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
)

matplotlib.use("Agg")

rock = wx.petrophysics
F = np.logspace(-2, 3, 20)
SPECTRA = [
    rock.ColeCole,
    rock.DoubleColeCole,
    rock.HavriliakNegami,
    rock.MaximumPhaseAngle,
    rock.DebyeDecomposition,
]


def term(f, m, time, c, a=1.0):
    return m * (1 - 1 / (1 + (2j * np.pi * f * time) ** c) ** a)


def noisy(values, seed=0):
    rng = np.random.default_rng(seed)
    size = len(values)
    return (
        np.abs(values) * np.exp(rng.normal(0, 0.01, size)),
        np.angle(values) * 1e3 + rng.normal(0, 1, size),
    )


@pytest.fixture(scope="module")
def spectrum():
    return 100 * (1 - term(F, 0.2, 0.3, 0.5))


# --- spectra ---------------------------------------------------------


def test_cole_cole(spectrum):
    model = rock.ColeCole().fit(F, spectrum)
    found = [
        model.resistivity_,
        model.chargeability_,
        model.relaxation_time_,
        model.frequency_exponent_,
    ]
    np.testing.assert_allclose(found, [100, 0.2, 0.3, 0.5], rtol=0.01)
    np.testing.assert_allclose(model.predict(F), spectrum, rtol=1e-3)
    # The limits of the model: r0 at low and r0 (1 - m) at high.
    ends = np.abs(model.predict([1e-9, 1e12]))
    np.testing.assert_allclose(ends, [100, 80], rtol=0.01)


def test_intervals_hold_the_truth():
    truth = {
        "resistivity": 100,
        "chargeability": 0.2,
        "relaxation_time": 0.3,
        "frequency_exponent": 0.5,
    }
    clean = 100 * (1 - term(F, 0.2, 0.3, 0.5))
    held = []
    for seed in range(25):
        table = rock.ColeCole().fit(F, *noisy(clean, seed)).intervals_
        held.append(
            [
                table.loc[n, "low"] <= v <= table.loc[n, "high"]
                for n, v in truth.items()
            ]
        )
    assert np.mean(held) > 0.9


def test_two_relaxations_slow_one_first():
    values = 50 * (1 - term(F, 0.1, 1e-3, 0.6) - term(F, 0.2, 3, 0.7))
    model = rock.DoubleColeCole().fit(F, values)
    np.testing.assert_allclose(
        model.relaxation_time_, [3, 1e-3], rtol=0.05
    )
    np.testing.assert_allclose(
        model.chargeability_, [0.2, 0.1], rtol=0.05
    )
    assert model.to_frame()["relaxation_time_2"][0] < 0.01


def test_double_order_when_swapped():
    model = rock.DoubleColeCole()
    values = np.array([1.0, 0.1, 0.001, 0.5, 0.3, 2.0, 0.6])
    model.data_ = (
        rock.ColeCole().fit(F, 1 - term(F, 0.2, 1, 0.5)).data_
    )
    names = [p.name for p in model._parameters()]
    model.intervals_ = pd.DataFrame({"value": values}, index=names)
    model._publish(values, [])
    assert model.relaxation_time_.tolist() == [2.0, 0.001]
    assert model.intervals_.loc["chargeability_1", "value"] == 0.3
    assert list(model.intervals_.index) == names


def test_havriliak_negami():
    values = 100 * (1 - term(F, 0.3, 0.3, 0.8, 0.5))
    model = rock.HavriliakNegami().fit(F, values)
    np.testing.assert_allclose(model.predict(F), values, rtol=5e-3)
    assert model.asymmetry_ == pytest.approx(0.5, abs=0.05)


def test_maximum_phase_is_the_peak(spectrum):
    model = rock.MaximumPhaseAngle().fit(F, spectrum)
    fine = np.logspace(-2, 3, 20_001)
    phase = -np.angle(100 * (1 - term(fine, 0.2, 0.3, 0.5))) * 1e3
    assert model.maximum_phase_ == pytest.approx(phase.max(), rel=0.01)
    peak = 1 / (2 * np.pi * fine[phase.argmax()])
    assert model.peak_time_ == pytest.approx(peak, rel=0.02)
    inside = model.intervals_
    assert (inside["low"] < inside["value"]).all()
    assert (inside["value"] < inside["high"]).all()


def test_debye_decomposition(spectrum):
    model = rock.DebyeDecomposition().fit(F, *noisy(spectrum))
    assert model.total_chargeability_ == pytest.approx(0.2, rel=0.15)
    assert model.mean_relaxation_time_ == pytest.approx(0.3, rel=0.5)
    assert (model.distribution_["chargeability"] >= 0).all()
    assert model.misfit_ < 1.5
    rough = clone(model).set_params(smoothing=1.0).fit(F, spectrum)
    np.testing.assert_allclose(rough.predict(F), spectrum, rtol=5e-3)


def test_sign_of_the_phase_and_order(spectrum):
    amplitude, phase = np.abs(spectrum), np.angle(spectrum) * 1e3
    a = rock.ColeCole().fit(F, amplitude, phase)
    b = rock.ColeCole().fit(F[::-1], amplitude[::-1], -phase[::-1])
    assert b.chargeability_ == pytest.approx(a.chargeability_)
    assert "sign of the phase" in b.fit_log_[0]


def test_time_outside_the_band_is_reported():
    values = 100 * (1 - term(F, 0.2, 500, 0.5))
    model = rock.ColeCole().fit(F, values)
    assert "Do not trust" in " ".join(model.fit_log_)


@pytest.mark.parametrize("cls", SPECTRA)
def test_spectrum_errors_and_display(cls, spectrum):
    with pytest.raises(NotFittedError):
        cls().predict(F)
    with pytest.raises(ValidationError, match="must be complex"):
        cls().fit(F, np.abs(spectrum))
    with pytest.raises(SurveyError, match="same number"):
        cls().fit(F[:-1], spectrum)
    with pytest.raises(SurveyError, match="frequenc"):
        cls().fit(F[:3], spectrum[:3])
    with pytest.raises(ValidationError, match="phase_error"):
        cls(phase_error=0).fit(F, spectrum)
    model = cls().fit(F, spectrum)
    assert model._kind in str(model.summary())
    assert clone(model).get_params() == model.get_params()
    for kind in ("phase", "amplitude"):
        assert model.plot(kind=kind).get_xscale() == "log"
    model.plot()
    with pytest.raises(ValidationError, match="kind"):
        model.plot(kind="colour")
    matplotlib.pyplot.close("all")


# --- decay -----------------------------------------------------------


def test_stretched_exponential():
    time = np.geomspace(0.02, 2, 20)
    curve = 30 * np.exp(-((time / 0.4) ** 0.6))
    model = rock.StretchedExponential().fit(time, curve)
    np.testing.assert_allclose(
        [
            model.chargeability_,
            model.relaxation_time_,
            model.stretching_,
        ],
        [30, 0.4, 0.6],
        rtol=0.02,
    )
    model.plot()
    matplotlib.pyplot.close("all")
    with pytest.raises(SurveyError, match="not a normal decay"):
        rock.StretchedExponential().fit(time, -curve)
    late = 30 * np.exp(-((time / 90) ** 0.6))
    log = rock.StretchedExponential().fit(time, late).fit_log_
    assert "outside the measured times" in " ".join(log)


# --- rocks -----------------------------------------------------------

PHI = np.array([0.08, 0.12, 0.2, 0.28, 0.35])


def test_archie_and_its_inverses():
    # By hand: 10 / 0.2**2 / 0.5**2 = 1000.
    assert rock.archie(0.2, 10, saturation=0.5) == pytest.approx(1000)
    wet = np.array([1, 0.4, 0.8, 0.6, 1])
    samples = rock.archie(
        PHI,
        12,
        saturation=wet,
        tortuosity=0.8,
        cementation=1.9,
        saturation_exponent=2.2,
    )
    model = rock.ArchieModel(tortuosity=None, error=0.01)
    model.fit(PHI, samples, 12, wet)
    assert model.tortuosity_ == pytest.approx(0.8, rel=0.01)
    assert model.cementation_ == pytest.approx(1.9, rel=0.01)
    assert model.saturation_exponent_ == pytest.approx(2.2, rel=0.01)
    np.testing.assert_allclose(
        model.porosity(samples, 12, wet), PHI, rtol=1e-3
    )
    np.testing.assert_allclose(
        model.saturation(samples, 12, PHI), wet, rtol=1e-3
    )
    assert np.isnan(model.porosity(5, 12))
    full = rock.archie(0.2, 12, tortuosity=0.8, cementation=1.9)
    assert model.saturation(0.97 * full, 12, 0.2) == 1
    assert np.isnan(model.saturation(0.5 * full, 12, 0.2))


def test_saturation_exponent_needs_a_change():
    samples = rock.archie(PHI, 10, saturation=0.5)
    model = rock.ArchieModel().fit(PHI, samples, 10, 0.5)
    assert model.saturation_exponent_ == 2
    assert "was set to 2" in model.fit_log_[0]


def test_waxman_smits_and_clean_rock():
    clay = np.array([0.1, 0.5, 0.3, 0.8, 0.05])
    truth = PHI**1.9 * (1 / 10 + 3.5 * clay)
    model = rock.WaxmanSmitsModel(error=0.01)
    model.fit(PHI, 1 / truth, 10, clay)
    assert model.cementation_ == pytest.approx(1.9, rel=0.01)
    assert model.ion_mobility_ == pytest.approx(3.5, rel=0.02)
    # Without clay, it is Archie's law.
    np.testing.assert_allclose(
        model.predict(PHI, 10, 0),
        rock.archie(PHI, 10, cementation=model.cementation_),
    )
    # Archie's law sees too much porosity in a rock with clay.
    seen = rock.ArchieModel().fit(PHI, 1 / truth, 10)
    assert seen.cementation_ < 1.5
    with pytest.raises(SurveyError, match="Use ArchieModel"):
        model.fit(PHI, 1 / truth, 10, 0)


def test_surface_conductivity():
    water = np.array([0.5, 2, 10, 50])
    truth = 1 / (1 / water / 12 + 0.002)
    model = rock.SurfaceConductivityModel().fit(truth, water)
    assert model.formation_factor_ == pytest.approx(12)
    assert model.surface_conductivity_ == pytest.approx(0.002)
    np.testing.assert_allclose(model.predict(water), truth)
    clean = rock.SurfaceConductivityModel().fit(5 * water, water)
    assert clean.surface_conductivity_ == pytest.approx(0, abs=1e-9)
    with pytest.raises(SurveyError, match="different resistivities"):
        model.fit([10, 11], 5)


def test_rock_errors_and_plots():
    samples = rock.archie(PHI, 10)
    with pytest.raises(ValidationError, match="Divide percentages"):
        rock.ArchieModel().fit(100 * PHI, samples, 10)
    with pytest.raises(SurveyError, match="same number"):
        rock.ArchieModel().fit(PHI, samples[:3], 10)
    with pytest.raises(SurveyError, match="at least 2"):
        rock.ArchieModel().fit(0.2, 100, 10)
    model = rock.ArchieModel().fit(PHI, samples, 10)
    assert model.plot().get_yscale() == "log"
    matplotlib.pyplot.close("all")


# --- permeability ----------------------------------------------------


def test_permeability_in_scikit_learn():
    # check_estimator gives zeros, which a power law can not take.
    X = pd.DataFrame(
        10 ** np.random.default_rng(1).uniform(-1, 1, (30, 2)),
        columns=["formation_factor", "imaginary_conductivity"],
    )
    k = X["formation_factor"] ** 2 / X["imaginary_conductivity"]
    model = make_pipeline(rock.SIPPermeabilityRegressor())
    assert cross_val_score(model, X, k).min() > 0.999
    fitted = clone(model[0]).fit(X, k)
    assert list(fitted.feature_names_in_) == list(X)
    with pytest.raises(ValueError, match="feature names"):
        fitted.predict(X[X.columns[::-1]])
    with pytest.raises(sklearn.exceptions.NotFittedError):
        clone(model[0]).predict(X)


def test_permeability_law():
    rng = np.random.default_rng(0)
    X = 10 ** rng.uniform([0.5, -6], [1.5, -4], size=(60, 2))
    k = 1e-20 * X[:, 0] ** -1.5 * X[:, 1] ** -2
    k *= 10 ** rng.normal(0, 0.3, 60)
    model = rock.SIPPermeabilityRegressor().fit(X[:40], k[:40])
    np.testing.assert_allclose(model.exponents_, [-1.5, -2], atol=0.5)
    assert model.spread_ == pytest.approx(0.3, rel=0.3)
    assert model.score(X[40:], k[40:]) > 0.7
    with pytest.raises(ValidationError, match="absolute value"):
        model.fit(-X, k)


def test_methods_are_registered():
    names = set(wx.show_methods()["name"])
    assert {"sip.cole_cole", "rock.archie", "sip.debye"} <= names
    assert "Pelton" in wx.cite("sip.cole_cole")
