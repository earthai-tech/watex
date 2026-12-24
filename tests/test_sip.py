"""Spectral induced polarization of a section."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward import cole_cole
from watex.survey import SpectralSurvey

matplotlib.use("Agg")

BAND = np.geomspace(0.05, 100, 8)


@pytest.fixture(scope="module")
def plan():
    return wx.make_survey(
        "dipole_dipole", n_electrodes=30, separations=range(1, 7)
    )


@pytest.fixture(scope="module")
def ground(plan):
    """Two zones that differ only by their relaxation time."""
    mesh = wx.Mesh2D.from_survey(plan)
    slow = mesh.box(x=(30, 55), depth=(2, 12))
    fast = mesh.box(x=(90, 115), depth=(2, 12))
    rho, part, time = mesh.fill(200), mesh.fill(0.03), mesh.fill(0.1)
    rho[slow | fast], part[slow | fast] = 60, 0.25
    time[slow], time[fast] = 1.0, 0.03
    return wx.SpectralGround2D(mesh, rho, part, time, 0.5)


@pytest.fixture(scope="module")
def line(plan, ground):
    return ground.simulate(plan, BAND, random_state=0)


@pytest.fixture(scope="module")
def fitted(line):
    return wx.SIP().fit(line)


def block(sip, x, depth=6):
    table = sip.section_
    return np.hypot(table["x"] - x, table["depth"] - depth).idxmin()


def res2dinv(survey, frequency):
    """Write a survey as a Res2dinv file, like those of SipProc."""
    rows = [
        "line", "5.0", "11", "0", "Type of measurement", "0",
        str(len(survey)), "1", "1", "Phase Angle", "mrad",
        f"0,{frequency}",
    ]  # fmt: skip
    for r in survey.to_frame().itertuples():
        places = " ".join(f"{p:.2f} 0.0" for p in (r.a, r.b, r.m, r.n))
        rows.append(f"4 {places} {r.resistivity:.5f} {-r.phase:.4f}")
    return "\n".join([*rows, "0", "0", "0", "0", ""])


# ---------------------------------------------------------- the survey


def test_ground_follows_cole_cole(ground):
    i = ground.mesh.box(x=(30, 55), depth=(2, 12)).argmax()
    rho = cole_cole(np.array([1.0]), 60, 0.25, 1.0, 0.5)[0]
    one = ground.at(1.0)
    assert one.phase[i] == pytest.approx(1000 * np.angle(rho))


def test_uniform_ground_gives_its_own_phase(plan):
    mesh = wx.Mesh2D.from_survey(plan)
    line = wx.SpectralGround2D(mesh, 100, 0.2, 0.1, 0.5).simulate(
        plan, [1, 10], noise=0, phase_noise=0
    )
    rho = cole_cole(np.array([1.0, 10.0]), 100, 0.2, 0.1, 0.5)
    expected = np.broadcast_to(1000 * np.angle(rho), line.phase.shape)
    np.testing.assert_allclose(line.phase, expected, atol=0.2)


def test_amplitude_announces_the_phase(plan):
    # A small exponent: the phase changes slowly with the frequency.
    mesh = wx.Mesh2D.from_survey(plan)
    line = wx.SpectralGround2D(mesh, 100, 0.2, 0.1, 0.25).simulate(
        plan, [0.5, 1, 2, 4], noise=0, phase_noise=0
    )
    middle = np.median(line.phase, axis=1)
    np.testing.assert_allclose(line.expected_phase(), middle, rtol=0.1)


def test_only_shared_measurements_are_kept(line):
    first, second = line.surveys[0], line.surveys[1]
    rows = np.arange(len(first))[::-1][:-10]
    survey = SpectralSurvey({1: first, 2: second.select(rows)})
    assert len(survey) == len(first) - 10
    assert "10 measurement(s)" in " ".join(survey.log)
    np.testing.assert_allclose(
        np.sort(survey.phase[:, 1]),
        np.sort(second.data["phase"][rows]),
    )
    a, b = survey.surveys
    np.testing.assert_allclose(
        a.to_frame()[["a", "m", "n"]], b.to_frame()[["a", "m", "n"]]
    )


def test_survey_refuses_what_it_cannot_use(line, plan):
    first = line.surveys[0]
    with pytest.raises(SurveyError, match="at least 2 frequencies"):
        SpectralSurvey({1: first})
    with pytest.raises(SurveyError, match="more than 0"):
        SpectralSurvey({0: first, 1: first})
    with pytest.raises(SurveyError, match="no phase|no resistance"):
        SpectralSurvey({1: first, 2: plan})


# --------------------------------------------------------- the files


def test_read_sip_files(line, tmp_path):
    for i in (0, 3, 5):
        text = res2dinv(line.surveys[i], round(BAND[i], 4))
        (tmp_path / f"L1_F{i}.dat").write_text(text)
    star = wx.read_sip(tmp_path / "L1_F*.dat")
    np.testing.assert_allclose(
        star.frequency, BAND[[0, 3, 5]], rtol=1e-3
    )
    np.testing.assert_allclose(
        np.sort(star.phase, axis=0),
        np.sort(line.phase[:, [0, 3, 5]], axis=0),
        atol=1e-3,
    )
    files = sorted(tmp_path.glob("*.dat"))
    assert wx.read_sip(files).frequency.tolist() == (
        star.frequency.tolist()
    )
    given = wx.read_sip(dict(zip((1, 2, 3), files, strict=True)))
    assert given.frequency.tolist() == [1, 2, 3]


def test_read_sip_table(line):
    parts = [
        s.to_frame().assign(frequency=f)
        for f, s in zip(line.frequency, line.surveys, strict=True)
    ]
    table = pd.concat(parts, ignore_index=True)
    np.testing.assert_allclose(wx.read_sip(table).phase, line.phase)


def test_read_sip_explains_errors(line, tmp_path):
    with pytest.raises(SurveyError, match="No file matches"):
        wx.read_sip(tmp_path / "F*.dat")
    file = tmp_path / "F1.dat"
    file.write_text(res2dinv(line.surveys[0], 1.0))
    with pytest.raises(SurveyError, match="has one frequency"):
        wx.read_sip(file)
    with pytest.raises(SurveyError, match="same frequency"):
        wx.read_sip([file, file])


# ------------------------------------------------------- the section


def test_finds_the_relaxation_times(fitted):
    for x, time in ((42, 1.0), (102, 0.03)):
        row = fitted.section_.loc[block(fitted, x)]
        assert row["resistivity"] < 80
        assert row["known"]
        assert time / 2 < row["relaxation_time"] < 2 * time
        assert 0.15 < row["chargeability"] < 0.4


def test_narrow_band_says_if_the_time_is_short_or_long(plan, ground):
    # Both peaks are out of these frequencies, or at their end.
    line = ground.simulate(plan, [0.3, 0.6, 1.2, 2.4], random_state=0)
    sip = wx.SIP().fit(line)
    assert 0.1 < sip.relaxation_middle_ < 0.3
    for x, kind in ((42, "long"), (102, "short")):
        row = sip.section_.loc[block(sip, x)]
        assert not row["known"]
        assert row["relaxation"] == kind
    ax = sip.plot("relaxation")
    assert "short or long" in ax.get_title(loc="left")


def test_phases_follow_the_true_spectra(fitted):
    for x, time in ((42, 1.0), (102, 0.03)):
        true = 1000 * np.angle(cole_cole(BAND, 60, 0.25, time, 0.5))
        found = fitted.spectrum(x, 6)["phase"].to_numpy()
        assert np.corrcoef(true, found)[0, 1] > 0.95
        assert abs(found.argmin() - true.argmin()) <= 1


def test_narrow_band_does_not_give_a_time(plan, ground):
    band = [0.156, 0.406, 0.656, 0.906]
    sip = wx.SIP().fit(ground.simulate(plan, band, random_state=0))
    assert sip.known_ < 0.1
    # The phase itself is still found.
    assert sip.section_["phase"][block(sip, 42)] < -40


def test_one_bad_frequency_changes_little(line, plan, fitted):
    rng = np.random.default_rng(0)
    surveys = dict(zip(line.frequency, line.surveys, strict=True))
    bad = line.frequency[3]
    table = surveys[bad].to_frame()
    table["phase"] += rng.normal(0, 15, len(table))
    surveys[bad] = wx.read_ert(table)
    sip = wx.SIP().fit(SpectralSurvey(surveys))
    seen = sip.section_["coverage"] > 0.05
    away = sip.phases_[seen] - fitted.phases_[seen]
    assert away.abs().median().max() < 3


def test_wrong_sign_is_refused(line):
    surveys = {}
    for f, s in zip(line.frequency[:3], line.surveys, strict=False):
        table = s.to_frame()
        table["phase"] *= -1
        surveys[f] = wx.read_ert(table)
    with pytest.raises(SurveyError, match="wrong sign"):
        wx.SIP().fit(SpectralSurvey(surveys))


def test_options_are_checked(line):
    with pytest.raises(ValidationError, match="phase_error"):
        wx.SIP(phase_error=0).fit(line)


# ------------------------------------------------------- the figures


@pytest.mark.parametrize(
    "kind",
    [
        "phase", "measured", "calculated", "normalized", "section",
        "measured_resistivity", "relaxation_time",
    ],
)  # fmt: skip
def test_plot_one_view(fitted, kind):
    ax = fitted.plot(kind, stations=True)
    assert ax.get_title(loc="left")
    matplotlib.pyplot.close("all")


def test_plot_several_views(fitted):
    figure = fitted.plot(["section", "phase"], frequency=1.0)
    assert "1.3 Hz" in figure.axes[1].get_title(loc="left")
    fitted.plot("all")
    matplotlib.pyplot.close("all")


def test_plot_spectrum(fitted):
    ax = fitted.plot_spectrum(42, 6)
    assert len(ax.lines) == 2
    low, high = ax.get_ylim()
    for line in ax.lines:
        assert low <= 0 and max(line.get_ydata()) < 0.9 * high
    matplotlib.pyplot.close("all")


def test_a_table_keeps_the_errors_of_the_phases():
    table = pd.DataFrame(
        {
            "frequency": [0.1, 1.0],
            "a": 0,
            "m": 10,
            "n": 20,
            "resistance": [1.0, 0.99],
            "phase": [-5.0, -6.0],
            "phase_error": [0.5, 2.0],
        }
    )
    survey = wx.read_sip(table)
    assert survey.phase_error.tolist() == [[0.5, 2.0]]
