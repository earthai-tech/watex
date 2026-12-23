"""Spread-spectrum recordings: files, processing and sections."""

import struct
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.processing import (
    SpreadSpectrumProcessor,
    pseudorandom_signal,
    shot_from_signals,
)
from watex.survey import Shot, SpreadSpectrumSurvey

matplotlib.use("Agg")

FREQUENCY = 0.0625 * np.arange(1, 17)
MIDDLE = np.exp(np.log(FREQUENCY).mean())


def ground(resistance, phase):
    """Return the ratio of a ground with a constant phase (mrad)."""
    phase = np.atleast_1d(phase)[:, None] / 1000
    power = 2 / np.pi * np.log(FREQUENCY / MIDDLE) + 1j
    return np.atleast_1d(resistance)[:, None] * np.exp(phase * power)


def make_shot(ratio, m, *, a=0.0, noise=0.0, repeats=20, seed=0):
    """Return a shot with known ratios of voltage to current."""
    rng = np.random.default_rng(seed)
    turn = np.exp(1j * rng.uniform(0, 6, (repeats, 16)))
    current = 2.0 * turn
    voltage = ratio[:, None] * current
    shape = (2, *voltage.shape)
    real, imag = rng.normal(0, noise, shape)
    voltage = voltage + real + 1j * imag
    return Shot(
        name=f"shot{a:g}",
        a=a,
        b=np.inf,
        m=np.asarray(m, dtype=float),
        n=np.asarray(m, dtype=float) + 10,
        frequency=FREQUENCY,
        current=current,
        voltage=voltage,
    )


def process(*shots, **options):
    survey = SpreadSpectrumSurvey(shots)
    return SpreadSpectrumProcessor(**options).fit(survey)


def write_srs(path, shot, b=-270.0):
    """Write a file with the layout that the instrument uses."""

    def text(word):
        return struct.pack("<i", len(word)) + word.encode()

    def spectra(values, channels):
        head = (3, channels, 1, 16, -1, 2, values.size)
        flat = values.ravel()
        kind = "<u1,<u1,<f8,<f8,<f4,<f4,<f4"
        rows = np.zeros(flat.size, kind)
        rows["f0"], rows["f4"] = 1, 1
        rows["f2"], rows["f3"] = flat.real, flat.imag
        return struct.pack("<7i", *head) + rows.tobytes()

    stations = -(-len(shot.m) // 6)
    out = struct.pack("<3i", 3, stations, 4) + text("TEST")
    out += struct.pack("<i4f2i", 1, shot.a, 0, b, 0, 1, 2)
    out += struct.pack("<f2i", 0.0625, 16, 0) + text(shot.name)
    out += struct.pack("<2ifiB", 15, 2, 40, 0, 1) + text("8101")
    out += struct.pack("<2f", 0.025, 5)
    for i in range(stations):
        m, n = shot.m[6 * i : 6 * i + 6], shot.n[6 * i : 6 * i + 6]
        out += struct.pack("<i", 4) + text(str(i))
        out += struct.pack("<2i", 6, 0)
        for j in range(6):
            out += struct.pack("<3h", int(j < len(m)), 0, j)
        out += struct.pack("<B", 1)
        for j in range(6):
            places = (m[j], 0, n[j], 0) if j < len(m) else (0,) * 4
            out += struct.pack("<4f", *places)
        out += struct.pack("<2df", 0, 0, 0)
    out += spectra(shot.current, 1)
    out += spectra(shot.voltage.transpose(1, 2, 0), len(shot.m))
    path.write_bytes(out + b"results of the instrument")


# Signals
@pytest.mark.parametrize("order", range(2, 11))
def test_a_pseudorandom_signal_has_a_flat_spectrum(order):
    signal = pseudorandom_signal(order)
    assert len(signal) == 2**order - 1
    size = np.abs(np.fft.rfft(signal))[1:]
    assert np.allclose(size, size[0])


@pytest.mark.parametrize("order", [1, 11, 2.5])
def test_the_order_of_a_signal_is_checked(order):
    with pytest.raises(ValidationError, match="order"):
        pseudorandom_signal(order)
    with pytest.raises(ValidationError, match="samples_per_step"):
        pseudorandom_signal(3, samples_per_step=0)


def test_a_drift_does_not_change_the_spectra():
    current = np.tile(pseudorandom_signal(5, samples_per_step=8), 4)
    time = np.arange(current.size) / current.size
    voltage = np.vstack([0.5 * current, -0.2 * current])
    shot = shot_from_signals(
        current,
        voltage + 3 + 5 * time,
        sampling_rate=248 * 0.0625,
        base_frequency=0.0625,
        m=[10, 20],
        n=[20, 30],
        a=0,
    )
    assert shot.current.shape == (4, 16)
    ratio = shot.voltage / shot.current
    assert np.allclose(ratio[0], 0.5)
    assert np.allclose(ratio[1], -0.2)


def test_short_or_uneven_signals_are_refused():
    options = {"base_frequency": 1.0, "m": [1], "n": [2], "a": 0}
    with pytest.raises(ValidationError, match="whole number"):
        shot_from_signals(
            np.ones(99), np.ones(99), sampling_rate=40.5, **options
        )
    with pytest.raises(SurveyError, match="shorter"):
        shot_from_signals(
            np.ones(30), np.ones(30), sampling_rate=40, **options
        )


# Processing
def test_the_ground_is_separated_from_the_coupling():
    m = [20, 50, 100, 200]
    phase = np.array([-5, -20, -40, -20.0])
    truth = np.array([3, 1, 0.3, 0.1])
    linear = np.array([0.001, 0.02, 0.1, 0.4])[:, None]
    added = 1j * FREQUENCY * linear
    added = added - linear**1.5 * (1j * FREQUENCY) ** 1.5
    ratio = ground(truth, phase) + truth[:, None] * added
    work = process(make_shot(ratio, m, noise=1e-6))
    table = work.table_
    assert np.allclose(table["resistance"], truth, rtol=0.005)
    assert np.allclose(table["phase"], phase, atol=1.5)
    raw = process(make_shot(ratio, m), remove_coupling=False)
    last = raw.spectral_survey_.phase[-1]
    assert last[-1] - phase[-1] > 150


def test_the_errors_are_honest():
    phase = np.full(60, -20.0)
    ratio = ground(np.ones(60), phase)
    ratio = ratio + 0.05j * FREQUENCY
    m = 20 + 10 * np.arange(60)
    away = []
    for seed in range(5):
        shot = make_shot(ratio, m, noise=0.02, seed=seed)
        table = process(shot).table_
        away.append((table["phase"] + 20) / table["phase_error"])
    inside = np.mean(np.abs(away) < 1.96)
    assert 0.92 <= inside <= 0.99


def test_a_disturbed_repeat_counts_less():
    ratio = ground(1.0, -20.0)
    shot = make_shot(ratio, [20], noise=0.002)
    shot.voltage[:, 3] += 5
    table = process(shot).table_
    assert table["phase"][0] == pytest.approx(-20, abs=2)
    assert table["resistance"][0] == pytest.approx(1, rel=0.01)


def test_a_negative_voltage_keeps_its_sign():
    ratio = -ground(1.0, -20.0)
    shot = make_shot(ratio, [-20], noise=0.001)
    table = process(shot).table_
    assert table["resistance"][0] < 0
    assert table["phase"][0] == pytest.approx(-20, abs=1)


def test_a_reversed_current_is_turned():
    m = 20 + 10.0 * np.arange(8)
    ratio = ground(np.geomspace(1, 0.01, 8), np.full(8, -12.0))
    good = make_shot(ratio, m, noise=0.0001)
    other = make_shot(-ratio, m, noise=0.0001, a=1.0, seed=1)
    work = process(good, other)
    table = work.table_
    assert work.n_data_ == 16
    assert (table["resistance"] > 0).all()
    assert np.allclose(table["phase"], -12, atol=1.5)
    text = " ".join(work.fit_log_)
    assert "opposite sign in 1 of the 2 shots" in text
    assert "shot1." in text


def test_one_opposite_channel_is_not_a_reversed_current():
    m = 20 + 10.0 * np.arange(8)
    ratio = ground(np.geomspace(1, 0.1, 8), np.full(8, -12.0))
    ratio[5] *= -1
    work = process(make_shot(ratio, m, noise=0.001))
    assert (work.n_data_, work.n_removed_) == (7, 1)
    assert not any("opposite" in line for line in work.fit_log_)


def test_repeated_measurements_are_averaged():
    ratio = ground(1.0, -20.0)
    shots = [
        make_shot(ratio, [20], noise=0.02, seed=i) for i in range(3)
    ]
    one, all_ = process(shots[0]), process(*shots)
    assert all_.n_data_ == 1
    assert all_.phase_error_ < 0.75 * one.phase_error_
    assert any("several times" in line for line in all_.fit_log_)


def test_noise_is_left_out():
    ratio = np.vstack([ground(1.0, -20.0), ground(1e-6, -20.0)])
    work = process(make_shot(ratio, [20, 500], noise=0.01))
    assert (work.n_data_, work.n_removed_) == (1, 1)
    with pytest.raises(SurveyError, match="noise"):
        process(make_shot(ratio[1:], [500], noise=0.01))


def test_a_shot_needs_repeats():
    ratio = ground(1.0, -20.0)
    good = make_shot(ratio, [20])
    short = make_shot(ratio, [20], a=5.0, repeats=2)
    work = process(good, short)
    assert any("fewer than 3" in line for line in work.fit_log_)
    with pytest.raises(SurveyError, match="3 repeats"):
        process(short)


@pytest.mark.parametrize("n_bands", [1, 9])
def test_the_number_of_bands_is_checked(n_bands):
    with pytest.raises(ValidationError, match="n_bands"):
        process(make_shot(ground(1.0, -20), [20]), n_bands=n_bands)


# Files
def test_an_srs_file_is_read(tmp_path):
    m = 20 + 10.0 * np.arange(8)
    ratio = ground(np.geomspace(1, 0.1, 8), np.full(8, -10.0))
    shot = make_shot(ratio, m, noise=0.01, a=540)
    write_srs(tmp_path / "one.SRS", shot)
    survey = wx.read_srs(tmp_path)
    found = survey.shots[0]
    assert (found.name, found.a, found.b) == ("one", 540, np.inf)
    assert np.allclose(found.m, m)
    assert np.allclose(found.voltage, shot.voltage)
    assert np.allclose(found.current, shot.current)
    assert np.allclose(survey.frequency, FREQUENCY)
    assert "-270" in survey.log[0]
    near = wx.read_srs(tmp_path / "*.SRS", b=5000)
    assert near.shots[0].b == 5000
    assert not near.log
    assert survey.summary()["repeats"][0] == 20


@pytest.mark.parametrize("part", ["current", "voltage"])
def test_a_recording_stopped_in_a_repeat_is_read(tmp_path, part):
    shot = make_shot(ground(1.0, -10.0), [20], noise=0.01)
    values = shot.current, shot.voltage
    if part == "current":
        values = shot.current[:-1], shot.voltage
    else:
        values = shot.current, shot.voltage[:, :-1]
    cut = SimpleNamespace(
        name=shot.name,
        a=shot.a,
        m=shot.m,
        n=shot.n,
        current=values[0],
        voltage=values[1],
    )
    write_srs(tmp_path / "cut.SRS", cut)
    survey = wx.read_srs(tmp_path)
    found = survey.shots[0]
    assert len(found.current) == 19
    assert np.allclose(found.voltage, shot.voltage[:, :19])
    assert "first 19 complete repeats" in survey.log[0]


def test_wrong_srs_files_are_refused(tmp_path):
    with pytest.raises(SurveyError, match="No .SRS"):
        wx.read_srs(tmp_path)
    with pytest.raises(SurveyError, match="no file"):
        wx.read_srs(tmp_path / "none.SRS")
    path = tmp_path / "cut.SRS"
    write_srs(path, make_shot(ground(1.0, -10), [20]))
    path.write_bytes(path.read_bytes()[:3000])
    with pytest.raises(SurveyError, match="not a complete"):
        wx.read_srs(path)
    path.write_bytes(b"x" * 500)
    with pytest.raises(SurveyError, match="not a complete"):
        wx.read_srs(path)


# Sections
@pytest.fixture(scope="module")
def survey():
    """A polarized zone, with coupling and noise."""
    plan = wx.make_survey(
        "pole_dipole", n_electrodes=24, separations=range(1, 9)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    part = mesh.fill(0.02)
    part[mesh.box(x=(45, 75), depth=(3, 14))] = 0.25
    line = wx.SpectralGround2D(mesh, 100, part, 0.1, 0.3).simulate(
        plan, FREQUENCY, noise=0, phase_noise=0
    )
    ratio = line.resistance * np.exp(0.001j * line.phase)
    data = line.surveys[0].to_frame()
    shots = []
    for a, rows in data.groupby("a"):
        i = rows.index.to_numpy()
        far = np.abs(rows["m"].to_numpy() - a)[:, None]
        cable = 0.0005j * far * FREQUENCY * np.abs(ratio[i])
        value = ratio[i] + cable
        shot = make_shot(value, rows["m"], a=a, noise=1e-4)
        shots.append(shot)
        shot.n[:] = rows["n"]
    return SpreadSpectrumSurvey(shots)


@pytest.fixture(scope="module")
def fitted(survey):
    return wx.SSIP().fit(survey)


def test_the_polarized_zone_is_found(fitted):
    table = fitted.section_
    best = table["phase"].idxmin()
    assert 45 < table["x"][best] < 75
    assert 2 < table["depth"][best] < 16
    assert table["phase"][best] < 2 * table["phase"].median()
    assert fitted.coupling_ == pytest.approx(20, abs=15)
    log = " ".join(fitted.fit_log_)
    assert "coupling between the cables was removed" in log
    assert "come from the ground" not in log


def test_the_views_and_the_signal_are_drawn(fitted):
    figure = fitted.plot(["measured", "phase"], stations=True)
    assert len(figure.axes) >= 2
    ax = fitted.plot_signal(a=0, m=30)
    assert "Current at 0 m" in ax.get_title(loc="left")
    matplotlib.pyplot.close("all")


def test_a_survey_keeps_its_own_options(survey):
    with pytest.raises(ValidationError, match="read_srs"):
        wx.SSIP().fit(survey, b=100)


def test_recordings_on_another_ground():
    shot = make_shot(ground([1, 0.5], [-10, -10]), [10, 20])
    line = SpreadSpectrumSurvey([shot])
    hill = pd.DataFrame({"x": [0, 40], "elevation": [0, 24]})
    same = line.with_topography(hill).shots[0]
    assert same.m.tolist() == [10, 20]
    moved = line.with_topography(hill, along_ground=True)
    assert moved.shots[0].m.tolist() == [8, 16]
    assert moved.shots[0].b == np.inf
    assert moved.topography["x"].tolist() == [0, 32]
    found = SpreadSpectrumProcessor().fit(moved).spectral_survey_
    assert found.electrodes["elevation"].iloc[-1] == 18
    flat = pd.DataFrame({"x": [0, 40], "elevation": [5, 5]})
    back = found.with_topography(flat)
    assert (back.electrodes["elevation"] == 5).all()
    np.testing.assert_allclose(back.resistance, found.resistance)
    np.testing.assert_allclose(back.phase, found.phase)
