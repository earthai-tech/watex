"""Steps for several frequencies: SIP and recordings of SSIP."""

from dataclasses import replace

import numpy as np
import pytest

import watex as wx
from watex.exceptions import ValidationError
from watex.forward import cole_cole
from watex.survey import (
    ElectricalSurvey,
    Shot,
    SpectralSurvey,
    SpreadSpectrumSurvey,
)

BAND = np.geomspace(0.1, 100, 10)
NOISE = 0.5
SPECTRA = (
    "spectral_rough",
    "spectral_amplitude",
    "spectral_spikes",
    "spectral_coupling",
    "spectral_sign",
    "spectral_smooth",
    "spectral_errors",
)


def make_line(band=BAND, *, noise=NOISE, size_noise=0.002, added=0.0):
    """Return a line of different rocks, and its true phases."""
    rng = np.random.default_rng(0)
    plan = wx.make_survey("dipole_dipole", n_electrodes=24)
    count = len(plan)
    ratio = np.array(
        [
            cole_cole(band, 100, m, t, c)
            for m, t, c in zip(
                10 ** rng.uniform(-2, -0.7, count),
                10 ** rng.uniform(-3, 1.5, count),
                rng.uniform(0.2, 0.6, count),
                strict=True,
            )
        ]
    )
    true = 1000 * np.angle(ratio)
    shape = ratio.shape
    size = np.abs(ratio) / plan.geometric_factor[:, None]
    size = size * (1 + size_noise * rng.normal(size=shape))
    phase = true + added + noise * rng.normal(size=shape)
    return spectral(plan, band, size, phase), true


def spectral(plan, band, size, phase):
    table = plan.to_frame()[["a", "b", "m", "n"]]
    return SpectralSurvey(
        {
            f: ElectricalSurvey(
                table.assign(resistance=size[:, i], phase=phase[:, i])
            )
            for i, f in enumerate(band)
        }
    )


def change(line, *, phase=None, size=None):
    return spectral(
        line.surveys[0],
        line.frequency,
        line.resistance if size is None else size,
        line.phase if phase is None else phase,
    )


@pytest.fixture(scope="module")
def clean():
    return make_line()


FREQUENCY = 0.0625 * np.arange(1, 17)


def make_recordings(*, coupling=0.0, noise=0.002, repeats=12):
    """Return shots over a ground with a phase of -15 mrad."""
    rng = np.random.default_rng(0)
    middle = np.exp(np.log(FREQUENCY).mean())
    power = 2 / np.pi * np.log(FREQUENCY / middle) + 1j
    shots = []
    for a in 10.0 * np.arange(6):
        m = a + 20 + 10 * np.arange(8.0)
        size = 100 / (2 * np.pi) * (1 / (m - a) - 1 / (m + 10 - a))
        ratio = np.exp(-0.015 * power)
        ratio = ratio + 0.001j * coupling * (FREQUENCY / 1.0)
        turn = np.exp(1j * rng.uniform(0, 6, (repeats, 16)))
        voltage = (size[:, None] * ratio)[:, None] * 2 * turn
        real, imag = rng.normal(0, noise, (2, *voltage.shape))
        voltage = voltage * (1 + real + 1j * imag)
        shots.append(
            Shot(
                name=f"at {a:g} m",
                a=a,
                b=np.inf,
                m=m,
                n=m + 10,
                frequency=FREQUENCY,
                current=2 * turn,
                voltage=voltage,
            )
        )
    return SpreadSpectrumSurvey(shots)


@pytest.fixture(scope="module")
def recordings():
    return make_recordings()


def after(data, step, **options):
    return wx.DataProcessor([(step, options)]).fit(data)


# Good data
@pytest.mark.parametrize("two", [False, True])
@pytest.mark.parametrize("count", [6, 10, 15])
def test_good_spectra_are_kept(count, two):
    line, true = make_line(np.geomspace(0.1, 100, count))
    if two:
        # A second relaxation, that one Cole-Cole does not describe.
        line = change(line, phase=line.phase + true[::-1])
        true = true + true[::-1]
    size = len(line)
    for step in ("spectral_rough", "spectral_amplitude"):
        assert after(line, step).n_rejected_ <= 0.02 * size
    work = after(line, "spectral_spikes", action="reject")
    assert work.n_rejected_ <= 0.02 * size
    error = np.median(np.abs(line.phase - true))
    for step, most in (
        ("spectral_coupling", 1.1),
        ("spectral_smooth", 1.0),
    ):
        left = after(line, step).data_.phase - true
        assert np.median(np.abs(left)) < most * error


@pytest.mark.parametrize(
    "step",
    [
        "recordings_errors",
        "recordings_coupling",
        "recordings_current",
        "recordings_repeats",
    ],
)
def test_good_recordings_are_kept(recordings, step):
    work = after(recordings, step)
    assert work.n_rejected_ == 0
    kept = sum(len(shot.current) for shot in work.data_.shots)
    assert kept >= 0.98 * 6 * 12


def test_steps_keep_the_file(clean, recordings):
    line, _ = clean
    phase, size = line.phase, line.resistance
    for step in SPECTRA:
        after(line, step)
    np.testing.assert_array_equal(line.phase, phase)
    np.testing.assert_array_equal(line.resistance, size)
    voltage = [shot.voltage.copy() for shot in recordings.shots]
    after(recordings, "recordings_ends", first=2)
    after(recordings, "frequencies", high=0.8)
    after(recordings, "spectral_shift", phase=5)
    for shot, old in zip(recordings.shots, voltage, strict=True):
        np.testing.assert_array_equal(shot.voltage, old)


# Frequencies
def test_frequencies_are_removed(clean):
    line, _ = clean
    work = after(line, "spectral_remove", values="0.1, 99")
    np.testing.assert_allclose(work.data_.frequency, BAND[1:-1])
    note = work.history_["note"][0]
    assert note == "2 frequencies left out: 0.1, 100 Hz."
    for values, message in (
        ("", "with commas"),
        ("ten", "with commas"),
        ("nan", "no frequency near"),
        ("7", "no frequency near 7 Hz"),
    ):
        with pytest.raises(ValidationError, match=message):
            after(line, "spectral_remove", values=values)


def test_frequencies_of_the_power_lines_are_removed():
    band = [1, 10, 49.5, 60, 100, 149, 200, 270, 300]
    line, _ = make_line(np.array(band, dtype=float))
    work = after(line, "spectral_mains")
    assert list(work.data_.frequency) == [1, 10, 60, 270, 300]
    work = after(line, "spectral_mains", mains="60", multiples=1)
    assert 60 not in work.data_.frequency
    assert len(work.data_.frequency) == 8
    work = after(line, "spectral_mains", width=0)
    assert 49.5 in work.data_.frequency


def test_frequencies_of_recordings_are_removed(recordings):
    work = after(recordings, "frequencies", high=0.7)
    data = work.data_
    assert data.frequency[-1] <= 0.7
    assert data.shots[0].voltage.shape == (8, 12, 11)
    assert work.table_["phase"].median() == pytest.approx(-15, abs=2)
    work.apply("spectral_remove", values="0.5")
    assert 0.5 not in work.data_.frequency
    with pytest.raises(ValidationError, match="SSIP needs 8"):
        work.apply("frequencies", high=0.3)


# Spectra
def test_spectra_with_noise_are_rejected(clean):
    line, _ = clean
    rng = np.random.default_rng(1)
    bad = np.arange(len(line)) % 20 == 3
    phase = line.phase
    phase[bad] += rng.normal(0, 10, (bad.sum(), len(BAND)))
    work = after(change(line, phase=phase), "spectral_rough")
    lost = ~work.table_["use"].to_numpy()
    assert lost[bad].mean() >= 0.9
    assert lost[~bad].mean() <= 0.02


def test_phases_without_their_amplitude_are_rejected(clean):
    line, _ = clean
    bad = np.arange(len(line)) % 20 == 3
    phase = line.phase - 80.0 * bad[:, None]
    work = after(change(line, phase=phase), "spectral_amplitude")
    lost = ~work.table_["use"].to_numpy()
    assert lost[bad].mean() >= 0.9
    assert lost[~bad].mean() <= 0.02


def test_spikes_are_found_and_replaced(clean):
    line, true = clean
    rng = np.random.default_rng(1)
    shape = true.shape
    phase, size = line.phase, line.resistance
    here = rng.random(shape) < 0.02
    there = rng.random(shape) < 0.02
    side = rng.choice([-1, 1], shape)
    bad = change(
        line,
        phase=phase + 25 * side * here,
        size=size * np.where(there, 1.2, 1),
    )
    data = after(bad, "spectral_spikes").data_
    found = data.phase != bad.phase
    assert found[here].mean() >= 0.85
    assert found[~here].mean() <= 0.005
    left = np.abs(data.phase - true)[here & found]
    assert np.median(left) < 1.5
    found = data.resistance != bad.resistance
    assert found[there].mean() >= 0.85
    assert found[~there].mean() <= 0.005
    left = np.abs(data.resistance / size - 1)[there & found]
    assert np.median(left) < 0.01
    only = after(bad, "spectral_spikes", column="phase").data_
    np.testing.assert_allclose(only.resistance, bad.resistance)
    work = after(bad, "spectral_spikes", action="reject")
    np.testing.assert_allclose(work.work_.spectra["phase"], bad.phase)
    lines = (here | there).any(axis=1)
    assert (~work.table_["use"])[lines].mean() >= 0.85


@pytest.mark.parametrize("size", [30.0, 200.0, -60.0])
def test_the_coupling_is_removed(clean, size):
    line, true = clean
    added = size * BAND / BAND[-1]
    work = after(
        change(line, phase=line.phase + added), "spectral_coupling"
    )
    left = np.abs(work.data_.phase - true)
    assert np.median(left[:, -1]) < 1.5
    assert np.percentile(left[:, -1], 90) < 10
    assert np.median(left) < 0.5


def test_the_coupling_waits_for_a_proof(clean):
    line, _ = clean
    work = after(line, "spectral_coupling")
    assert work.history_["changed"][0] <= 0.05 * len(line)
    work = after(line, "spectral_coupling", sure=0)
    assert work.history_["changed"][0] > 0.5 * len(line)
    turned = change(line, phase=-line.phase)
    with pytest.raises(ValidationError, match="spectral_sign"):
        after(turned, "spectral_coupling")


def test_no_coupling_changes_nothing():
    line, _ = make_line(noise=0)
    flat = change(line, phase=np.full(line.phase.shape, -5.0))
    work = after(flat, "spectral_coupling", sure=1e6)
    assert "No clear coupling" in work.history_["note"][0]
    np.testing.assert_array_equal(work.data_.phase, flat.phase)


def test_the_sign_is_found(clean):
    line, _ = clean
    phase = line.phase
    good = after(line, "spectral_sign")
    np.testing.assert_allclose(good.data_.phase, phase)
    turned = change(line, phase=-phase)
    work = after(turned, "spectral_sign")
    np.testing.assert_allclose(work.data_.phase, phase)
    work = after(turned, "spectral_sign", turn="never")
    np.testing.assert_allclose(work.data_.phase, -phase)
    half = phase.copy()
    half[4] += 1000 * np.pi
    half[7] -= 1000 * np.pi
    work = after(change(line, phase=half), "spectral_sign")
    np.testing.assert_allclose(work.data_.phase, phase, atol=1e-9)
    assert "2 spectra" in work.history_["note"][0]


def test_a_shift_is_added(clean, recordings):
    line, _ = clean
    work = after(line, "spectral_shift", phase=-3, delay=0.01)
    added = -3 + 2 * np.pi * BAND * 0.01
    np.testing.assert_allclose(work.data_.phase, line.phase + added)
    with pytest.raises(ValidationError, match="phase or a delay"):
        after(line, "spectral_shift")
    before = recordings.shots[0].voltage
    data = after(recordings, "spectral_shift", phase=100).data_
    turn = np.angle(data.shots[0].voltage / before)
    np.testing.assert_allclose(turn, 0.1)


def test_smoothing_comes_closer_to_the_truth(clean):
    line, true = clean

    def error(phase):
        return np.sqrt(np.median((phase - true) ** 2))

    full = after(line, "spectral_smooth").data_.phase
    half = after(line, "spectral_smooth", strength=50).data_.phase
    none = after(line, "spectral_smooth", strength=0).data_.phase
    assert error(full) < 0.75 * error(line.phase)
    np.testing.assert_allclose(half, (full + line.phase) / 2)
    np.testing.assert_allclose(none, line.phase)


def test_the_errors_are_honest(clean):
    line, true = clean
    work = after(line, "spectral_errors", least=0, percent=0)
    error = work.data_.phase_error
    assert np.median(error) == pytest.approx(NOISE, rel=0.2)
    inside = np.abs(line.phase - true) < 1.96 * error
    assert 0.92 <= inside.mean() <= 1
    # A bad spectrum gets a larger error than the others.
    phase = line.phase
    phase[5] += np.random.default_rng(0).normal(0, 10, len(BAND))
    work = after(change(line, phase=phase), "spectral_errors")
    error = work.data_.phase_error
    assert error[5].min() > 5 * np.median(error)
    assert work.history_["note"][0].endswith("mrad.")
    options = {"least": 0, "percent": 0, "jumps": False}
    with pytest.raises(ValidationError, match="can not be 0"):
        after(line, "spectral_errors", **options)


def test_few_frequencies(clean):
    line, _ = make_line(np.array([0.1, 1, 10]))
    work = after(line, "spectral_amplitude")
    assert work.n_rejected_ <= 0.02 * len(line)
    assert after(line, "spectral_errors").data_.phase_error.min() > 0
    for step in (SPECTRA[0], *SPECTRA[2:4]):
        with pytest.raises(ValidationError, match="have 3"):
            after(line, step)
    two = after(line, "frequencies", low=1)
    assert two.apply("spectral_errors").data_.phase_error.min() > 0
    with pytest.raises(ValidationError, match="needs 3"):
        two.apply("spectral_amplitude")


def test_the_steps_lead_to_a_section():
    """All together, and the inversion reads the result."""
    plan = wx.make_survey("wenner", n_electrodes=16)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = wx.SpectralGround2D(mesh, 100.0, 0.1, 0.1, 0.5)
    line = ground.simulate(
        plan, np.geomspace(0.1, 100, 7), random_state=0
    )
    added = 40 * line.frequency / 100
    steps = ["spectral_sign", *SPECTRA]
    work = wx.DataProcessor(steps).fit(
        change(line, phase=-(line.phase + added))
    )
    assert work.recipe()[0] == ("spectral_sign", {"turn": "found"})
    model = wx.SIP(max_iter=3).fit(work.data_)
    found = np.median(model.section_["phase"])
    true = np.median(line.phase)
    assert found == pytest.approx(true, rel=0.15)


# Recordings
def test_large_errors_are_rejected(recordings):
    rng = np.random.default_rng(1)
    shots = list(recordings.shots)
    voltage = shots[2].voltage.copy()
    usual = np.abs(voltage[5]).mean()
    voltage[5] += usual * rng.normal(0, 1, voltage[5].shape)
    shots[2] = replace(shots[2], voltage=voltage)
    bad = SpreadSpectrumSurvey(shots)
    work = after(bad, "recordings_errors")
    lost = work.table_[~work.table_["use"]]
    assert list(lost["a"]) == [20] and list(lost["m"]) == [90]
    assert work.data_.shots[2].voltage.shape[0] == 7


def test_strong_coupling_is_rejected():
    shots = list(make_recordings(coupling=50.0).shots)
    shots[3] = make_recordings(coupling=500.0).shots[3]
    work = after(SpreadSpectrumSurvey(shots), "recordings_coupling")
    lost = work.table_[~work.table_["use"]]
    assert set(lost["a"]) == {30} and len(lost) == 8
    assert "usual coupling is 50" in work.history_["note"][0]


def test_a_weak_shot_is_rejected(recordings):
    shots = list(recordings.shots)
    weak = replace(
        shots[1],
        current=shots[1].current / 50,
        voltage=shots[1].voltage / 50,
    )
    # Its place has no other shot: the rows stay, as rejected.
    alone = SpreadSpectrumSurvey([shots[0], weak, *shots[2:]])
    work = after(alone, "recordings_current")
    lost = work.table_[~work.table_["use"]]
    assert len(work.table_) == 48 and set(lost["a"]) == {10}
    assert len(work.data_.shots) == 5
    # Another shot is at the same place: only the weak one leaves.
    work = after(
        SpreadSpectrumSurvey([*shots, weak]), "recordings_current"
    )
    assert work.n_rejected_ == 0 and len(work.data_.shots) == 6


def test_first_and_last_repeats(recordings):
    work = after(recordings, "recordings_ends", first=2, last=1)
    shot, old = work.data_.shots[0], recordings.shots[0]
    np.testing.assert_array_equal(shot.current, old.current[2:-1])
    np.testing.assert_array_equal(shot.voltage, old.voltage[:, 2:-1])
    work = after(recordings, "recordings_ends", first=10)
    assert "6 short shot(s)" in work.history_["note"][0]
    assert len(work.data_.shots[0].current) == 12


def test_repeats_that_disagree(recordings):
    rng = np.random.default_rng(1)
    shots = list(recordings.shots)
    for i, repeat in ((0, 3), (0, 7), (4, 11)):
        voltage = shots[i].voltage.copy()
        noise = rng.normal(0, 0.05, (2, *voltage[:, 0].shape))
        size = np.abs(voltage[:, 0])
        voltage[:, repeat] += size * (noise[0] + 1j * noise[1])
        shots[i] = replace(shots[i], voltage=voltage)
    work = after(SpreadSpectrumSurvey(shots), "recordings_repeats")
    kept = [len(shot.current) for shot in work.data_.shots]
    assert kept == [10, 12, 12, 12, 11, 12]
    assert work.history_["note"][0].startswith("3 of 72")
