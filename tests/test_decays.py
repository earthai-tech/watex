"""The decay of the voltage after the current stops."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError
from watex.io._syscal import _RECORD
from watex.survey._operation import find_windows

matplotlib.use("Agg")
WIDTH = np.array([40.0, 40, 40, 80, 80, 80, 160, 160, 160, 160])
DELAY = 60.0
END = DELAY + np.cumsum(WIDTH)
TIME = END - WIDTH / 2
NAMES = [
    f"decay_{a:g}_{b:g}" for a, b in zip(END - WIDTH, END, strict=True)
]


def curves(size):
    """Decays as the square root of the time, with these means."""
    shape = TIME**-0.5
    shape = shape / np.average(shape, weights=WIDTH)
    return np.outer(size, shape)


@pytest.fixture
def line():
    """A line with IP, 2 noisy curves and 1 that rises."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=16)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, m = mesh.fill(300), mesh.fill(8)
    m[mesh.box(x=(30, 50), depth=(2, 10))] = 40
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    table = ground.simulate(plan, random_state=0).to_frame()
    random = np.random.default_rng(0)
    value = curves(table["chargeability"].to_numpy())
    value *= 1 + 0.01 * random.normal(size=value.shape)
    value[[5, 20]] *= 1 + random.normal(size=(2, len(TIME)))
    value[33] = value[33, ::-1]
    return table.assign(**dict(zip(NAMES, value.T, strict=True)))


def test_windows_follow_the_line(line):
    survey = wx.read_ert(line)
    windows = find_windows(survey.data)
    assert list(windows.index) == NAMES
    assert windows["end"].tolist() == END.tolist()
    half = survey.select(np.arange(10)).to_frame()
    assert half[NAMES].equals(line[NAMES][:10])
    moved = survey.with_topography(
        pd.DataFrame({"x": [0, 80], "elevation": [0, 9]})
    )
    assert set(NAMES) <= set(moved.data)


def test_irregular_curves_are_rejected(line):
    data = wx.DataProcessor().fit(line).apply("decay_shape")
    lost = np.flatnonzero(~data.table_["use"])
    assert set(lost) >= {5, 20, 33}
    assert len(lost) == 3
    kept = (
        wx.DataProcessor().fit(line).apply("decay_shape", rising=False)
    )
    assert kept.table_["use"][33]


def test_chargeability_of_chosen_windows(line):
    whole = wx.DataProcessor().fit(line).apply("decay_window").table_
    good = np.setdiff1d(np.arange(len(line)), [5, 20, 33])
    assert np.allclose(
        whole["chargeability"][good],
        line["chargeability"][good],
        rtol=0.03,
    )
    late = (
        wx.DataProcessor()
        .fit(line)
        .apply("decay_window", start=100, end=420)
    )
    late = late.table_["chargeability"]
    names = NAMES[1:6]
    expected = np.average(line[names], axis=1, weights=WIDTH[1:6])
    assert np.allclose(late, expected)
    with pytest.raises(ValidationError, match="go from 60 to 1060"):
        wx.DataProcessor().fit(line).apply("decay_window", start=5000)


def test_steps_are_only_for_decays(line):
    plain = line.drop(columns=NAMES[4:])
    data = wx.DataProcessor().fit(plain)
    assert "decay_shape" not in data.available().index
    with pytest.raises(ValidationError):
        data.apply("decay_shape")


def test_sign_changes_the_curves_too(line):
    wrong = line.copy()
    wrong[["chargeability", *NAMES]] *= -1
    data = wx.DataProcessor().fit(wrong).apply("ip_sign").table_
    assert np.allclose(data[NAMES], line[NAMES])


def test_figure_and_table(line):
    stats = wx.DataStatistics().fit(line)
    table = stats.table("decay_windows")
    assert table["start_ms"].tolist() == (END - WIDTH).tolist()
    assert (table["noise_percent"] < 5).all()
    for relative in (True, False):
        (ax,) = np.atleast_1d(stats.plot("decays", relative=relative))
        assert ax.get_xscale() == "log"


def write_syscal(path, line, *, polarized=True):
    data = np.zeros(len(line), _RECORD)
    data["x"] = line[list("abmn")]
    data["resistivity"], data["delay"] = line["resistivity"], DELAY
    data["current"], data["voltage"] = 100, 100 * line["resistance"]
    data["width"][:, : len(WIDTH)] = WIDTH
    data["date"] = 46000.25
    if polarized:
        data["chargeability"] = line["chargeability"]
        data["window"][:, : len(WIDTH)] = line[NAMES]
    header = b"\0\0\x02\0SYSCAL Pro at 01/01/2026 08:00:00"
    path.write_bytes(header.ljust(1029, b"\0") + data.tobytes())
    return path


def test_curves_of_a_syscal(tmp_path, line):
    path = write_syscal(tmp_path / "ip.bin", line)
    field = wx.read_syscal(path)
    assert np.allclose(field[NAMES], line[NAMES], rtol=1e-5)
    survey = wx.read_ert(path)
    assert np.allclose(survey.data[NAMES], line[NAMES], rtol=1e-5)
    # Without IP the instrument writes the widths alone.
    path = write_syscal(tmp_path / "ert.bin", line, polarized=False)
    assert find_windows(wx.read_syscal(path)).empty


@pytest.fixture(scope="module")
def noisy():
    """A line measured three times, with a poor IP and a good rho."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=2)
    mesh = wx.Mesh2D.from_survey(plan)
    m = mesh.fill(5.0)
    m[mesh.box(x=(14, 24), depth=(1, 4))] = 30
    ground = wx.Ground2D(mesh, mesh.fill(20.0), chargeability=m)
    table = ground.simulate(plan, random_state=0).to_frame()
    table = table.loc[table.index.repeat(3)].reset_index(drop=True)
    random = np.random.default_rng(1)
    size = 0.03 / table["resistance"].abs().to_numpy()
    size *= np.exp(random.normal(0, 0.8, len(table)))
    ends = np.arange(320, 1921, 80)
    wave = random.normal(size=len(table)) * size
    curves = {}
    for end in ends:
        fall = table["chargeability"] * (end / 1000) ** -0.6
        own = random.normal(size=len(table)) * size / 1.4
        curves[f"decay_{end - 80}_{end}"] = fall + wave + own
    table = table.assign(**curves)
    table["true"] = table["chargeability"]
    table["chargeability"] = table[list(curves)].mean(axis=1)
    return table


def test_poor_ip_counts_less_and_the_resistivity_stays(noisy):
    first = wx.DataProcessor().fit(noisy)
    data = first.apply("ip_errors").apply("average_repeats").data_
    plain = first.reset().apply("average_repeats").data_
    assert len(data) == len(noisy) / 3 == len(plain)
    true = noisy["true"].to_numpy()[::3]
    true = true * np.mean((np.arange(320, 1921, 80) / 1000) ** -0.6)

    def miss(survey):
        away = np.abs(survey.data["chargeability"].to_numpy() - true)
        return float(np.mean(away))

    assert miss(data) < 0.7 * miss(plain)
    known = data.data["chargeability_error"]
    away = np.abs(data.data["chargeability"].to_numpy() - true)
    # The errors are of the right size.
    assert 0.5 < np.median(away / known) / 0.67 < 2
    good = wx.IP().fit(data).section_
    poor = wx.IP().fit(plain).section_

    def ratio(section):
        middle = section["x"].between(15, 23)
        middle &= section["depth"].between(1.2, 3)
        side = section["x"].between(28, 36) & (section["depth"] < 3)
        value = section["chargeability"]
        return value[middle].median() / value[side].median()

    assert abs(np.log(ratio(good) / 6)) < abs(np.log(ratio(poor) / 6))


def test_extreme_chargeability_is_said():
    from watex.geophysics.ip._section import _warn_extreme

    log = []
    good = -np.log1p(-np.array([5.0, 20.0]) / 1000)
    _warn_extreme(np.array([6.0, 90.0]), good, "chargeability", log)
    assert not log
    _warn_extreme(np.array([6.0, 400.0]), good, "chargeability", log)
    assert "reaches 400 mV/V" in log[0] and "(0, 40)" in log[0]


@pytest.mark.parametrize(
    "name", ["phase_error", "chargeability_error"]
)
def test_errors_can_be_drawn(line, name):
    survey = wx.read_ert(line.assign(**{name: 0.5}))
    assert survey.plot(name) is not None
