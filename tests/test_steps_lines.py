"""The steps for lines, on clean data and on known errors."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError
from watex.processing._work import STEPS
from watex.survey import Shot, SpreadSpectrumSurvey

POLES = ["a", "b", "m", "n"]
#: Steps that must leave good data as they are.
SAFE = (
    "geometry",
    "negative",
    "line_spikes",
    "bad_electrodes",
    "reciprocals",
    "ip_spikes",
    "ip_sign",
    "exchange_sign",
    "average_repeats",
)


def make_line(array="dipole_dipole", rock="clay"):
    """Return exact measurements over a known ground."""
    plan = wx.make_survey(array, n_electrodes=30)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, m = mesh.fill(200.0), mesh.fill(5.0)
    if rock == "clay":
        body = mesh.box(x=(50, 90), depth=(3, 14))
        rho[body], m[body] = 20, 50
    elif rock == "layers":
        rho[mesh.box(depth=(0, 4))] = 60
        rho[mesh.box(depth=(4, 1e4))] = 2000
    elif rock == "dike":
        rho[mesh.box(x=(70, 80))] = 3000
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    line = ground.simulate(
        plan, noise=0, chargeability_noise=0.5, random_state=0
    )
    return line.to_frame().drop(columns="resistivity")


@pytest.fixture(scope="module")
def exact():
    return make_line()


@pytest.fixture
def field(exact):
    """The line with a noise of 2 percent."""
    random = np.random.default_rng(0)
    noise = 1 + 0.02 * random.normal(size=len(exact))
    return exact.assign(resistance=exact["resistance"] * noise)


def run(data, step, **options):
    return wx.DataProcessor().fit(data).apply(step, **options)


def with_reciprocals(table, noise=0.0, floor=0.0):
    """Add the same measurements with AB and MN exchanged."""
    other = table.rename(
        columns={"a": "m", "b": "n", "m": "a", "n": "b"}
    )
    both = pd.concat([table, other], ignore_index=True)
    size = both["resistance"].abs()
    random = np.random.default_rng(1).normal(size=len(both))
    both["resistance"] *= 1 + random * (noise + floor / size)
    return both


@pytest.mark.parametrize("rock", ["clay", "layers", "dike"])
@pytest.mark.parametrize(
    "array", ["dipole_dipole", "wenner", "schlumberger"]
)
def test_good_data_stay(array, rock):
    line = make_line(array, rock)
    random = np.random.default_rng(2)
    line["resistance"] *= 1 + 0.02 * random.normal(size=len(line))
    before = wx.DataProcessor().fit(line)
    for name in SAFE:
        work = run(line, name)
        # A dike to the surface looks a little like wrong values.
        part = 0.03 if rock == "dike" else 0.02
        assert work.n_rejected_ <= part * len(line), name
        pd.testing.assert_frame_equal(
            work.table_.drop(columns="use"),
            before.table_.drop(columns="use"),
        )


def test_spikes_are_found(exact):
    found = false = 0
    for seed in range(5):
        random = np.random.default_rng(seed)
        noise = 1 + 0.02 * random.normal(size=len(exact))
        bad = random.choice(len(exact), 15, replace=False)
        noise[bad] *= np.exp(random.choice([-1.0, 1.0], 15))
        line = exact.assign(resistance=exact["resistance"] * noise)
        lost = ~run(line, "line_spikes").table_["use"].to_numpy()
        found += lost[bad].sum()
        false += np.delete(lost, bad).sum()
    assert found >= 0.75 * 5 * 15
    assert false <= 0.02 * 5 * len(exact)


@pytest.mark.parametrize("share", [0.01, 0.03])
def test_very_large_errors_side_by_side(field, share):
    """Values 100 times too large, or negative, in pairs."""
    random = np.random.default_rng(6)
    place = wx.read_ert(field).pseudo_position().to_numpy()
    first = random.choice(len(field), int(share * len(field) / 2) + 1)
    gap = np.linalg.norm(place[first][:, None] - place, axis=2)
    bad = np.unique(np.argsort(gap, axis=1)[:, :2])
    factor = 100 * random.choice([1, 1, -1], len(bad))
    field.loc[bad, "resistance"] *= factor
    work = run(field, "negative").apply("line_spikes")
    lost = ~work.table_["use"].to_numpy()
    assert lost[bad].mean() >= 0.9
    assert np.delete(lost, bad).mean() <= 0.02


def test_huge_errors_at_the_end_of_the_line(field):
    """Seen on a real line: a noisy end hid them."""
    line = wx.DataProcessor().fit(field).work_.survey()
    place = line.pseudo_position().to_numpy()
    order = np.argsort(place @ [1, 1])
    wrong = order[4:6]
    table = field.copy()
    resistance = table["resistance"].to_numpy(copy=True)
    random = np.random.default_rng(0)
    resistance[order[:20]] *= np.exp(random.normal(0, 1, 20))
    resistance[wrong] *= [60, 80]
    table["resistance"] = resistance
    use = run(table, "line_spikes").table_["use"].to_numpy()
    assert not use[wrong].any()


def test_the_usual_factor_follows_the_line(field):
    assert run(field, "geometry").n_rejected_ == 0
    large = field.assign(**{name: 200 * field[name] for name in POLES})
    assert run(large, "geometry").n_rejected_ == 0
    far = pd.DataFrame(
        {"a": [0.0], "b": 5.0, "m": 140.0, "n": 145.0}
    ).assign(resistance=0.001, chargeability=5.0)
    data = pd.concat([field, far], ignore_index=True)
    assert run(data, "geometry").n_rejected_ == 1


@pytest.mark.parametrize("name", ["chargeability", "phase"])
def test_spikes_of_the_polarization(exact, name):
    sign = -1 if name == "phase" else 1
    found = false = 0
    for seed in range(5):
        random = np.random.default_rng(seed)
        size = exact["chargeability"].to_numpy(copy=True)
        bad = random.choice(len(exact), 15, replace=False)
        size[bad] += 30 * random.choice([-1, 1], 15)
        line = exact.drop(columns="chargeability")
        work = run(line.assign(**{name: sign * size}), "ip_spikes")
        lost = ~work.table_["use"].to_numpy()
        found += lost[bad].sum()
        false += np.delete(lost, bad).sum()
    assert found >= 0.8 * 5 * 15
    assert false <= 0.02 * 5 * len(exact)


def test_negative_values(field):
    field.loc[[3, 8], "resistance"] *= -1
    work = run(field, "negative")
    assert list(np.flatnonzero(~work.table_["use"])) == [3, 8]
    turned = field.assign(resistance=-field["resistance"])
    note = run(turned, "negative").history_
    # Nothing would be left for the inversion, so it says what to do.
    assert "exchange_sign" in note["note"][0]


def test_exchange_sign(field):
    field.loc[[3, 8], "resistance"] *= -1
    work = run(field, "exchange_sign")
    assert (work.table_["resistivity"] > 0).all()
    work = run(field, "exchange_sign", which="all")
    assert (work.table_["resistivity"] > 0).sum() == 2


def test_bad_electrodes_are_found(field):
    places = field[POLES].to_numpy()
    mine = np.isin(places, [45, 100]).any(axis=1)
    noise = np.random.default_rng(4).normal(size=mine.sum())
    field.loc[mine, "resistance"] *= np.exp(0.5 * noise)
    work = run(field, "bad_electrodes")
    np.testing.assert_array_equal(~work.table_["use"], mine)
    assert "45, 100 m" in work.history_["note"][0]


def test_a_fracture_is_not_a_bad_electrode():
    """The largest gaps are at the electrode above it."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=40)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(2000.0)
    rho[mesh.box(depth=(0, 4))] = 60
    rho[mesh.box(x=(90, 100), depth=(4, 60))] = 50
    ground = wx.Ground2D(mesh, rho)
    for seed in range(3):
        line = ground.simulate(plan, random_state=seed)
        assert run(line, "bad_electrodes").n_rejected_ == 0


def test_electrodes_by_hand(field):
    work = run(field, "bad_electrodes", places="45; 100")
    kept = work.data_.to_frame()[POLES]
    assert not np.isin(kept, [45, 100]).any()
    for text, message in (
        ("47", "nearest is at 45"),
        ("a, 5", "with commas"),
    ):
        with pytest.raises(ValidationError, match=message):
            run(field, "bad_electrodes", places=text)


def test_ranges(field):
    kept = run(field, "distance_range", low=20, high=100).data_
    places = kept.to_frame()[POLES]
    assert places.min().min() == 20 and places.max().max() == 100
    middle = run(
        field, "distance_range", low=20, high=100, inside="middle"
    )
    assert middle.n_data_ > len(kept)
    assert middle.data_.pseudo_position()["x"].between(20, 100).all()
    kept = run(field, "depth_range", high=8).data_
    assert kept.pseudo_position()["depth"].max() <= 8
    for name in ("distance_range", "depth_range"):
        with pytest.raises(ValidationError, match="Give `low`"):
            run(field, name)
        with pytest.raises(ValidationError, match="less than"):
            run(field, name, low=30, high=20)


def test_a_far_electrode_is_never_outside():
    line = make_line("pole_dipole", "flat")
    work = run(line, "distance_range", low=0, high=1000)
    assert work.n_rejected_ == 0


def test_sums_are_left_out():
    line = make_line("pole_dipole", "flat")
    work = run(line, "independent")
    assert work.n_rejected_ > 0
    survey = wx.read_ert(line)
    assert work.n_data_ == len(survey.independent())
    # A rejected value does not count as a known one.
    first = wx.DataProcessor().fit(line)
    first.apply("distance_range", high=100)
    kept = first.data_
    first.apply("independent")
    assert first.n_data_ == len(kept.independent())


def test_reciprocals_that_disagree(field):
    both = with_reciprocals(field, noise=0.02)
    assert run(both, "reciprocals").n_rejected_ <= 0.02 * len(both)
    both.loc[7, "resistance"] *= 1.4
    lost = ~run(both, "reciprocals").table_["use"]
    assert lost[7] and lost[7 + len(field)]
    lost = ~run(both, "reciprocals", most=30).table_["use"]
    assert list(np.flatnonzero(lost)) == [7, 7 + len(field)]
    assert "no reciprocal" in run(field, "reciprocals").fit_log_[0]


def test_error_from_the_reciprocals(exact):
    both = with_reciprocals(exact, noise=0.02, floor=0.002)
    table = run(both, "reciprocal_errors").table_
    true = 0.02 + 0.002 / table["resistance"].abs()
    ratio = table["error"] / true
    assert 0.8 < ratio.min() and ratio.max() < 1.25
    # The larger error of the file stays, unless it is replaced.
    both["error"] = 0.5
    assert run(both, "reciprocal_errors").table_["error"].min() == 0.5
    table = run(both, "reciprocal_errors", known="replace").table_
    assert table["error"].median() < 0.1
    work = run(exact, "reciprocal_errors")
    assert "20 are needed" in work.fit_log_[0]
    assert "error" not in work.table_


def test_repeats_and_reciprocals_become_one(exact):
    both = with_reciprocals(exact, noise=0.03)
    # The same measurement, with M and N exchanged.
    turned = both.iloc[:50].rename(columns={"m": "n", "n": "m"})
    turned["resistance"] *= -1
    data = pd.concat([both, turned], ignore_index=True)
    work = run(data, "average_repeats")
    assert work.n_data_ == len(exact)
    table = work.table_
    ratio = table["resistance"] / exact["resistance"]
    assert np.std(ratio) == pytest.approx(0.03 / 2**0.5, rel=0.2)
    assert table["error"].median() == pytest.approx(0.03, rel=0.25)
    assert table["error"].min() > 0.02
    factor = work.data_.geometric_factor
    np.testing.assert_allclose(
        table["resistivity"], table["resistance"] * factor
    )
    apart = run(data, "average_repeats", reciprocals=False)
    assert apart.n_data_ == len(both)


def test_a_rejected_repeat_is_not_in_the_mean(exact):
    both = pd.concat([exact, exact.iloc[:2]], ignore_index=True)
    both.loc[len(exact), "resistance"] *= 10
    work = wx.DataProcessor().fit(both)
    work.apply("reject", rows=len(exact)).apply("average_repeats")
    assert work.n_data_ == len(exact) and work.n_rejected_ == 1
    np.testing.assert_allclose(
        work.data_.data["resistance"], exact["resistance"]
    )
    # Equal values say nothing about the error.
    assert "error" not in work.table_


def test_median_of_the_repeats(exact):
    data = pd.concat([exact] * 3, ignore_index=True)
    data.loc[0, "resistance"] *= 10
    work = run(data, "average_repeats", middle="median")
    np.testing.assert_allclose(
        work.table_["resistance"], exact["resistance"]
    )


def test_error_model(field):
    table = run(field, "error_model", percent=2, floor=0.001).table_
    size = table["resistance"].abs()
    np.testing.assert_allclose(table["error"], 0.02 + 0.001 / size)
    known = field.assign(error=0.05)
    assert run(known, "error_model").table_["error"].eq(0.05).all()
    table = run(known, "error_model", known="replace").table_
    np.testing.assert_allclose(table["error"], 0.03)


def test_largest_error(field):
    with pytest.raises(ValidationError, match="does not work"):
        run(field, "largest_error")
    field["error"] = 0.03
    field.loc[4, "error"] = 0.2
    work = run(field, "largest_error")
    assert list(np.flatnonzero(~work.table_["use"])) == [4]


def test_places_of_the_electrodes(field):
    hill = pd.DataFrame({"x": [0, 40, 145], "elevation": [0, 9, 2]})
    line = wx.read_ert(field, topography=hill)
    old = line.to_frame()

    data = run(line, "move_electrodes", by=10).data_
    assert data.electrodes["x"].min() == 10
    np.testing.assert_allclose(
        data.electrodes["elevation"], line.electrodes["elevation"]
    )
    np.testing.assert_allclose(
        data.data["resistivity"], old["resistivity"]
    )

    data = run(line, "reverse_line").data_
    np.testing.assert_allclose(
        data.electrodes["elevation"],
        line.electrodes["elevation"][::-1],
    )
    np.testing.assert_allclose(
        data.data["resistivity"], old["resistivity"]
    )

    flat = wx.read_ert(field)
    data = run(flat, "scale_electrodes", spacing=10).data_
    assert data.electrodes["x"].max() == 290
    np.testing.assert_allclose(
        data.data["resistivity"], 2 * flat.data["resistivity"]
    )
    same = run(flat, "scale_electrodes")
    assert same.history_["changed"][0] == 0


def test_one_electrode_at_another_place(field):
    work = run(field, "move_electrodes", by=1.5, only="45")
    places = work.data_.electrodes["x"].to_numpy()
    assert 46.5 in places and 45 not in places
    old = wx.read_ert(field).data
    np.testing.assert_allclose(
        work.table_["resistance"], old["resistance"]
    )
    here = (field[POLES] == 45).any(axis=1)
    changed = ~np.isclose(
        work.table_["resistivity"], old["resistivity"]
    )
    np.testing.assert_array_equal(changed, here)
    with pytest.raises(ValidationError, match="already an electrode"):
        run(field, "move_electrodes", by=5, only="45")


def test_sign_and_shift_of_the_polarization(field):
    right = field["chargeability"].to_numpy()
    turned = field.assign(chargeability=-right)
    work = run(turned, "ip_sign")
    np.testing.assert_allclose(work.table_["chargeability"], right)
    work.apply("ip_sign")
    np.testing.assert_allclose(work.table_["chargeability"], right)
    work.apply("ip_shift", by=2)
    np.testing.assert_allclose(work.table_["chargeability"], right + 2)
    phase = field.assign(phase=right).drop(columns="chargeability")
    work = run(phase, "ip_sign")
    np.testing.assert_allclose(work.table_["phase"], -right)
    with pytest.raises(ValidationError, match="no chargeability"):
        run(phase, "ip_shift", column="chargeability", by=1)


def test_limits_have_the_sense_of_the_polarization(field):
    size = field["chargeability"].to_numpy()
    phase = field.assign(phase=-size).drop(columns="chargeability")
    for data in (field, phase):
        work = run(data, "ip_limits", low=2, high=20)
        np.testing.assert_array_equal(
            work.table_["use"], (size >= 2) & (size <= 20)
        )
    with pytest.raises(ValidationError, match="Give `low`"):
        run(field, "ip_limits")


def test_ip_steps_need_a_polarization(field):
    plain = wx.DataProcessor().fit(field.drop(columns="chargeability"))
    assert not [n for n in plain.available().index if "ip_" in n]


def test_few_values_are_not_judged(field):
    few = field.iloc[:6]
    for name in ("line_spikes", "ip_spikes", "bad_electrodes"):
        assert run(few, name).n_rejected_ == 0


def make_spectral():
    plan = wx.make_survey("dipole_dipole", n_electrodes=14)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = wx.SpectralGround2D(mesh, 100.0, 0.1, 1.0, 0.5)
    return ground.simulate(plan, [0.1, 1, 10], random_state=0)


def make_recordings():
    """Three shots over a uniform ground."""
    turn = np.exp(1j * np.linspace(0, 6, 320)).reshape(20, 16)
    shots = []
    for a in (0.0, 10.0, 20.0):
        m = a + np.arange(20.0, 80, 10)
        factor = 2 * np.pi / (1 / (m - a) - 1 / (m + 10 - a))
        ratio = 100 / factor * np.exp(-0.01j)
        shots.append(
            Shot(
                name=f"shot{a:g}",
                a=a,
                b=np.inf,
                m=m,
                n=m + 10,
                frequency=np.arange(1, 17) / 8.0,
                current=2 * turn,
                voltage=ratio[:, None, None] * 2 * turn,
            )
        )
    return SpreadSpectrumSurvey(shots)


@pytest.mark.parametrize("make", [make_spectral, make_recordings])
def test_rejecting_steps_work_for_all_the_lines(make):
    data = make()
    options = {
        "distance_range": {"high": 60},
        "depth_range": {"high": 20},
        "ip_limits": {"high": 500},
        "bad_electrodes": {"places": "10"},
    }
    tried = 0
    for name, one in STEPS.items():
        mine = one.run.__module__.startswith("watex.processing._lines")
        if not mine or one.group != "Reject":
            continue
        work = wx.DataProcessor().fit(data)
        if one.fits(work.work_):
            work.apply(name, **options.get(name, {}))
            assert work.data_ is not None
            tried += 1
    assert tried >= 9


def test_places_of_a_line_at_several_frequencies():
    data = make_spectral()
    work = run(data, "reverse_line").apply("move_electrodes", by=5)
    np.testing.assert_allclose(work.data_.phase, data.phase)
    assert work.data_.surveys[0].electrodes["x"].min() == 5


def test_the_ground_is_better_after_the_steps():
    """The purpose: a section closer to the true ground."""
    line = make_line("wenner", "flat")
    mine = (line[POLES] == 65).any(axis=1)
    noise = np.random.default_rng(5).normal(size=mine.sum())
    line.loc[mine, "resistance"] *= np.exp(0.6 * noise)
    work = run(line, "bad_electrodes").apply("line_spikes")
    gaps = []
    for data in (line, work.data_):
        section = wx.ERT(max_iter=30).fit(data).section_
        gap = np.log(section["resistivity"] / 200).abs()
        gaps.append(gap.median())
    assert gaps[1] < gaps[0] / 2
