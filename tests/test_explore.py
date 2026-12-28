"""How sure a section is."""

import matplotlib
import numpy as np
import pytest

import watex as wx
from watex.exceptions import NotFittedError, ValidationError
from watex.inversion import _ensemble, explore_smooth

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def line():
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=20, separations=range(1, 7)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    zone = mesh.box(x=(40, 60), depth=(3, 10))
    rho, part = mesh.fill(300), mesh.fill(5)
    rho[zone], part[zone] = 40, 60
    ground = wx.Ground2D(mesh, rho, chargeability=part)
    return ground.simulate(plan, random_state=0)


@pytest.fixture(scope="module")
def explored(line):
    return wx.IP().fit(line).explore(20, random_state=0)


def straight_problem():
    """A problem whose answer is known exactly."""
    random = np.random.default_rng(3)
    links = np.zeros((7, 6))
    pairs = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
    for row, (a, b) in enumerate(pairs):
        links[row, a], links[row, b] = -1, 1
    matrix = random.normal(size=(40, 6))
    truth = np.array([0.1, 0.2, 0.1, 1.0, 1.1, 0.9])
    error = np.full(40, 0.5)
    observed = matrix @ truth + random.normal(size=40) * error
    return matrix, observed, error, links


def test_a_straight_problem_has_the_exact_answer(monkeypatch):
    matrix, observed, error, links = straight_problem()
    monkeypatch.setattr(_ensemble, "_SIDEWAYS", [3.0])
    monkeypatch.setattr(_ensemble, "_DOWNWARDS", [0.5])
    found = explore_smooth(
        lambda model: matrix @ model,
        lambda model: (matrix @ model, matrix),
        observed,
        error=error,
        links=links,
        columns=3,
        start=np.zeros(6),
        model=np.zeros(6),
        count=4000,
        random=np.random.default_rng(0),
    )
    slope = matrix / error[:, None]
    amount = np.array([3, 3, 3, 3, 0.5, 0.5, 0.5])
    known = (links.T * amount) @ links
    known += np.eye(6) / _ensemble._FAR**2 / 3
    cover = np.linalg.inv(slope.T @ slope + known)
    size = np.sqrt(np.diag(cover))
    best = cover @ slope.T @ (observed / error)
    np.testing.assert_allclose(found.center, best, atol=0.02)
    assert (np.abs(found.models.mean(0) - best) < size / 10).all()
    np.testing.assert_allclose(found.models.std(0), size, rtol=0.05)


def test_the_sections_explain_the_data(line, explored):
    count, blocks = explored.sections_.shape
    assert (count, blocks) == (20, len(explored.section_))
    cell = explored.blocks_.cell
    for rho in explored.sections_[:3]:
        answer = explored._solver.response(rho[cell])
        left = np.log(answer / explored.measured_) / 0.03
        assert np.sqrt(np.mean(left**2)) < 1.5


def test_the_intervals_hold_the_zone(explored):
    table = explored.section_
    assert (table["low"] <= table["median"]).all()
    assert (table["median"] <= table["high"]).all()
    zone = explored.zone(x=(42, 58), depth=(4, 9))
    assert zone["low"] < 60 and zone["high"] < 150
    beside = explored.zone(x=(10, 30), depth=(2, 6))
    assert beside["low"] < 330 and beside["high"] > 300


def test_chance_of_a_value(explored):
    low, high = explored.chance(below=100), explored.chance(above=100)
    np.testing.assert_allclose(low + high, 1)
    table = explored.section_
    inside = table["x"].between(45, 55) & table["depth"].between(4, 8)
    assert low[inside].mean() > 0.6
    assert low[table["x"].between(10, 25)].mean() < 0.2
    both = explored.chance(above=50, below=100)
    assert (both <= low).all()


def test_the_polarization_too(explored):
    zone = explored.zone((42, 58), (4, 9), value="chargeability")
    assert 25 < zone["low"] < zone["high"] < 90
    table = explored.section_
    assert (table["ip_low"] <= table["ip_high"]).all()
    strong = explored.chance(above=20, value="chargeability")
    best = strong.idxmax()
    assert 40 < table["x"][best] < 60


def test_a_phase_keeps_its_sign():
    plan = wx.make_survey("wenner", n_electrodes=16)
    mesh = wx.Mesh2D.from_survey(plan)
    part = mesh.fill(-3)
    part[mesh.box(x=(30, 50), depth=(2, 10))] = -40
    line = wx.Ground2D(mesh, 100, phase=part).simulate(
        plan, random_state=0
    )
    ip = wx.IP().fit(line).explore(20, random_state=0)
    zone = ip.zone((32, 48), (3, 9), value="phase")
    assert zone["high"] < zone["low"] < 0
    assert ip.chance(above=15, value="phase").max() > 0.9


def test_plots(explored):
    figure = explored.plot(["low", "high", "uncertainty", "ip_high"])
    assert len(figure.axes) >= 4
    ax = explored.plot_chance(below=100, title="Line 1")
    assert "below 100 ohm.m" in ax.get_title(loc="left")
    explored.plot_chance(above=5, below=20, value="chargeability")
    matplotlib.pyplot.close("all")


def test_the_same_seed_gives_the_same_sections(line, explored):
    again = wx.IP().fit(line).explore(20, random_state=0)
    np.testing.assert_allclose(again.sections_, explored.sections_)


def test_explore_comes_first(line):
    ert = wx.ERT()
    with pytest.raises(NotFittedError):
        ert.explore()
    ert.fit(line)
    with pytest.raises(NotFittedError, match="explore"):
        ert.chance(above=10)
    with pytest.raises(NotFittedError, match="explore"):
        ert.plot("low")


def test_a_new_fit_forgets_the_sections(line):
    ert = wx.ERT().fit(line).explore(20, random_state=0)
    ert.fit(line)
    with pytest.raises(NotFittedError):
        ert.zone((0, 50), (0, 5))


def test_wrong_questions(explored):
    with pytest.raises(ValidationError, match="from 20"):
        explored.explore(5)
    with pytest.raises(ValidationError, match="above"):
        explored.chance()
    with pytest.raises(ValidationError, match="no block"):
        explored.zone((500, 600), (0, 5))
    with pytest.raises(ValidationError):
        explored.chance(above=1, value="phase")


def test_the_range_holds_both_beliefs(monkeypatch):
    """Two rows that the data hardly separate, as in real ground."""
    links = np.zeros((4, 4))
    for row, (a, b) in enumerate([(0, 1), (2, 3), (0, 2), (1, 3)]):
        links[row, a], links[row, b] = -1, 1
    # The sum of both rows is well known, and their difference is
    # read with a mistake of 6 times its error.
    matrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1]],
        dtype=float,
    )
    observed = np.array([2.0, 2.0, 6.0, 6.0])

    def explore():
        return explore_smooth(
            lambda model: matrix @ model,
            lambda model: (matrix @ model, matrix),
            observed,
            error=np.array([0.1, 0.1, 1.0, 1.0]),
            links=links,
            columns=2,
            start=np.ones(4),
            model=np.ones(4),
            count=200,
            random=np.random.default_rng(0),
        )

    both = explore()
    assert both.span == (2.5, 50, 97.5)
    monkeypatch.setattr(_ensemble, "_ALIKE", 1e9)
    one = explore()
    assert one.span == (5, 50, 95)
    assert len(both.models) == len(one.models) == 200
    low, high = np.percentile(both.models[:, 0], both.span[::2])
    before = np.percentile(one.models[:, 0], one.span[::2])
    # The best model of the data alone stays inside.
    assert low < one.center[0] < high
    # So do the sections where both rows are alike.
    assert low < before[0]


def test_an_unsure_physics_makes_a_wider_range():
    """The data are read with a scale that is known to 30 percent."""
    matrix, observed, error, links = straight_problem()
    scales = np.random.default_rng(5).normal(1, 0.3, 200).clip(0.3)

    def explain(scale):
        return (
            lambda model: scale * matrix @ model,
            lambda model: (scale * matrix @ model, scale * matrix),
        )

    def explore(vary):
        return explore_smooth(
            *explain(1),
            observed,
            error=error,
            links=links,
            columns=3,
            start=np.zeros(6),
            model=np.zeros(6),
            count=200,
            random=np.random.default_rng(0),
            vary=vary,
        ).models

    sure = explore(None)
    unsure = explore(lambda number: explain(scales[number]))
    assert unsure[:, 4].std() > 1.5 * sure[:, 4].std()
    # A larger scale needs a smaller model.
    assert np.corrcoef(scales, unsure[:, 4])[0, 1] < -0.8


def test_each_polarization_fits_with_its_own_resistivity(explored):
    cell = explored.blocks_.cell
    observed = explored.survey_.data["chargeability"].to_numpy()

    def differ(rho, part):
        _, change = explored._solver.sensitivity(rho[cell], cell)
        return np.sqrt(np.mean((change @ part - observed) ** 2))

    rows = range(5)
    own = [
        differ(explored.sections_[i], explored.ip_sections_[i])
        for i in rows
    ]
    others = [
        differ(explored.sections_[i + 5], explored.ip_sections_[i])
        for i in rows
    ]
    assert np.mean(own) < np.mean(others)
