"""Inversion of a site with electrodes in all directions."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import coo_array, csr_array
from scipy.sparse.linalg import splu

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward import SiteGrid
from watex.forward._dissect import GridMatrix
from watex.forward._volume import _find_corners, _leak, _stiffness
from watex.mesh import Mesh3D

BODY = wx.KnownVolume(
    20, easting=(10, 25), northing=(5, 15), depth=(2, 8)
)


@pytest.fixture(scope="module")
def plan():
    return wx.make_site_survey(rows=5, columns=8, spacing=5)


@pytest.fixture(scope="module")
def site(plan):
    ground = wx.Ground3D(200, zones=[BODY])
    return ground.simulate(plan, noise=0.01, random_state=0)


@pytest.fixture(scope="module")
def model(site):
    return wx.ERT3D(error=0.02, depth=15).fit(site)


def layers(plan, depth, top, below):
    """Return the exact resistances over two layers."""
    k = (below - top) / (below + top)
    n = np.arange(-400, 401)
    place = plan.points
    rows = plan.data[list("abmn")].to_numpy()

    def sees(i, j):
        away = np.linalg.norm(
            place[rows[:, i]] - place[rows[:, j]], axis=1
        )[:, None]
        some = k ** abs(n) / np.hypot(away, 2 * n * depth)
        return top / (2 * np.pi) * some.sum(axis=1)

    return sees(0, 2) - sees(0, 3) - sees(1, 2) + sees(1, 3)


def test_direct_solution_is_exact():
    rng = np.random.default_rng(0)
    place = rng.uniform(0, 30, (12, 2))
    mesh = Mesh3D.from_places(place, (3, 3), 9)
    corners = _find_corners(mesh)
    element = _stiffness(mesh.nodes[corners]) + _leak(
        mesh, place.mean(axis=0)
    )
    element *= rng.uniform(0.01, 1, len(element))[:, None, None]
    shape = tuple(n + 1 for n in mesh.shape)
    whole = coo_array(
        (
            element.ravel(),
            (
                np.repeat(corners, 8, axis=1).ravel(),
                np.tile(corners, (1, 8)).ravel(),
            ),
        )
    ).tocsc()
    right = np.zeros((len(mesh.nodes), 3))
    right[[40, 900, 2000], [0, 1, 2]] = 1
    matrix = GridMatrix(shape, corners)
    for threads in (1, 3):
        solve = matrix.factor(matrix.add(element), threads)
        found = solve.solve(csr_array(right))
        assert np.allclose(found, splu(whole).solve(right), rtol=1e-4)


def test_two_layers(plan):
    grid = SiteGrid(plan, levels=[5.0])
    rho = np.where(grid.mesh.centers[:, 2] < 5, 40.0, 400.0)
    found = grid.solver.measure(rho) * grid.factor
    exact = layers(plan, 5.0, 40, 400) * plan.geometric_factor
    away = np.abs(found / exact - 1)
    assert np.median(away) < 0.02 and away.max() < 0.07


def test_two_ways_to_the_derivatives_agree(plan, monkeypatch):
    grid = SiteGrid(plan)
    rho = np.where(grid.mesh.centers[:, 2] < 5, 40.0, 400.0)
    blocks = np.random.default_rng(0).integers(0, 50, len(rho))
    found = []
    for most, few in ((1000, 200), (0, 1000), (0, 0)):
        monkeypatch.setattr("watex.forward._volume._GATHER", most)
        monkeypatch.setattr("watex.forward._volume._SPARSE", few)
        found.append(grid.solver.sensitivity(rho, blocks, 50)[1])
    # In single precision, some processors differ by 2e-5.
    assert np.allclose(found[0], found[1], atol=5e-5)
    assert np.allclose(found[0], found[2], atol=5e-5)
    # The same change everywhere multiplies all by it.
    assert np.allclose(found[0].sum(axis=1), 1, atol=1e-4)


def test_parts_give_the_same_as_the_whole():
    plan = wx.make_site_survey(rows=3, columns=40, spacing=5)
    x, y = np.meshgrid(np.arange(-20, 221, 20.0), [-20, 0, 30.0])
    plan = plan.with_topography(
        pd.DataFrame(
            {
                "easting": x.ravel(),
                "northing": y.ravel(),
                "elevation": 5 * np.sin(x.ravel() / 25),
            }
        )
    )
    whole, split = SiteGrid(plan), SiteGrid(plan, part_size=70)
    assert split.parts > 1
    x, _, depth = whole.mesh.centers.T
    rho = np.where((x > 60) & (x < 90) & (depth > 2), 20.0, 200.0)
    one, two = (
        g.solver.measure(rho) * g.factor for g in (whole, split)
    )
    assert np.percentile(np.abs(two / one - 1), 95) < 0.005
    blocks = (x // 20).astype(int)
    blocks = np.unique(blocks, return_inverse=True)[1]
    one, two = (
        g.solver.sensitivity(rho, blocks, blocks.max() + 1)[1]
        for g in (whole, split)
    )
    assert np.abs(one - two).max() < 0.03


def test_electrodes_under_water(plan):
    wet = plan.with_water(20, depth=3)
    grid = SiteGrid(wet, cells=3)
    found = grid.solver.measure(np.full(grid.mesh.n_cells, 200.0))
    # The images of a layer, seen from its bottom.
    k = (200 - 20) / (200 + 20)
    n = np.arange(-400, 401)
    rows = wet.data[list("abmn")].to_numpy()
    place = wet.points[:, :2]

    def sees(i, j):
        away = np.linalg.norm(
            place[rows[:, i]] - place[rows[:, j]], axis=1
        )[:, None]
        some = k ** abs(n) * (
            1 / np.hypot(away, 6 * n) + 1 / np.hypot(away, 6 * (n + 1))
        )
        return 20 / (4 * np.pi) * some.sum(axis=1)

    exact = sees(0, 2) - sees(0, 3) - sees(1, 2) + sees(1, 3)
    away = np.abs(found / exact - 1)
    assert np.median(away) < 0.02 and away.max() < 0.08


def test_tank_agrees_with_its_images(plan):
    size = np.array([45.0, 30.0, 24.0])
    tank = plan.with_tank((-5, 40), (-5, 25), 12)
    grid = SiteGrid(tank, cells=3)
    assert grid.mesh.closed
    count = (14, 21, 26)
    i, j, k = np.meshgrid(
        *[np.arange(-n, n + 1) for n in count], indexing="ij"
    )
    shift = np.stack([2 * i * size[0], 2 * j * size[1], k * size[2]])
    # In a sphere, what is left out cancels.
    shift = shift[:, np.linalg.norm(shift, axis=0) < 620]
    place = plan.points[:, :2] + 5

    def sees(one, two):
        total = 0.0
        for x in (1, -1):
            for y in (1, -1):
                away = np.hypot(
                    np.hypot(
                        shift[0] + x * place[one, 0] - place[two, 0],
                        shift[1] + y * place[one, 1] - place[two, 1],
                    ),
                    shift[2],
                )
                total = total + 1 / away
        return total

    some = np.random.default_rng(0).choice(len(plan), 40, False)
    exact = [
        (sees(a, m) - sees(a, n) - sees(b, m) + sees(b, n)).sum()
        / (2 * np.pi)
        for a, b, m, n in plan.data[list("abmn")].to_numpy()[some]
    ]
    away = np.abs(grid.solver.uniform[some] / exact - 1)
    assert np.median(away) < 0.03


def test_casing_agrees_with_its_formula(plan):
    cased = plan.with_casings({0: 15.0})
    grid = SiteGrid(cased, cells=3)
    first = (plan.data[list("ab")] == 0).any(axis=1).to_numpy()
    first = first & (cased.signal > 0.3)
    ratio = grid.solver.uniform * cased.geometric_factor
    assert np.median(np.abs(ratio[first] - 1)) < 0.06


def test_body_is_found_with_its_trust(site, model):
    block = model.block_
    under = block.at(17, 10)
    assert under["resistivity"].min() < 60
    assert block.at(30, 2.5)["resistivity"].median() > 120
    assert model.misfit_ < 4
    assert block.depth[-1] > 14
    # The deepest part is less known.
    for name in ("sensitivity", "resolution"):
        values = getattr(block, name)
        some = np.nanmedian(values, axis=(1, 2))
        assert some[0] > 5 * some[-1]
    kept = block.trusted(sensitivity=0.1)
    assert (
        np.isfinite(kept.values["resistivity"]).sum()
        < np.isfinite(block.values["resistivity"]).sum()
    )
    with pytest.raises(ValidationError, match="find_reach"):
        block.trusted(voi=0.2)


def test_reach_of_the_data(site):
    model = wx.ERT3D(error=0.02, depth=20, max_iter=6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        block = model.fit(site).find_reach()
    deep = np.nanmedian(block.voi, axis=(1, 2))
    assert deep[0] < 0.2 < deep[-1]
    assert np.isnan(block.trusted().values["resistivity"][-1]).any()
    assert "voi" in block.to_frame()
    with pytest.raises(ValidationError, match="more than 1"):
        model.find_reach(1.0)


def fit(site, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wx.ERT3D(error=0.02, settings=settings).fit(site)


def test_known_zone_keeps_its_value(site):
    model = fit(site, zones=[BODY])
    block = model.block_
    e, n, d = np.meshgrid(
        block.easting, block.northing, block.depth, indexing="ij"
    )
    place = np.column_stack([e.ravel(), n.ravel()])
    inside = BODY.contains(place, d.ravel()).reshape(e.shape)
    values = block.values["resistivity"].transpose(2, 1, 0)[inside]
    assert np.allclose(np.nanmedian(values), 20, rtol=0.15)


def test_bounds_and_start(site):
    model = fit(site, bounds=(50, 220))
    values = model.block_.values["resistivity"]
    assert np.nanmin(values) > 49.9 and np.nanmax(values) < 220.1
    again = fit(site, start=model.block_, stay=0.05)
    assert again.misfit_ < 4


def test_sizes_of_blocks_and_layers(site):
    wide = fit(site, block_width=2)
    usual = fit(site, layers=[1, 3, 6, 10])
    assert wide._blocks.count < usual._blocks.count
    assert usual._blocks.limits[2].tolist() == [0, 1, 3, 6, 10]
    simple = fit(site, smoothing=4)
    assert simple.misfit_ > usual.misfit_


def test_border_lets_a_limit_be_sharp(plan):
    fault = wx.KnownVolume(20, easting=(15, 99))
    site = wx.Ground3D(200, zones=[fault]).simulate(
        plan, noise=0.01, random_state=0
    )

    def step(model):
        rho = np.log(model.block_.values["resistivity"][5])
        east = model.block_.easting
        i, j = (np.argmin(np.abs(east - x)) for x in (12, 18))
        return np.nanmedian(rho[:, i] - rho[:, j])

    free = step(fit(site))
    cut = step(fit(site, borders=[[(15, -50), (15, 90)]]))
    assert cut > free > 0.5


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"layer": 3}, "Unknown setting"),
        ({"bounds": (5, 1)}, "lowest"),
        ({"layers": [3, 1]}, "in order"),
        ({"layers": [1, 3], "first_layer": 0.5}, "not both"),
        ({"layer_growth": 0.5}, "1 or more"),
        ({"zones": [3]}, "KnownVolume"),
    ],
)
def test_wrong_settings(site, settings, message):
    with pytest.raises(ValidationError, match=message):
        wx.ERT3D(settings=settings).fit(site)


def test_negative_values_can_be_used():
    points = [(x, y) for y in range(0, 25, 5) for x in range(0, 40, 5)]
    rng = np.random.default_rng(0)
    rows = np.array([rng.permutation(40)[:4] for _ in range(1200)])
    plan = wx.SiteSurvey(
        pd.DataFrame(points, columns=["easting", "northing"]),
        pd.DataFrame(rows, columns=list("abmn")),
    )
    factor = plan.geometric_factor
    plan = plan.select(np.abs(factor) < 3000)
    site = wx.Ground3D(200, zones=[BODY]).simulate(
        plan, noise=0.01, random_state=0
    )
    assert (site.data["resistivity"] < 0).any()
    model = wx.ERT3D(error=0.03).fit(site)
    assert model.n_data_ == len(site)
    calculated = model.data_["calculated"]
    assert (calculated[site.data["resistivity"] < 0] < 50).mean() > 0.9
    assert model.block_.at(17, 10)["resistivity"].min() < 60


def test_drawing_at_several_depths(model):
    figure = model.block_.plot_depths([1, 5], electrodes=[(0, 0)])
    assert len(figure.axes) == 3
    assert "deep" in figure.axes[0].get_title()
    with pytest.raises(ValidationError, match="0 or more"):
        model.block_.plot_depths([-1])


@pytest.fixture(scope="module")
def lapse(plan):
    before = wx.Ground3D(200, chargeability=5)
    wet = wx.KnownVolume(
        60,
        easting=(10, 25),
        northing=(5, 15),
        depth=(1, 7),
        polarization=15,
    )
    after = wx.Ground3D(200, zones=[wet], chargeability=5)
    sites = {
        name: ground.simulate(
            plan, noise=0.005, chargeability_noise=0.05, random_state=i
        )
        for i, (name, ground) in enumerate(
            {"May": before, "June": before, "July": after}.items()
        )
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sites, wx.TimeLapse3D(wx.IP3D()).fit(sites)


def test_change_between_dates(lapse):
    _, model = lapse
    zone = model.zone((10, 25), (5, 15), (1, 7))
    assert abs(zone.loc["June", "change"]) < 3
    assert zone.loc["June", "clear"] < 0.05
    assert zone.loc["July", "change"] < -30
    assert zone.loc["July", "clear"] > 0.8
    assert zone.loc["July", "ip_change"] > 30
    around = model.zone(easting=(30, 35))
    assert abs(around.loc["July", "change"]) < 8
    assert model.misfit_ < 2.5


def test_dates_are_drawn_and_saved(lapse, tmp_path):
    _, model = lapse
    figure = model.plot(depths=[1, 4])
    assert len(figure.axes) == 5
    for kind in ("clear", "volume", "ip_change", "ip_volume"):
        model.plot("July", kind=kind)
    file = model.save(tmp_path / "july.csv")
    frame = pd.read_csv(file)
    assert {"change", "clear", "ip_change"} <= set(frame)
    with pytest.raises(ValidationError, match="date"):
        model.plot("August")


def test_a_date_with_other_electrode_numbers(lapse, plan):
    sites, _ = lapse
    model = wx.TimeLapse3D(wx.ERT3D(max_iter=3), max_iter=3)
    late = sites["July"]
    order = np.random.default_rng(0).permutation(len(late.points))
    new = np.empty(len(order), dtype=int)
    new[order] = np.arange(len(order))
    rows = late.data.copy()
    rows[list("abmn")] = new[rows[list("abmn")].to_numpy()]
    # Current and voltage change places.
    rows = rows.rename(
        columns={"a": "m", "b": "n", "m": "a", "n": "b"}
    )
    other = wx.SiteSurvey(
        late.electrodes.iloc[order].reset_index(drop=True),
        rows.iloc[::-1].reset_index(drop=True),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit({"May": sites["May"], "July": other})
        assert model.n_data_ == len(late)
        zone = model.zone((10, 25), (5, 15), (1, 7))
        assert zone.loc["July", "change"] < -30
        model.add("June", sites["June"])
    assert model.dates_ == ["May", "July", "June"]
    with pytest.raises(ValidationError, match="already"):
        model.add("June", sites["June"])


def test_temperature_is_taken_away(plan):
    cold = wx.Ground3D(200).simulate(plan, noise=0.003, random_state=0)
    warm = wx.Ground3D(200 / 1.2).simulate(
        plan, noise=0.003, random_state=1
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = wx.TimeLapse3D().fit(
            {"winter": cold, "summer": warm},
            temperatures={"winter": 25, "summer": 35},
        )
    assert abs(model.zone().loc["summer", "change"]) < 2


def test_dates_must_have_the_same_electrodes(lapse, plan):
    sites, _ = lapse
    moved = wx.join_sites([sites["July"]], [(2, 2)])
    with pytest.raises(SurveyError, match="in common"):
        wx.TimeLapse3D(wx.ERT3D(max_iter=1)).fit(
            {"May": sites["May"], "July": moved}
        )
