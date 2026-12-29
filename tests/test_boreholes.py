"""Electrodes in boreholes: the calculation, the files, the plots."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward import SectionSolver
from watex.survey import ElectricalSurvey, SpectralSurvey

DEPTHS = np.arange(1.0, 9.0)
HOLES = {0: DEPTHS, 6: DEPTHS}


@pytest.fixture(scope="module")
def plan():
    return wx.make_borehole_survey(HOLES, stations=range(-4, 11, 2))


@pytest.fixture(scope="module")
def mesh(plan):
    return wx.Mesh2D.from_survey(plan, rows=[3.5])


@pytest.fixture(scope="module")
def line(plan, mesh):
    rho = mesh.fill(100)
    rho[mesh.box(depth=(0, 3.5))] = 400
    ground = wx.Ground2D(mesh, rho)
    return ground.simulate(plan, noise=0.01, random_state=0)


def two_layers(top, under, limit, x, source, probe):
    """Return the exact potential of 1 A between two points."""
    k = (under - top) / (under + top)
    order = np.arange(200)
    power, more = k**order, 2 * order * limit

    def near(z):
        return 1 / np.hypot(x, z)

    z, r = sorted((source, probe))
    if r <= limit:
        total = near(r - z) + near(r + z)
        for away in (z - r, r - z, z + r, -z - r):
            total += (power * near(more + away))[1:].sum()
        return top * total / (4 * np.pi)
    if z <= limit:
        total = near(r - z + more) + near(r + z + more)
        return top * (1 + k) * (power * total).sum() / (4 * np.pi)
    deep = z + r - 2 * limit
    total = near(r - z) - k * near(deep)
    total += (1 - k**2) * (power * near(deep + more + 2 * limit)).sum()
    return under * total / (4 * np.pi)


@pytest.mark.parametrize(("top", "under"), [(100, 10), (20, 200)])
def test_exact_solution_over_two_layers(plan, mesh, top, under):
    rho = mesh.fill(under)
    rho[mesh.box(depth=(0, 3.5))] = top
    found = SectionSolver(mesh, plan).response(rho)
    x, deep = plan.electrodes["x"].to_numpy(), plan.depth
    voltage = np.zeros(len(plan))
    for one, two, sign in (
        ("a", "m", 1),
        ("a", "n", -1),
        ("b", "m", -1),
        ("b", "n", 1),
    ):
        voltage += sign * np.array(
            [
                two_layers(
                    top, under, 3.5, abs(x[i] - x[j]), deep[i], deep[j]
                )
                for i, j in plan.data[[one, two]].to_numpy()
            ]
        )
    exact = voltage * plan.geometric_factor
    # Elsewhere the voltages of the electrodes almost cancel.
    clear = np.abs(exact) > 0.3 * min(top, under)
    np.testing.assert_allclose(found[clear], exact[clear], rtol=0.02)
    assert np.median(np.abs(found / exact - 1)) < 0.003


def test_geometric_factor_with_the_mirror():
    one = ElectricalSurvey(
        pd.DataFrame(
            {
                **{"a": [0.0], "a_depth": [2.0]},
                **{"m": [3.0], "m_depth": [4.0], "resistance": [1.0]},
            }
        )
    )
    # The formula of the manual of Res2dinv, appendix I.
    exact = 4 * np.pi / (1 / np.hypot(3, 2) + 1 / np.hypot(3, 6))
    assert one.geometric_factor[0] == pytest.approx(exact)
    assert one.data["resistivity"][0] == pytest.approx(exact)
    assert one.arrays == {"borehole": 1}


def test_electrodes_of_a_survey(plan):
    assert plan.buried
    assert plan.spacing == 1
    assert plan.stations.tolist() == [*range(-4, 11, 2)]
    assert plan.depth.max() == 8
    place = plan.electrodes
    np.testing.assert_allclose(place["elevation"], -place["depth"])
    again = ElectricalSurvey(plan.to_frame())
    pd.testing.assert_frame_equal(again.electrodes, place)
    pd.testing.assert_frame_equal(again.data, plan.data)
    assert set(plan.arrays) == {"borehole", "dipole-dipole"}
    usual = wx.make_survey("wenner", n_electrodes=8)
    assert not usual.buried and "a_depth" not in usual.to_frame()
    assert not usual.depth.any()


def test_the_depths_follow_a_hill(plan):
    hill = pd.DataFrame({"x": [-4, 10], "elevation": [100, 107]})
    up = plan.with_topography(hill)
    place = up.electrodes
    ground = 102 + place["x"] / 2
    np.testing.assert_allclose(place["elevation"] + up.depth, ground)
    mesh = wx.Mesh2D.from_survey(up)
    solver = SectionSolver(mesh, up)
    found = solver.response(mesh.fill(50))
    np.testing.assert_allclose(found, 50, rtol=1e-6)


def test_wrong_boreholes(plan):
    table = pd.DataFrame(
        {"a": [0], "m": [0], "a_depth": [2], "m_depth": [2]}
    )
    with pytest.raises(SurveyError, match="0 m, 2 m deep"):
        ElectricalSurvey(table)
    with pytest.raises(SurveyError, match="must be 0 on the ground"):
        ElectricalSurvey(table.assign(m_depth=-3))
    alone = ElectricalSurvey(table.assign(m_depth=3))
    with pytest.raises(ValidationError, match="in one borehole"):
        wx.Mesh2D.from_survey(alone)
    with pytest.raises(ValidationError, match="not for electrodes in"):
        wx.Mesh2D.from_survey(plan, terrain="slope")
    with pytest.raises(ValidationError, match="simpeg"):
        wx.Ground2D(wx.Mesh2D.from_survey(plan), 1).response(
            plan, solver="simpeg"
        )
    with pytest.raises(SurveyError, match="are in boreholes"):
        plan.with_electrodes(plan.electrodes)
    for given, words in (
        ({}, "empty"),
        ({0: [0, 1]}, "more than 0"),
        ({0: [1]}, "not enough"),
    ):
        with pytest.raises(ValidationError, match=words):
            wx.make_borehole_survey(given)


def test_one_borehole_and_the_ground():
    plan = wx.make_borehole_survey({5: DEPTHS}, stations=range(11))
    assert (plan.signal >= 0.02).all()
    mesh = wx.Mesh2D.from_survey(plan)
    found = wx.Ground2D(mesh, 70).response(plan)
    np.testing.assert_allclose(found, 70)


@pytest.fixture(scope="module")
def ert(line):
    return wx.ERT().fit(line)


def test_section_between_boreholes(ert):
    table = ert.section_
    between = table[table["x"].between(1, 5)]
    top = between[between["depth"] < 3]["resistivity"].median()
    under = between[between["depth"].between(4.5, 7.5)]
    assert top == pytest.approx(400, rel=0.2)
    assert under["resistivity"].median() == pytest.approx(
        100, rel=0.15
    )
    # The rows are regular down to the deepest electrode.
    rows = np.diff(ert.blocks_.depth)
    assert rows[:16] == pytest.approx(0.5)
    # And the ground goes on beyond the boreholes.
    assert ert.blocks_.x[0] == -4


def test_figures(ert):
    axes = ert.plot().figure.axes[0]
    (dots,) = [a for a in axes.lines if a.get_gid() == "electrodes"]
    assert len(dots.get_xdata()) == 16
    ert.plot(["measured", "calculated", "coverage"])
    ert.plot_blocks()
    ert.survey_.plot()
    plt.close("all")


def test_measurements_without_signal(line):
    table = line.to_frame()
    first = table.iloc[:1].copy()
    # M and N are almost as far from A as from B.
    first[["a", "b", "m", "n"]] = [0.0, 0.0, 6.0, 6.0]
    first[["a_depth", "b_depth"]] = [1.0, 2.0]
    first[["m_depth", "n_depth"]] = [7.0, 8.0]
    table = pd.concat([table, first.drop(columns="resistivity")])
    survey = ElectricalSurvey(
        table.drop(columns="resistivity").reset_index(drop=True)
    )
    assert survey.signal[-1] < 0.02
    survey.data["resistivity"] = survey.data["resistivity"].abs()
    ert = wx.ERT(settings={"block_width": 1}, max_iter=8).fit(survey)
    assert "nearly 0" in " ".join(ert.fit_log_)
    assert ert.n_data_ == len(line)


def write(path, line, *, kind=13, before=(), extra=(), hill=None):
    """Write the file of Res2dinv that its manual describes."""
    ground = pd.Series(line.stations).to_frame("x")
    ground["z"] = 0.0
    if hill is not None:
        ground["z"] = np.interp(ground["x"], *hill)
    lines = ["Two boreholes", "1.0", str(kind), str(len(line)), "2"]
    lines += ["0", *before, "Surface Electrodes", str(len(ground))]
    lines += [f"{r.x:g}, {r.z:g}" for r in ground.itertuples()]
    lines += extra
    for number, x in enumerate((0, 6), 1):
        lines += [f"Borehole {number} Electrodes", str(len(DEPTHS))]
        lines += [f"{x:g} {d:g}" for d in DEPTHS]
    lines.append("Measured Data")
    value = "resistance" if kind == 13 else "resistivity"
    for _, row in line.to_frame().iterrows():
        words = []
        for pole in "abmn":
            if np.isfinite(row[pole]):
                deep = row[f"{pole}_depth"]
                if deep == 0 and hill is not None:
                    deep = np.interp(row[pole], *hill)
                words += [f"{row[pole]:g} {deep:g}"]
        lines.append(
            f"{len(words)} {' '.join(words)} {float(row[value])!r}"
        )
    path.write_text("\n".join([*lines, "0,0,0,0,0"]))
    return path


@pytest.mark.parametrize("kind", [12, 13])
def test_file_of_res2dinv(tmp_path, line, kind):
    found = wx.read_ert(write(tmp_path / "bore.dat", line, kind=kind))
    np.testing.assert_allclose(found.depth, line.depth)
    np.testing.assert_allclose(
        found.data["resistance"].abs(), line.data["resistance"].abs()
    )
    assert (found.geometric_factor > 0).all()


def test_file_of_res2dinv_on_a_hill(tmp_path, line):
    hill = [-4, 10], [0.0, 0.7]
    before = ["Topography Present", "Topography information mode"]
    before += ["0", "Type of x-distances", "1"]
    extra = ["Number of boreholes", "2", "Inclined boreholes present"]
    path = tmp_path / "hill.dat"
    write(path, line, before=before, extra=extra, hill=hill)
    found = wx.read_ert(path)
    np.testing.assert_allclose(found.depth, line.depth)
    height = found.electrodes["elevation"] + found.depth
    np.testing.assert_allclose(
        height, np.interp(found.electrodes["x"], *hill), atol=1e-6
    )
    before[-1] = "2"
    write(path, line, before=before, extra=extra, hill=hill)
    slope = wx.read_ert(path)
    assert "follow the slope" in " ".join(slope.log)
    assert slope.stations[-1] < found.stations[-1]
    before[2] = "1"
    write(path, line, before=before, hill=hill)
    with pytest.raises(SurveyError, match="do not start at"):
        wx.read_ert(path)


def test_dates_between_boreholes(tmp_path, line):
    before = write(tmp_path / "one.dat", line).read_text()
    dates = ["Time sequence data", "Number of time sections", "2"]
    dates += [
        "Time unit",
        "Hours",
        "Second time section interval",
        "5",
    ]
    head, rows = before.split("Measured Data\n")
    rows = [
        f"{row} {float(row.split()[-1]) * 0.9}"
        for row in rows.splitlines()[:-1]
    ]
    path = tmp_path / "two.dat"
    path.write_text(
        "\n".join([head.strip(), *dates, "Measured Data", *rows, "0"])
    )
    found = wx.read_ert_dates(path)
    assert [*found] == ["0 Hours", "5 Hours"]
    ert = wx.ERT(settings={"block_width": 1}, max_iter=8)
    change = wx.TimeLapse(ert).fit(found)
    times = change.sections_["5 Hours"] / change.sections_["0 Hours"]
    assert times.median() == pytest.approx(0.9, abs=0.02)


def test_file_of_pygimli(tmp_path, line):
    place = line.electrodes
    lines = [f"{len(place)}# Number of sensors", "#x\tz"]
    lines += [f"{r.x:g}\t{r.elevation:g}" for r in place.itertuples()]
    lines += [f"{len(line)}# Number of data", "#a\tb\tm\tn\tr"]
    lines += [
        f"{r.a + 1:g}\t{r.b + 1:g}\t{r.m + 1:g}\t{r.n + 1:g}\t"
        f"{float(r.resistance)!r}"
        for r in line.data.itertuples()
    ]
    path = tmp_path / "cross.dat"
    path.write_text("\n".join(lines))
    found = wx.read_ert(path)
    np.testing.assert_allclose(found.depth, line.depth)
    np.testing.assert_allclose(
        found.data["resistivity"], line.data["resistivity"]
    )
    up = pd.DataFrame({"x": [-4, 10], "elevation": [2.0, 2.0]})
    assert wx.read_ert(path, topography=up).depth.min() == 2
    down = up.assign(elevation=-1.0)
    with pytest.raises(SurveyError, match="higher than the ground"):
        wx.read_ert(path, topography=down)


def test_table_with_null_measurements(line):
    table = line.to_frame().drop(columns="resistivity")
    null = table.iloc[:1].copy()
    null[["a", "b", "m", "n"]] = [0.0, np.nan, 6.0, 6.0]
    null[["a_depth", "b_depth"]] = [4.0, np.nan]
    # The mirror of A counts too: the two depths are not alike.
    null[["m_depth", "n_depth"]] = [3.0, 3.0 + 1e-6]
    survey = wx.read_ert(pd.concat([table, null], ignore_index=True))
    assert len(survey) == len(line)
    assert "their voltage is 0" in " ".join(survey.log)


def test_polarization_between_boreholes(plan, mesh):
    ground = wx.Ground2D(
        mesh,
        100,
        chargeability=np.where(mesh.box(depth=(3.5, 20)), 40, 5),
    )
    line = ground.simulate(plan, noise=0.01, random_state=0)
    ip = wx.IP(settings={"block_width": 1}).fit(line)
    table = ip.section_[ip.section_["x"].between(1, 5)]
    value = table["chargeability"]
    assert value[table["depth"] < 3].median() < 15
    assert value[table["depth"].between(5, 7.5)].median() > 30


def test_frequencies_between_boreholes(line):
    phase = np.full(len(line), -5.0)
    first = line.with_data(phase=phase)
    second = line.select(np.arange(len(line))[::-1])
    survey = SpectralSurvey(
        {1.0: first, 2.0: second.with_data(phase=phase)}
    )
    assert len(survey) == len(line)
    np.testing.assert_allclose(survey.surveys[1].depth, line.depth)


def test_processing_between_boreholes(line):
    work = wx.DataProcessor().fit(line)
    work.apply("bad_electrodes", places="0:3, -4")
    left = work.data_
    assert left.buried and len(left) < len(line)
    table = left.to_frame()
    near = table[["a", "b", "m", "n"]].to_numpy()
    deep = table[["a_depth", "b_depth", "m_depth", "n_depth"]]
    deep = deep.to_numpy()
    assert not ((near == 0) & (deep == 3)).any()
    assert ((near == 0) & (deep == 4)).any()
    assert not (near == -4).any()
    work.apply("geometry").apply("reverse_line")
    assert work.data_.depth.max() == 8
    for given, words in (("0:3.5", "no electrode"), ("a", "10:3")):
        with pytest.raises(ValidationError, match=words):
            work.apply("bad_electrodes", places=given)
    for name in ("bad_electrodes", "line_spikes"):
        with pytest.raises(ValidationError, match="not compared"):
            work.apply(name)
    with pytest.raises(ValidationError, match="own spacing"):
        work.apply("scale_electrodes", spacing=2)


def test_one_volume_takes_boreholes(line):
    path = pd.DataFrame({"easting": [0, 14], "northing": [0, 0]})
    lines = {
        name: (line, path.assign(northing=north))
        for name, north in (("L1", 0), ("L2", 4), ("L3", 8))
    }
    model = wx.ERT3D(error=0.02).fit(lines)
    assert model.survey_.buried
    under = model.block_.at(7, 4)
    rho = np.interp([1.5, 6], under["depth"], under["resistivity"])
    assert rho[0] > 250 and rho[1] < 150


def test_water_over_the_boreholes(plan):
    wet = plan.with_water(20, depth=2)
    mesh = wx.Mesh2D.from_survey(wet)
    solver = SectionSolver(mesh, wet)
    found = solver.response(mesh.fill(20))
    np.testing.assert_allclose(found, 20, rtol=1e-6)
    # Far under the surface, the mirror is far.
    direct = 1 / (solver._uniform * solver.geometric_factor)
    np.testing.assert_allclose(direct, 1, rtol=0.05)


def test_plan_is_plain(plan):
    json.dumps(plan.arrays)


@pytest.mark.parametrize("slope", [0.2, 0.5])
@pytest.mark.parametrize("aside", [0, 4])
def test_uniform_slope(slope, aside):
    """On a slope without an end, the voltages are known."""
    if aside:
        plan = wx.make_survey(
            "dipole_dipole", n_electrodes=12, spacing=3
        )
        table = plan.to_frame()
        for pole in "abmn":
            table[f"{pole}_aside"] = aside * float(pole in "mn")
        plan = wx.ElectricalSurvey(table)
    else:
        plan = wx.make_borehole_survey(
            {4: range(1, 8), 10: range(1, 8)}, stations=range(0, 15, 2)
        )
    ground = pd.DataFrame({"x": [-300.0, 300.0]})
    ground["elevation"] = slope * ground["x"]
    line = plan.with_topography(ground)
    mesh = wx.Mesh2D.from_survey(line)
    found = wx.Ground2D(mesh, mesh.fill(100)).simulate(line, noise=0)
    table, turn = line.to_frame(), np.arctan(slope)

    def place(pole):
        x = table[pole].to_numpy()
        down = np.zeros(len(x))
        if f"{pole}_depth" in table:
            down = table[f"{pole}_depth"].fillna(0).to_numpy()
        y = aside * float(pole in "mn")
        z = slope * x - down
        along = x * np.cos(turn) + z * np.sin(turn)
        return along, y, x * np.sin(turn) - z * np.cos(turn)

    def potential(source, probe):
        (x, y, z), (u, v, w) = place(source), place(probe)
        flat = (x - u) ** 2 + (y - v) ** 2
        # The mirror of the source is over the slope.
        both = 1 / np.sqrt(flat + (z - w) ** 2)
        both = both + 1 / np.sqrt(flat + (z + w) ** 2)
        return 100 * both / (4 * np.pi)

    true = potential("a", "m") - potential("a", "n")
    true += potential("b", "n") - potential("b", "m")
    apart = np.abs(found.data["resistance"] / true - 1)
    assert np.median(apart) < 0.005 and apart.max() < 0.02
