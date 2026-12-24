"""Induced polarization of a section."""

import matplotlib
import numpy as np
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def plan():
    return wx.make_survey(
        "dipole_dipole", n_electrodes=24, separations=range(1, 7)
    )


def ground_with(plan, kind):
    """Clay on the left, salt water on the right."""
    mesh = wx.Mesh2D.from_survey(plan)
    clay = mesh.box(x=(30, 45), depth=(2, 12))
    salt = mesh.box(x=(75, 90), depth=(2, 12))
    rho, part = mesh.fill(300), mesh.fill(5)
    rho[clay | salt] = 40
    part[clay] = 60
    if kind == "phase":
        part = -part
    return wx.Ground2D(mesh, rho, **{kind: part})


@pytest.fixture(scope="module", params=["chargeability", "phase"])
def fitted(request, plan):
    ground = ground_with(plan, request.param)
    return wx.IP().fit(ground.simulate(plan, random_state=0))


def value(ip, name, x, depth=6):
    table = ip.section_
    row = np.hypot(table["x"] - x, table["depth"] - depth).idxmin()
    return abs(table[name][row])


def test_separates_clay_from_salt_water(fitted):
    kind = fitted.ip_
    assert value(fitted, "resistivity", 37) < 80
    assert value(fitted, "resistivity", 82) < 80
    # The middle of a small body can be up to half too strong, but
    # its mean is right.
    assert 40 < value(fitted, kind, 37) < 95
    table = fitted.section_
    body = table["x"].between(30, 45) & table["depth"].between(2, 12)
    assert 45 < table.loc[body, kind].abs().mean() < 75
    assert value(fitted, kind, 82) < 10
    clay = value(fitted, "normalized", 37)
    assert clay > 5 * value(fitted, "normalized", 82)
    assert fitted.ip_misfit_ < 1.5
    sign = -1 if kind == "phase" else 1
    assert (sign * fitted.section_[kind] > 0).all()


def test_same_resistivity_as_ert(fitted):
    ert = wx.ERT().fit(fitted.survey_)
    np.testing.assert_allclose(
        ert.section_["resistivity"], fitted.section_["resistivity"]
    )


def test_uniform_polarization_is_exact(plan):
    mesh = wx.Mesh2D.from_survey(plan)
    ground = wx.Ground2D(mesh, 100, chargeability=200)
    data = ground.simulate(plan, noise=0, chargeability_noise=0).data
    np.testing.assert_allclose(data["chargeability"], 200)
    ip = wx.IP(ip_error=1).fit(ground.simulate(plan, random_state=0))
    assert ip.section_["chargeability"].between(195, 205).all()


def test_bad_values_and_wrong_signs(plan):
    data = ground_with(plan, "chargeability").simulate(
        plan, random_state=0
    )
    values = data.data["chargeability"].to_numpy().copy()
    values[::10] *= -20
    ip = wx.IP().fit(data.with_data(chargeability=values))
    assert ip.n_ip_doubtful_ >= len(values[::10])
    assert any("sign" in line for line in ip.fit_log_)
    assert 40 < value(ip, "chargeability", 37) < 85
    with pytest.raises(SurveyError, match="wrong sign"):
        wx.IP().fit(data.with_data(chargeability=-np.abs(values)))


def test_checks(plan):
    ground = wx.Ground2D(wx.Mesh2D.from_survey(plan), 100)
    data = ground.simulate(plan)
    with pytest.raises(SurveyError, match="Use ERT"):
        wx.IP().fit(data)
    with pytest.raises(ValidationError, match="ip_error"):
        wx.IP(ip_error=0).fit(data)
    with pytest.raises(ValidationError, match="not both"):
        wx.Ground2D(ground.mesh, 1, phase=-1, chargeability=1)
    with pytest.raises(ValidationError, match="0 to 1000"):
        wx.Ground2D(ground.mesh, 1, chargeability=1000)


def test_plots(fitted):
    for kind in ("ip", "normalized", "ip_misfit", "section"):
        fitted.plot(kind)
    assert len(fitted.plot("all").axes) == 3
    for kind in ("measured", "calculated"):
        assert fitted.ip_ in fitted.plot(kind).get_title(loc="left")
        ax = fitted.plot(f"{kind}_resistivity")
        assert "resistivity" in ax.get_title(loc="left")
    figure = fitted.plot(["section", "ip", "normalized"])
    assert all(len(ax.child_axes) == 1 for ax in figure.axes)
    fitted.survey_.plot(fitted.ip_)
    with pytest.raises(ValidationError, match="kind"):
        fitted.plot("clay")
    matplotlib.pyplot.close("all")


@pytest.mark.parametrize(
    ("unit", "window", "expected"),
    [("mV/V", "0.1, 1.0", 24.0), ("msec", "0.1, 2.0", 12.0)],
)
def test_reads_chargeability(tmp_path, unit, window, expected):
    plan = wx.make_survey("wenner", n_electrodes=6, spacing=5)
    x = plan.electrodes["x"].to_numpy()
    place = x[plan.data[list("abmn")]]
    rows = [
        f"{row.min():g}, {np.ptp(row) / 3:g}, 100, 24" for row in place
    ]
    lines = ["Line", "5", "1", str(len(rows)), "0", "1"]
    lines += ["Chargeability", unit, window, *rows, "0", "0"]
    path = tmp_path / "line.dat"
    path.write_text("\n".join(lines))
    survey = wx.read_ert(path)
    np.testing.assert_allclose(survey.data["chargeability"], expected)
    assert (unit == "msec") == any("from ms" in t for t in survey.log)


@pytest.mark.parametrize("kind", ["chargeability", "phase"])
def test_reads_a_table(plan, kind):
    line = ground_with(plan, kind).simulate(plan, random_state=0)
    names = ["a", "b", "m", "n", "resistance", kind]
    table = line.to_frame()[names].rename(columns={kind: "IP"})
    survey = wx.read_ert(table, columns={"IP": kind})
    np.testing.assert_allclose(survey.data[kind], line.data[kind])
    with pytest.raises(SurveyError, match="name the column"):
        wx.IP().fit(table)


def ore_line(rho, strength):
    """A body of ore under a thin cover, in a resistant ground."""
    plan = wx.make_survey(
        "dipole_dipole",
        n_electrodes=30,
        spacing=20,
        separations=range(1, 8),
        dipoles=(1, 2),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    ore = mesh.box(x=(260, 340), depth=(30, 80))
    values, part = mesh.fill(1000), mesh.fill(5)
    values[ore], part[ore] = rho, strength
    ground = wx.Ground2D(mesh, values, chargeability=part)
    return ground.simulate(plan, random_state=0)


def in_ore(ip, name="chargeability"):
    table = ip.section_
    inside = table["x"].between(260, 340)
    inside &= table["depth"].between(30, 80)
    return table[name][inside].median()


LIMITS = {"x": (260, 340), "depth": (30, 80), "sharp": True}


def test_limits_of_a_massive_ore_give_its_strength():
    line = ore_line(20, 60)
    alone = wx.IP().fit(line)
    assert in_ore(alone) < 30
    assert "under a conductor" in " ".join(alone.fit_log_)
    zone = wx.KnownZone(20, **LIMITS)
    known = wx.IP(settings={"zones": [zone]}).fit(line)
    assert in_ore(known) == pytest.approx(60, rel=0.15)
    assert known.ip_misfit_ < 1.3 * alone.ip_misfit_


def test_limits_of_a_barren_conductor_give_no_ore():
    alone = wx.IP().fit(ore_line(20, 5))
    assert "under a conductor" not in " ".join(alone.fit_log_)
    zone = wx.KnownZone(20, **LIMITS)
    found = wx.IP(settings={"zones": [zone]}).fit(ore_line(20, 5))
    assert in_ore(found) < 10
    assert "under a conductor" not in " ".join(found.fit_log_)


def test_known_polarization_and_its_limits(plan):
    line = ground_with(plan, "chargeability")
    line = line.simulate(plan, random_state=0)
    zone = wx.KnownZone(
        40, x=(30, 45), depth=(2, 12), error=0.01, polarization=60
    )
    settings = {"zones": [zone], "ip_bounds": (0, 65)}
    ip = wx.IP(settings=settings).fit(line)
    assert value(ip, "chargeability", 37) == pytest.approx(60, rel=0.1)
    assert ip.section_["chargeability"].max() <= 65.001
    assert len(ip.ip_predicted_) == len(line)
    assert "polarization of" in " ".join(ip.fit_log_)
    ip = ip.explore(20, random_state=0)
    assert value(ip, "ip_median", 37) == pytest.approx(60, rel=0.1)


def test_style_and_smoothing_of_the_polarization_alone(plan):
    line = ground_with(plan, "phase").simulate(plan, random_state=0)
    usual = wx.IP().fit(line)
    for change in ({"ip_style": "blocky"}, {"ip_smoothing": 0.3}):
        other = wx.IP(settings=change).fit(line)
        rho = other.section_["resistivity"]
        assert np.allclose(rho, usual.section_["resistivity"])
        assert not np.allclose(
            other.section_["phase"], usual.section_["phase"]
        )


@pytest.mark.parametrize(
    "wrong",
    [
        {"ip_bounds": (-5, 10)},
        {"ip_bounds": (9, 3)},
        {"ip_style": "x"},
    ],
)
def test_wrong_settings_of_the_polarization(wrong):
    with pytest.raises(ValidationError):
        wx.SectionSettings(**wrong)


def test_ore_indicators_keep_the_two_properties_apart(fitted):
    table = fitted.ore_indicators()
    limits = table.attrs["limits"]
    x = table["x"]
    deep = table["depth"].between(4, 10)
    kinds = table["kind"]
    assert (kinds[x.between(33, 42) & deep] == "both").mean() > 0.6
    assert (
        kinds[x.between(78, 87) & deep] == "conductive"
    ).mean() > 0.6
    assert (kinds[x.between(55, 65) & deep] == "background").all()
    # The metal factor does not see the difference so well.
    clay = table["metal_factor"][x.between(33, 42) & deep].median()
    assert clay == pytest.approx(
        1000
        * abs(value(fitted, fitted.ip_, 37.5))
        / value(fitted, "resistivity", 37.5),
        rel=0.8,
    )
    assert ("sulfide_percent" in table) == (
        fitted.ip_ == "chargeability"
    )
    chosen = fitted.ore_indicators(polarized=1e4)
    assert set(chosen["kind"]) == {"background", "conductive"}
    ax = fitted.plot("ore")
    assert "Polarized over 1e+04" in ax.get_title("left")
    fitted.ore_indicators()
    assert fitted.ore_indicators().attrs["limits"] == limits
    names = [t.get_text() for t in fitted.plot("ore").artists[0].texts]
    assert names[-1] == "Conductive and polarized"
    fitted.plot(["metal_factor", "ore"])
    with pytest.raises(ValidationError):
        fitted.ore_indicators(background=-1)


def test_sulfide_percent_is_that_of_the_paper(fitted):
    if fitted.ip_ == "phase":
        pytest.skip("A phase gives no volume.")
    table = fitted.ore_indicators(background=5)
    extra = fitted.section_["chargeability"] - 5
    expected = (extra / 45).clip(lower=0)
    assert np.allclose(table["sulfide_percent"], expected)
