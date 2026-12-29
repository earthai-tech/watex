"""Smooth curves for a print, that stay true to the values."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.tri import Triangulation

import watex as wx
from watex.exceptions import ValidationError
from watex.plotting import plot_section
from watex.plotting._fine import fine_ground, fine_map, fine_section


def _corners(x, z):
    """Return the largest change of slope between two steps."""
    return np.abs(np.diff(np.diff(z) / np.diff(x))).max()


def test_ground_goes_through_the_electrodes():
    electrodes = np.arange(0, 101, 10.0)
    level = 20 * np.exp(-(((electrodes - 50) / 18) ** 2))
    # As a mesh has it: points on the lines between electrodes.
    x = np.arange(0, 100.1, 2.5)
    z = np.interp(x, electrodes, level)
    fine, curve = fine_ground((x, z), electrodes)
    assert np.interp(electrodes, fine, curve) == pytest.approx(level)
    assert curve.min() >= level.min() - 1e-9
    assert curve.max() <= level.max() + 1e-9
    assert _corners(fine, curve) < 0.1 * _corners(x, z)


def test_a_measured_step_between_electrodes_stays():
    electrodes = np.arange(0, 101, 10.0)
    x = np.array([0, 40, 43, 46, 100.0])
    z = np.array([0, 0, 5, 0, 0.0])
    fine, curve = fine_ground((x, z), electrodes)
    assert np.interp(x, fine, curve) == pytest.approx(z, abs=1e-9)


def test_flat_ground_is_not_changed():
    flat = np.arange(5.0), np.full(5, 200.0)
    assert fine_ground(flat, None) is flat


def test_no_ring_around_a_sharp_limit():
    x, y = np.meshgrid(np.arange(12.0), np.arange(8.0))
    x, y = x.ravel(), y.ravel()
    values = np.where(x < 6, 1.0, 3.0)
    place = np.meshgrid(np.linspace(0, 11, 111), np.linspace(0, 7, 71))
    grid = fine_section(x, y, values, place, np.zeros((71, 111)))
    assert grid.min() >= 1 - 1e-9 and grid.max() <= 3 + 1e-9
    # Far from the limit, nothing appears.
    assert np.ptp(grid[:, :40]) < 1e-9
    assert np.ptp(grid[:, 80:]) < 1e-9


def test_map_keeps_its_values_and_its_empty_places():
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 10, (2, 60))
    mesh = Triangulation(x, y)
    mask = np.zeros(len(mesh.triangles), bool)
    mask[::7] = True
    mesh.set_mask(mask)
    values = np.sin(x) + y
    fine, shown = fine_map(mesh, values)
    assert len(fine.triangles) > 50 * len(mesh.triangles)
    assert np.isfinite(shown).all()
    assert shown.min() >= values.min() and shown.max() <= values.max()
    assert shown[: len(x)] == pytest.approx(values, abs=1e-6)
    assert fine.mask.mean() == pytest.approx(mask.mean())


def test_the_option_changes_the_drawing_only():
    x, depth = np.meshgrid(
        np.arange(5.0, 96, 5), np.arange(2.0, 30, 4)
    )
    x, depth = x.ravel(), depth.ravel()
    rho = np.exp(4 + np.sin(x / 9) + depth / 20)
    electrodes = np.arange(0, 101, 10.0)
    ground = electrodes, 5 * np.sin(electrodes / 20)

    def draw():
        return plot_section(
            *(None, x, depth, rho, np.geomspace(30, 300, 9)),
            label="Resistivity (ohm.m)",
            title="",
            electrodes=electrodes,
            ground=ground,
        )

    usual = draw()
    with wx.option_context(fine_drawing=True):
        fine = draw()
    marks = [ax.lines[1].get_xydata() for ax in (usual, fine)]
    assert marks[0] == pytest.approx(marks[1])
    assert usual.get_xlim() == fine.get_xlim()
    assert not wx.get_options()["fine_drawing"]
    with pytest.raises(ValidationError, match="True or False"):
        wx.set_options(fine_drawing="yes")
    plt.close("all")


def test_a_map_can_be_fine():
    data = wx.datasets.load_gbalo().rename(columns={"line": "name"})
    data["northing"] = data["northing"] + 40 * np.sin(data["easting"])
    with wx.option_context(fine_drawing=True):
        ax = wx.plot_map(data, color="resistivity", surface=True)
    assert len(ax.collections) > 1
    plt.close("all")
