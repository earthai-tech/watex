"""The base of the statistics: list, tables, figures."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import watex as wx
from watex.exceptions import ValidationError
from watex.statistics._registry import GROUPS, VIEWS


@pytest.fixture(scope="module")
def line():
    plan = wx.make_survey("dipole_dipole", n_electrodes=16)
    mesh = wx.Mesh2D.from_survey(plan)
    return wx.Ground2D(mesh, 100.0).simulate(plan, random_state=0)


def test_statistics_follow_the_processing(line):
    work = wx.DataProcessor().fit(line)
    first = wx.DataStatistics().fit(work)
    work.apply("reject", rows=[0, 1])
    second = wx.DataStatistics().fit(work)
    assert first.n_rejected_ == 0 and second.n_rejected_ == 2
    assert second.summary_.loc["resistivity", "count"] == (
        len(line) - 2
    )
    used = work.table_.query("use")["resistivity"]
    assert second.summary_.loc["resistivity", "median"] == (
        pytest.approx(np.median(used))
    )


def test_every_view_runs(line):
    stats = wx.DataStatistics().fit(line)
    for name, one in stats.available().iterrows():
        if one["makes"] == "table":
            assert len(stats.table(name))
        else:
            assert stats.plot(name)[0].has_data()
            plt.close("all")


def test_wrong_names(line):
    stats = wx.DataStatistics().fit(line)
    with pytest.raises(ValidationError, match="summary"):
        stats.table("sumary")
    with pytest.raises(ValidationError, match="no phase"):
        stats.plot("histogram", column="phase")


@pytest.mark.parametrize("name", list(VIEWS))
def test_every_view_is_described(name):
    one = VIEWS[name]
    assert one.group in GROUPS and one.tip.endswith(".")
    assert len(one.title) < 40
    for option in one.options:
        assert option.default is not None or option.empty
    one.check({})
