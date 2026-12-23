import copy
import pickle
import threading

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.api import (
    Reference,
    Result,
    WatexObject,
    register,
    registry,
)
from watex.exceptions import ValidationError
from watex.plotting import section_colors


@pytest.fixture
def result():
    return Result(
        "Sounding",
        {
            "thickness": [2.0, 10.123456],
            "misfit": np.float64(0.0123456),
            "ok": True,
        },
        units={"thickness": "m"},
        metadata={"solver": "test"},
    )


def test_result_access(result):
    assert result.misfit == result["misfit"] == 0.0123456
    assert list(result) == ["thickness", "misfit", "ok"]
    assert "thickness" in dir(result)
    with pytest.raises(AttributeError, match="no value 'depth'"):
        result.depth  # noqa: B018


def test_result_is_read_only_and_detached_from_input():
    source = np.array([1.0, 2.0])
    r = Result("x", {"a": source})
    source[0] = 99
    assert r.a[0] == 1
    with pytest.raises(ValueError):
        r.a[0] = 5
    with pytest.raises(TypeError):
        r.units["a"] = "m"


def test_result_to_frame(result):
    frame = result.to_frame()
    assert frame["name"].tolist() == [
        "thickness",
        "thickness",
        "misfit",
        "ok",
    ]
    assert frame["item"].tolist() == [1, 2, 1, 1]
    assert frame.loc[1, "value"] == 10.123456
    assert frame["unit"].tolist() == ["m", "m", "", ""]


def test_result_text_follows_precision(result):
    assert "2, 10.12 m" in str(result)
    with wx.option_context(precision=2):
        assert "2, 10 m" in str(result)
    assert "solver: test" in str(result)


@pytest.mark.parametrize(
    "clone",
    [
        copy.copy,
        copy.deepcopy,
        lambda r: pickle.loads(pickle.dumps(r)),
    ],
)
def test_result_copies(result, clone):
    other = clone(result)
    assert str(other) == str(result)
    assert dict(other.units) == dict(result.units)


def test_result_rejects_units_of_unknown_values():
    with pytest.raises(ValueError, match="depth"):
        Result("x", {"a": 1}, units={"depth": "m"})


def test_object_repr_is_short():
    class Thing(WatexObject):
        def __init__(self):
            self.name = "S1"
            self.values = np.zeros(1000)
            self.table = pd.DataFrame({"a": [1]})
            self._hidden = 1

    text = repr(Thing())
    assert text == (
        "Thing(name='S1', values=ndarray(shape=(1000,), "
        "dtype=float64), table=DataFrame(shape=(1, 1)))"
    )


def test_options_are_checked():
    with pytest.raises(ValidationError, match="Unknown option"):
        wx.set_options(color=1)
    with pytest.raises(ValidationError, match="1 to 15"):
        wx.set_options(precision=0)
    with pytest.raises(ValidationError):
        wx.set_options(precision=True)
    assert wx.get_options()["precision"] == 4


def test_colors_of_sections():
    limits = [1, 2, 3]
    usual, _ = section_colors(limits)
    with wx.option_context(section_colors="jet"):
        jet, _ = section_colors(limits)
    with wx.option_context(section_colors="jet_r"):
        turned, _ = section_colors(limits)
    assert usual(0) != jet(0)
    # Red is high with jet, and low with jet_r.
    assert jet(3)[0] > jet(3)[2] and jet(0)[2] > jet(0)[0]
    for i in range(4):
        assert jet(i) == pytest.approx(turned(3 - i))
    assert section_colors(limits)[0](0) == usual(0)
    with (
        wx.option_context(section_colors="jets"),
        pytest.raises(ValidationError, match="no colormap 'jets'"),
    ):
        section_colors(limits)
    with pytest.raises(ValidationError, match="Matplotlib"):
        wx.set_options(section_colors=3)


def test_space_under_the_distances():
    assert wx.get_options()["ruler_gap"] == 5
    with wx.option_context(ruler_gap=0):
        assert wx.get_options()["ruler_gap"] == 0
    for wrong in (-1, 73, True, "5"):
        with pytest.raises(ValidationError, match="0 to 72"):
            wx.set_options(ruler_gap=wrong)
    assert wx.get_options()["ruler_gap"] == 5


def test_options_nested_blocks_and_errors():
    with wx.option_context(precision=2):
        with wx.option_context(verbose=True):
            shown = wx.get_options()
            assert shown["precision"] == 2
            assert shown["verbose"] is True
        assert not wx.get_options()["verbose"]
        with (
            pytest.raises(RuntimeError),
            wx.option_context(precision=9),
        ):
            raise RuntimeError
        assert wx.get_options()["precision"] == 2
    assert wx.get_options()["precision"] == 4


def test_session_options_reach_other_threads():
    seen = []
    wx.set_options(precision=6)
    try:
        t = threading.Thread(
            target=lambda: seen.append(wx.get_options())
        )
        t.start()
        t.join()
    finally:
        wx.set_options(precision=4)
    assert seen[0]["precision"] == 6


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.setattr(registry, "_METHODS", {})


REF = Reference(
    ("Theis, Charles V.",), 1935, "A title", "A journal", "10.1/x"
)


def test_registry(clean_registry):
    @register(
        "pumping.theis", summary="Confined aquifer", reference=REF
    )
    def theis():
        pass

    register("erp.sfi", summary="Index")(theis)
    assert wx.show_methods()["name"].tolist() == [
        "erp.sfi",
        "pumping.theis",
    ]
    assert wx.show_methods("pumping")["doi"].tolist() == ["10.1/x"]
    assert wx.cite("pumping.theis", format="bibtex").startswith(
        "@article{theis1935,"
    )
    with pytest.raises(ValidationError, match="no publication"):
        wx.cite("erp.sfi")
    with pytest.raises(ValidationError, match="already registered"):
        register("erp.sfi", summary="Again")


def test_registry_rejects_bad_input(clean_registry):
    with pytest.raises(ValidationError, match="domain.method"):
        register("theis", summary="x")
    with pytest.raises(ValidationError, match="Status"):
        register("a.b", summary="x", status="planned")
    with pytest.raises(ValidationError, match="Unknown method"):
        wx.cite("a.b")
    assert wx.show_methods().empty


def test_cite_watex():
    assert "10.1016/j.softx.2023.101367" in wx.cite()
    assert "Kouadio, Kouao Laurent and Liu, Jianxin" in wx.cite(
        format="bibtex"
    )


def test_bibtex_escapes_what_latex_can_not_read():
    from watex.api.registry import Reference

    paper = Reference(("A, B",), 2025, "T", "Water & Rock", "10.1/x")
    assert r"{Water \& Rock}" in paper.to_bibtex("a2025")
    assert "Water & Rock" in paper.to_text()
