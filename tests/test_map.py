"""``plot_map``, with an online map that is made here."""

import io
import urllib.error

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError, WatexWarning
from watex.plotting import _background

SITES = pd.DataFrame(
    {
        "easting": [790200.0, 790400.0, 790300.0],
        "northing": [1093000.0, 1093100.0, 1093300.0],
        "flow": [1.0, np.nan, 4.0],
        "rock": ["granite", "schist", "granite"],
    }
)


@pytest.fixture
def world(monkeypatch):
    """Tiles whose red and green grow to the east and the south.

    Each covers 1024 pixels of the world at the finest level, so the
    colors tell the exact place.
    """
    pytest.importorskip("pyproj")
    asked = []

    def download(address):
        z, y, x = map(
            int, address.split("tile/")[1].split("?")[0].split("/")
        )
        asked.append((z, y, x))
        scale = 2.0 ** (19 - z)
        pixels = np.arange(256) + 0.5
        tile = np.zeros((256, 256, 3), np.uint8)
        tile[..., 0] = ((x * 256 + pixels) * scale / 8 % 256)[None]
        tile[..., 1] = ((y * 256 + pixels) * scale / 8 % 256)[:, None]
        return tile

    monkeypatch.setattr(_background, "_download", download)
    return asked


def color_at(ax, x, y):
    """The color of the background at a place of the axes."""
    image = ax.images[0]
    west, east, south, north = image.get_extent()
    picture = image.get_array()
    rows, columns = picture.shape[:2]
    column = int((x - west) / (east - west) * columns)
    row = int((north - y) / (north - south) * rows)
    return picture[row, column].astype(float)


def true_color(x, y, crs):
    column, row = _background._to_world(
        np.array([x, x]), np.array([y, y]), crs
    )
    size = 256 * 2**19
    return np.array(
        [column[0] * size / 8 % 256, row[0] * size / 8 % 256]
    )


@pytest.mark.parametrize("shift", [(0, 0), (30, -12)])
def test_the_image_is_at_its_place(world, shift):
    ax = wx.plot_map(
        SITES, crs=32629, background="satellite", shift=shift
    )
    for x, y in zip(SITES["easting"], SITES["northing"], strict=True):
        seen = color_at(ax, x, y)[:2]
        true = true_color(x + shift[0], y + shift[1], 32629)
        away = np.abs(seen - true)
        assert np.minimum(away, 256 - away).max() < 1.5
    assert any("Esri" in text.get_text() for text in ax.texts)


def test_the_world_position():
    pytest.importorskip("pyproj")
    column, row = _background._to_world(np.zeros(2), np.zeros(2), 4326)
    assert column[0] == pytest.approx(0.5)
    assert row[0] == pytest.approx(0.5)


def test_number_of_tiles_stays_small(world):
    wide = SITES.assign(
        easting=[700000.0, 790000.0, 800000.0],
        northing=[1010000.0, 1100000.0, 1180000.0],
    )
    wx.plot_map(wide, crs=32629, background="satellite")
    assert 0 < len(world) <= 150


def test_a_coarser_level_is_used_when_one_is_missing(
    world, monkeypatch
):
    complete = _background._download
    levels = []

    def download(address):
        level = int(address.split("tile/")[1].split("/")[0])
        levels.append(level)
        return None if level > 15 else complete(address)

    monkeypatch.setattr(_background, "_download", download)
    ax = wx.plot_map(SITES, crs=32629, background="satellite")
    assert min(levels) == 15 < max(levels)
    assert ax.images

    monkeypatch.setattr(_background, "_download", lambda _: None)
    with pytest.raises(SurveyError, match="no picture of this place"):
        wx.plot_map(SITES, crs=32629, background="satellite")


def test_degrees_are_read(world):
    places = pd.DataFrame(
        {"lon": [2.295, 2.2945], "lat": [48.874, 48.858]}
    )
    ax = wx.plot_map(places, background="satellite")
    x, y = ax.collections[0].get_offsets()[0]
    assert (x, y) == pytest.approx((448307, 5413688), abs=30)
    with pytest.raises(ValidationError, match="only for easting"):
        wx.plot_map(places, crs=32631)


def test_your_own_map(monkeypatch):
    pytest.importorskip("pyproj")
    asked = []

    def download(address):
        asked.append(address)
        return np.zeros((256, 256, 3), np.uint8)

    monkeypatch.setattr(_background, "_download", download)
    address = "https://maps.example/{z}/{x}/{y}.png"
    ax = wx.plot_map(
        SITES, crs=32629, background=address, credit="My town"
    )
    assert asked[0].startswith("https://maps.example/1")
    assert ax.texts[0].get_text() == "My town"
    with pytest.raises(ValidationError, match="Give `credit`"):
        wx.plot_map(SITES, crs=32629, background=address)


class Answer(io.BytesIO):
    pass


def test_download(monkeypatch):
    _background._download.cache_clear()
    asked = []

    def picture(size):
        file = io.BytesIO()
        plt.imsave(file, np.zeros((size, size, 3)), format="png")
        return file.getvalue()

    def urlopen(request, timeout):
        asked.append(request)
        if "missing" in request.full_url:
            raise urllib.error.HTTPError(
                request.full_url, 404, "Not Found", None, None
            )
        if "closed" in request.full_url:
            raise urllib.error.HTTPError(
                request.full_url, 403, "Forbidden", None, None
            )
        if "offline" in request.full_url:
            raise urllib.error.URLError("no network")
        return Answer(
            picture(512 if "large" in request.full_url else 256)
        )

    monkeypatch.setattr(_background.urllib.request, "urlopen", urlopen)
    for _ in range(2):
        tile = _background._download("https://a/good")
    assert tile.shape == (256, 256, 3)
    assert len(asked) == 1  # The second one comes from the memory.
    assert _background._download("https://a/missing") is None
    for name in ("closed", "offline"):
        with pytest.raises(SurveyError, match="background=None"):
            _background._download(f"https://a/{name}")
    with pytest.raises(SurveyError, match="256 by 256"):
        _background._download("https://a/large")
    _background._download.cache_clear()


def test_no_download_without_a_background(monkeypatch):
    def refuse(address):
        raise AssertionError(address)

    monkeypatch.setattr(_background, "_download", refuse)
    ax = wx.plot_map(SITES)
    assert not ax.images


def test_points_colors_and_names():
    ax = wx.plot_map(SITES, color="flow", label="rock")
    # The site without a flow is grey, and still there.
    assert [len(c.get_offsets()) for c in ax.collections[:2]] == [1, 2]
    names = [text.get_text() for text in ax.texts]
    assert names[:3] == ["granite", "schist", "granite"]

    ax = wx.plot_map(SITES, color="rock")
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ["granite", "schist"]


def test_lines_are_joined_and_named():
    stations = wx.datasets.load_gbalo()
    ax = wx.plot_map(stations, color="resistivity", log=True)
    names = [text.get_text() for text in ax.texts]
    assert names[:3] == ["1", "2", "3"]
    assert len(ax.lines) == 4  # Three lines and the scale.


def test_one_site_has_some_ground_around_it():
    ax = wx.plot_map(SITES.head(1))
    assert np.ptp(ax.get_xlim()) == pytest.approx(200)
    assert ax.get_aspect() == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"background": "satellite"}, "needs `crs`"),
        ({"background": "map", "crs": 32629}, "must be 'satellite'"),
        ({"color": "depth"}, "'depth' not found"),
        ({"color": "flow", "margin": -1}, "`margin`"),
    ],
)
def test_wrong_options(options, message):
    with pytest.raises(ValidationError, match=message):
        wx.plot_map(SITES, **options)


def test_wrong_tables():
    with pytest.raises(ValidationError, match="DataFrame"):
        wx.plot_map([1, 2])
    with pytest.raises(SurveyError, match="easting and northing"):
        wx.plot_map(SITES[["flow"]])
    with pytest.raises(SurveyError, match="look like degrees"):
        wx.plot_map(pd.DataFrame({"x": [2.3], "y": [48.8]}), crs=32631)
    with pytest.raises(SurveyError, match="above zero"):
        wx.plot_map(SITES.assign(flow=0.0), color="flow", log=True)
    many = pd.concat([SITES] * 3).assign(rock=list("abcdefghi"))
    with pytest.raises(SurveyError, match="Use `label`"):
        wx.plot_map(many, color="rock")


def test_a_wrong_crs_is_explained():
    pytest.importorskip("pyproj")
    with pytest.raises(ValidationError, match="don't fit crs=999999"):
        wx.plot_map(SITES, crs=999999, background="satellite")


def test_an_old_system_without_public_shift_warns(world):
    # Hunan, in Xi'an 1980. CGCS2000 (4547) needs no warning, and the
    # tests turn an unexpected warning into an error.
    china = pd.DataFrame(
        {"x": [450000.0, 450300.0], "y": [3100000.0, 3100200.0]}
    )
    wx.plot_map(china, crs=4547, background="satellite")
    with pytest.warns(WatexWarning, match="Xian 1980.*`shift`"):
        wx.plot_map(china, crs=2383, background="satellite")


def test_surface():
    x, y = (a.ravel() for a in np.meshgrid(range(5), range(4)))
    table = pd.DataFrame({"x": x, "y": y, "rho": 100.0 + x})
    ax = wx.plot_map(table, color="rho", surface=True, log=True)
    assert len(ax.figure.axes) == 2
    with pytest.raises(ValidationError, match="surface"):
        wx.plot_map(table, surface=True)
    with pytest.raises(SurveyError, match="straight"):
        wx.plot_map(table[table.x == 0], color="rho", surface=True)


def test_rows_without_a_place():
    table = pd.DataFrame({"x": [0, 1, None], "y": [0, 1, 2]})
    with pytest.warns(WatexWarning, match="1 row"):
        wx.plot_map(table)


def _parallel_lines():
    line, station = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(0, 201, 50), np.arange(0, 301, 10)
        )
    )
    low = np.exp(-(((station - 150) / 30) ** 2))
    return pd.DataFrame(
        {
            "line": line,
            "station": station,
            "resistivity": 1000 / (1 + 3 * low),
            "easting": 5000.0 + line,
            "northing": 7000.0 + station,
        }
    )


def _isolines(ax):
    from matplotlib.contour import ContourSet

    return [
        c
        for c in ax.collections
        if isinstance(c, ContourSet) and not c.filled
    ]


def test_isolines_are_round_values():
    ax = wx.plot_map(
        _parallel_lines(),
        color="resistivity",
        log=True,
        surface=True,
        isolines=True,
    )
    (drawn,) = _isolines(ax)
    assert (drawn.levels % 50 == 0).all()
    assert len(drawn.levels) >= 4


def test_isolines_at_the_values_of_the_user():
    ax = wx.plot_map(
        _parallel_lines(),
        color="resistivity",
        surface=True,
        isolines=[400, 5000],
    )
    (drawn,) = _isolines(ax)
    assert list(drawn.levels) == [400]


def test_the_values_of_the_isolines_do_not_overlap():
    random = np.random.default_rng(0)
    data = _parallel_lines()
    data["resistivity"] *= np.exp(random.normal(0, 0.3, len(data)))
    ax = wx.plot_map(
        data, color="resistivity", log=True, surface=True, isolines=12
    )
    (drawn,) = _isolines(ax)
    places = np.array([t.get_position() for t in drawn.labelTexts])
    assert len(places) > 1
    size = np.hypot(
        *np.ptp(ax.collections[0].get_paths()[0].vertices, axis=0)
    )
    away = np.hypot(*(places[:, None] - places[None]).T)
    assert away[~np.eye(len(places), dtype=bool)].min() > 0.05 * size


def test_isolines_need_a_surface():
    with pytest.raises(ValidationError, match="surface=True"):
        wx.plot_map(_parallel_lines(), isolines=True)


def test_the_profiles_go_down_at_a_low():
    data = _parallel_lines()
    ax = wx.plot_profiles(data)
    curves = [
        line for line in ax.lines if line.get_color() == "#10303f"
    ]
    assert len(curves) == 5
    x, y = curves[2].get_data()
    # High values go to the east, because the lines go north.
    assert x[np.argmin(np.abs(y - 7150))] < 5100 - 30
    assert x[0] >= 5100


def test_the_profiles_need_two_lines():
    data = _parallel_lines()
    with pytest.raises(SurveyError, match="two lines"):
        wx.plot_profiles(data[data["line"] == 0])


def test_the_profiles_without_coordinates():
    data = _parallel_lines()[["line", "station", "resistivity"]]
    ax = wx.plot_profiles(data, compare="line", fill="both")
    assert ax.get_xlabel() == "Line (m)"
    with pytest.raises(SurveyError, match="coordinates"):
        wx.plot_profiles(
            data.assign(line=[f"L{i}" for i in data.line])
        )
