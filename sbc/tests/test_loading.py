"""The splash, and what SBC loads behind it."""

import pytest
from sbc.icons import icon

from sbc import loading


def test_splash_shows_the_steps(app):
    splash = loading.Splash()
    seen = []
    draw = splash.tell
    splash.tell = lambda step, done: (
        seen.append(done),
        draw(step, done),
    )
    loading.load(splash)
    assert seen == sorted(seen)
    assert seen[0] == 0
    assert seen[-1] == pytest.approx(0.95)


def test_bar_of_the_splash(app):
    splash = loading.Splash()
    empty = splash.grab().toImage()
    splash.tell("Half", 0.5)
    half = splash.grab().toImage()
    y = round(753 * splash.scale * half.devicePixelRatio())
    left, right = half.width() // 4, 3 * half.width() // 4
    assert half.pixel(left, y) != empty.pixel(left, y)
    assert half.pixel(right, y) == empty.pixel(right, y)


def test_window_opens_after_the_splash(app):
    window = loading.open_window(remember=False)
    assert window.isVisible()
    window.close()


def test_splash_leaves_after_a_problem(app, monkeypatch):
    closed = []

    class Watched(loading.Splash):
        def close(self):
            closed.append(True)
            return super().close()

    def fail(splash):
        raise ImportError("missing")

    monkeypatch.setattr(loading, "Splash", Watched)
    monkeypatch.setattr(loading, "load", fail)
    with pytest.raises(ImportError):
        loading.open_window(remember=False)
    assert closed


def test_symbol_of_sbc(app):
    image = icon("app").pixmap(64).toImage()
    assert image.pixelColor(0, 0).alpha() == 0
    assert image.pixelColor(20, 36).alpha() == 255
