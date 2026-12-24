"""One web page with a scene that the mouse turns."""

from __future__ import annotations

import base64
import html
import io
import json
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import colors as mcolors
from PIL import Image

from .. import __version__
from ..api.typing import NDArray
from ..plotting import section_colors
from ._scene import Eye, Panel, Scene, limits


def write_page(
    path: Path,
    scenes: Sequence[tuple[Scene, tuple[float, float]]],
    *,
    title: str,
    levels: NDArray,
    label: str,
    distances: bool,
) -> None:
    """Write everything in one file, with nothing to download."""
    tint, _ = section_colors(levels)
    name, unit = label.rstrip(")").split(" (")
    content = {
        "title": title,
        "name": name,
        "unit": unit,
        "log": name == "Resistivity",
        "levels": [float(f"{v:.3g}") for v in levels],
        "colors": [
            mcolors.to_hex(tint(i)) for i in range(len(levels) + 1)
        ],
        "distances": distances,
        "scenes": [_describe(scene, turn) for scene, turn in scenes],
    }
    page = (files(__package__) / "view3d.html").read_text("utf-8")
    # `</` would end the script of the page.
    data = json.dumps(content, separators=(",", ":"))
    data = data.replace("</", "<\\/")
    page = page.replace("{{title}}", html.escape(title))
    page = page.replace("{{version}}", __version__)
    path.write_text(page.replace("{{content}}", data), "utf-8")


def _describe(scene: Scene, turn: tuple[float, float]) -> dict:
    low, high = scene.corners
    middle = (low + high) / 2
    return {
        "kind": scene.kind,
        "view": [float(v) for v in turn],
        "height": scene.height,
        "note": scene.note,
        "bar": scene.bar,
        "reach": _round(high - low),
        "limits": _round(np.array(limits(scene, Eye(scene, turn)))),
        "panels": [_panel(p, middle) for p in scene.panels],
        "strokes": [
            {
                "group": s.group,
                "points": _round(s.points - middle),
                "color": s.color,
                "width": s.width,
                "dashed": s.dashed,
            }
            for s in scene.strokes
        ],
        "labels": [
            {
                "group": a.group,
                "places": _round(a.places - middle),
                "text": a.text,
                "side": a.side,
                "size": a.size,
                "bold": a.bold,
            }
            for a in scene.labels
        ],
        "legend": scene.legend,
    }


def _round(values: NDArray) -> list[Any]:
    return np.round(values, 2).tolist()


def _panel(panel: Panel, middle: NDArray) -> dict:
    out = {
        "group": panel.group,
        "kind": panel.kind,
        "image": _picture(panel.image),
        "corner": _round(panel.corner - middle),
        "across": np.round(panel.across, 3).tolist(),
        "down": np.round(panel.down, 3).tolist(),
        "span": np.round(panel.span, 5).tolist(),
        "light": np.round(panel.light, 2).tolist(),
    }
    if panel.fall is not None:
        out["fall"] = np.round(panel.fall, 5).tolist()
    if panel.values is not None:
        out["limits"] = [float(v) for v in panel.limits]
        out["values"] = [
            [
                float(f"{v:.3g}") if np.isfinite(v) else None
                for v in row
            ]
            for row in panel.values
        ]
    return out


def _picture(image: NDArray) -> str:
    """Return a PNG inside a text."""
    file = io.BytesIO()
    Image.fromarray(image).save(file, "PNG")
    code = base64.b64encode(file.getvalue()).decode("ascii")
    return f"data:image/png;base64,{code}"
