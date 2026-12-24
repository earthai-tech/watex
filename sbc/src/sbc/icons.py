"""Icons of the toolbar, drawn here, and the symbol of SBC."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from .loading import PICTURES

INK, BLUE, ORANGE = "#4a5a6a", "#257de0", "#f47230"
GREEN, RED = "#2a9d5c", "#d43c3c"

_SHAPES = {
    "new": f'<path d="M6 3h8l4 4v14H6z" stroke="{INK}"/>'
    f'<path d="M12 11v6M9 14h6" stroke="{BLUE}"/>',
    "open": f'<path d="M3 19V5h6l2 3h9v3" stroke="{INK}"/>'
    f'<path d="M3 19l3-8h16l-3 8z" stroke="{BLUE}"/>',
    "save": f'<path d="M4 4h13l3 3v13H4z" stroke="{INK}"/>'
    f'<path d="M8 4v5h7V4M7 20v-7h10v7" stroke="{BLUE}"/>',
    "undo": f'<path d="M8 5L4 9l4 4" stroke="{BLUE}"/>'
    f'<path d="M4 9h10a5 5 0 010 10H9" stroke="{BLUE}"/>',
    "process": f'<path d="M3 5h18l-7 8v7l-4-2v-5z" stroke="{INK}"/>'
    f'<path d="M7 8h10" stroke="{ORANGE}"/>',
    "statistics": f'<path d="M4 4v16h16" stroke="{INK}"/>'
    f'<path d="M8 20v-6M12 20V9M16 20v-8" stroke="{BLUE}" '
    'stroke-width="3" stroke-linecap="butt"/>',
    "run": f'<path d="M7 4l13 8-13 8z" stroke="{GREEN}" '
    f'fill="{GREEN}" fill-opacity=".25"/>',
    "stop": f'<path d="M6 6h12v12H6z" stroke="{RED}" '
    f'fill="{RED}" fill-opacity=".25"/>',
    "split": f'<path d="M4 4h16v16H4z" stroke="{INK}"/>'
    f'<path d="M4 12h16" stroke="{ORANGE}"/>'
    f'<path d="M12 6v4M10 8h4" stroke="{ORANGE}"/>',
    "join": f'<path d="M4 4h16v16H4z" stroke="{INK}"/>'
    f'<path d="M10 12h4" stroke="{ORANGE}"/>',
    "equivalent": f'<path d="M7 3v7h5v6h4v5" stroke="{ORANGE}"/>'
    f'<path d="M4 3v5h5v6h4v7M10 3v9h5v6h4v3" stroke="{BLUE}" '
    'stroke-width="1" stroke-dasharray="2 1.5"/>',
    "stack": f'<path d="M3 4h18v4H3zM3 10h18v4H3z" stroke="{INK}"/>'
    f'<path d="M3 16h18v4H3z" stroke="{BLUE}"/>',
    "section": f'<path d="M3 5h18v14H3zM9 5v14M15 5v14" '
    f'stroke="{INK}"/><path d="M3 10h6M9 13h6M15 9h6" '
    f'stroke="{ORANGE}"/>',
    "fence": f'<path d="M3 9l9-5v11l-9 5z" stroke="{BLUE}"/>'
    f'<path d="M12 4l9 5v11l-9-5M7.5 6.5l9 5v11" '
    f'stroke="{ORANGE}"/>',
    "map": f'<path d="M3 6l6-2 6 2 6-2v14l-6 2-6-2-6 2z" '
    f'stroke="{INK}"/><path d="M6 14c3-5 8 1 12-5" '
    f'stroke="{ORANGE}"/>',
    "sounding": f'<path d="M4 4v16h16" stroke="{INK}"/>'
    f'<path d="M6 8c4 10 7 10 13-1" stroke="{BLUE}"/>',
    "profile": f'<path d="M4 4v16h16" stroke="{INK}"/>'
    f'<path d="M6 8l4 1 3 7 3-6 4-1" stroke="{BLUE}"/>',
    "line": f'<path d="M3 6h18l-5 13H8z" stroke="{BLUE}"/>'
    f'<path d="M7 3v3M12 3v3M17 3v3" stroke="{INK}"/>',
    "ground": f'<path d="M3 16l5-6 4 3 5-7 4 5" stroke="{ORANGE}"/>'
    f'<path d="M3 20h18" stroke="{INK}"/>',
    "help": f'<path d="M12 3a9 9 0 100 18 9 9 0 000-18z" '
    f'stroke="{BLUE}"/><path d="M9.5 9.5a2.5 2.5 0 115 0c0 1.8-2.5 '
    f'1.8-2.5 4M12 16.8v.2" stroke="{BLUE}"/>',
    "left": f'<path d="M14 6l-6 6 6 6M19 6l-6 6 6 6" stroke="{INK}"/>',
    "right": f'<path d="M10 6l6 6-6 6M5 6l6 6-6 6" stroke="{INK}"/>',
    "down": f'<path d="M6 10l6 6 6-6M6 5l6 6 6-6" stroke="{INK}"/>',
    "up": f'<path d="M6 14l6-6 6 6M6 19l6-6 6 6" stroke="{INK}"/>',
    "whole": f'<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5" '
    f'stroke="{BLUE}"/>',
}


def icon(name: str) -> QIcon:
    if name == "app":
        svg = (PICTURES / "symbol.svg").read_bytes()
    else:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            'viewBox="0 0 24 24" fill="none" stroke-width="1.8" '
            'stroke-linejoin="round" stroke-linecap="round">'
            f"{_SHAPES[name]}</svg>"
        ).encode()
    renderer = QSvgRenderer(QByteArray(svg))
    out = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        image = QPixmap(size, size)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        out.addPixmap(image)
        # Qt would tint it in the selected row of the project.
        out.addPixmap(image, QIcon.Mode.Selected)
    return out
