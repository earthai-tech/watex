"""Draw the figure of the page about the programs of mines.

It opens the file with another program: pip install omfvista pyvista
"""

import doctest
import os
import tempfile
from pathlib import Path

import omfvista
import pyvista as pv
from matplotlib.colors import ListedColormap
from PIL import Image, ImageOps

from watex.plotting._section import SECTION

DOCS = Path(__file__).parents[1] / "source"
PAGE = DOCS / "getting_started" / "mining_programs.rst"
VALUE = "Chargeability (mV/V)"


def write_site(folder):
    """Run the example of the page, which writes the file."""
    os.chdir(folder)
    test = doctest.DocTestParser().get_doctest(
        PAGE.read_text(), {}, "page", str(PAGE), 0
    )
    doctest.DocTestRunner().run(test, clear_globs=False)
    return Path(folder) / "site.omf"


def draw(path):
    site = omfvista.load_project(str(path))
    view = pv.Plotter(off_screen=True, window_size=(2000, 1000))
    view.set_background("white")
    view.enable_anti_aliasing("ssaa")
    flat = {"ambient": 0.55, "diffuse": 0.5}
    for name in site.keys():  # noqa: SIM118
        item = site[name]
        if name.startswith("Copper line"):
            view.add_mesh(
                item,
                scalars=VALUE,
                cmap=ListedColormap(SECTION),
                show_scalar_bar=False,
                **flat,
            )
        elif name == "Copper body":
            view.add_mesh(
                item, color="#d62728", opacity=0.45, show_edges=True
            )
        elif name == "Copper ground":
            view.add_mesh(item, color="#b9a88a", opacity=0.3)
        elif name == "Holes paths":
            view.add_mesh(item, color="black", line_width=9)
        elif name == "To drill":
            view.add_mesh(item, color="#0b5fff", line_width=9)
    view.camera_position = "xz"
    view.camera.azimuth = -32
    view.camera.elevation = 22
    view.camera.zoom(1.9)
    picture = Image.fromarray(view.screenshot(return_img=True))
    edge = ImageOps.invert(picture.convert("L")).getbbox()
    picture.crop(edge).save(
        DOCS / "images" / "getting_started" / "mining_programs.png"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        draw(write_site(folder))
