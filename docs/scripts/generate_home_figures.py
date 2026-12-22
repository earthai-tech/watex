"""Draw the pictures of the home page.

The curve at the top is the measured profile of Gbalo, line 3. The
station with the drill is the one that ``ResistivityProfiling``
finds. The ground under the curve is only a drawing.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx

OUTPUT = Path(__file__).parents[1] / "source" / "_static" / "home"
WIDTH, HEIGHT = 640, 470
SURFACE, WEATHERED, FRESH = 205, 268, 372


def path_of(x, y):
    """Return the SVG path of a line."""
    points = [f"{a:.0f} {b:.0f}" for a, b in zip(x, y, strict=True)]
    return "M" + " L".join(points)


def layer(x, top, shift, waves):
    """Return a layer that goes from ``top`` to the bottom."""
    y = top + waves * np.sin(x / 90 + shift)
    return f"{path_of(x, y)} L{WIDTH} {HEIGHT} L0 {HEIGHT} Z"


def make_ground():
    erp = wx.ResistivityProfiling().fit(wx.datasets.load_gbalo(line=3))
    profile = erp.data_
    station = profile["station"].to_numpy()
    rho = profile["resistivity"].to_numpy()

    def to_x(value):
        part = (value - station[0]) / (station[-1] - station[0])
        return 40 + part * (WIDTH - 80)

    x = to_x(station)
    y = 160 - (rho - rho.min()) / (rho.max() - rho.min()) * 100
    drill = to_x(erp.station_)
    left, right = to_x(erp.zone_["station"].iloc[[0, -1]].to_numpy())
    lowest = y.max()
    across = np.arange(0, WIDTH + 1, 8)
    electrodes = "".join(
        f'<path d="M{a:.0f} {SURFACE - 9} v16"/>' for a in x
    )
    text = 'font-family="system-ui, sans-serif" font-size="13"'
    return f"""\
<svg class="wx-ground" viewBox="0 0 {WIDTH} {HEIGHT}" role="img"
 aria-label="A measured resistivity profile. Its lowest value, at \
{erp.station_:.0f} metres, is where to drill.">
<rect width="{WIDTH}" height="{HEIGHT}" fill="#f6fbfe"/>
<rect x="{left:.0f}" y="34" width="{right - left:.0f}"
 height="{SURFACE - 34}" fill="#f7931e" opacity=".16"/>
<path d="{layer(across, SURFACE, 0, 0)}" fill="#e2b77c"/>
<path d="{layer(across, WEATHERED, 1, 7)}" fill="#b98a5c"/>
<path d="{layer(across, FRESH, 2, 9)}" fill="#6d6a70"/>
<path d="M{drill - 34:.0f} 262 L{drill + 26:.0f} 262 \
L{drill + 12:.0f} 360 L{drill + 34:.0f} {HEIGHT} \
L{drill - 14:.0f} {HEIGHT} L{drill - 24:.0f} 350 Z" fill="#1b9fd4"/>
<g fill="none" stroke="#d8f2fd" stroke-width="2.5"
 stroke-linecap="round" stroke-dasharray="8 20">
<path class="wx-flow" d="M{drill - 24:.0f} 455 V275"/>
<path class="wx-flow" d="M{drill + 22:.0f} 460 V280"/>
</g>
<path d="M{drill:.0f} {SURFACE - 46} V420" stroke="#0a3d56"
 stroke-width="7"/>
<path d="M{drill:.0f} {SURFACE - 46} V420" stroke="#ffffff"
 stroke-width="2"/>
<path d="M0 {SURFACE} H{WIDTH}" stroke="#5f7d3a" stroke-width="5"/>
<g stroke="#0a3d56" stroke-width="3">{electrodes}</g>
<path class="wx-curve" pathLength="1" d="{path_of(x, y)}" fill="none"
 stroke="#0b6f94" stroke-width="3.5" stroke-linejoin="round"/>
<circle cx="{drill:.0f}" cy="{lowest:.0f}" r="7" fill="#f7931e"
 stroke="#ffffff" stroke-width="2.5"/>
<g {text} fill="#10303f">
<text x="40" y="24">Resistivity measured at Gbalo, line 3</text>
<text x="{right + 12:.0f}" y="{lowest + 5:.0f}" font-weight="700">\
{erp.resistivity_:.0f} ohm.m at {erp.station_:.0f} m: drill here</text>
<text x="40" y="243">Weathered layer</text>
<text x="40" y="330" fill="#ffffff">Fissured rock</text>
<text x="40" y="440" fill="#ffffff">Fresh rock</text>
<text x="{drill + 48:.0f}" y="440" fill="#ffffff">Fracture zone \
with water</text>
</g>
</svg>
"""


def simulate_bodies():
    """Clay on the left and salt water on the right."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    clay = mesh.box(x=(35, 60), depth=(3, 14))
    salt = mesh.box(x=(95, 120), depth=(3, 14))
    rho, m = mesh.fill(200), mesh.fill(5)
    rho[clay | salt] = 30
    m[clay] = 60
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    return ground.simulate(plan, random_state=0)


def rank_sites():
    """Rank sites of Bagoue that the model never saw."""
    known = wx.datasets.load_bagoue()
    known = known[known["flow"] > 0]
    learn = known.sample(320, random_state=0)
    new = known.drop(learn.index).drop(columns="flow")
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type", "geology"],
        random_state=0,
    ).fit(learn)
    return study, study.predict(new)


def make_cards():
    """Draw one small figure for each card."""
    ip = wx.IP().fit(simulate_bodies())
    study, sites = rank_sites()
    steps = pd.DataFrame(
        {"flow": [2, 4, 6, 8], "drawdown": [2.4, 5.5, 9.7, 14.7]}
    )
    sounding = wx.datasets.load_boundiali(sounding="SE4")
    line = wx.datasets.load_gbalo(line=3)
    draw = {
        "profile": wx.ResistivityProfiling().fit(line).plot,
        "sounding": wx.VerticalSounding().fit(sounding).plot,
        "section": lambda ax: ip.plot("section", ax, title=""),
        "polarization": lambda ax: ip.plot("ip", ax, title=""),
        "pumping": wx.StepDrawdownTest().fit(steps).plot,
        "ranking": lambda ax: study.plot(sites, ax, n_sites=8),
    }
    for name, plot in draw.items():
        figure, ax = plt.subplots(
            figsize=(7, 3.8), layout="constrained"
        )
        plot(ax)
        for legend in (*figure.legends, ax.get_legend()):
            if legend is not None:
                legend.remove()
        figure.savefig(OUTPUT / f"card-{name}.png", dpi=130)
        plt.close(figure)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    file = OUTPUT / "ground.svg"
    file.write_text(make_ground(), encoding="utf-8")
    make_cards()
