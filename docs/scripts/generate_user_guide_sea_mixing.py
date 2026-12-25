"""Draw the figures of the page on the mixing with sea water."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
IMAGES = SOURCE / "images"
DATA = SOURCE / "user_guide" / "hydrogeology" / "data"
# Sea water and fresh water of the two rivers (mg/L).
IONS = {
    "Cl": (19800, 9),
    "Na": (11030, 8),
    "Mg": (1314, 5),
    "Ca": (422, 11),
    "K": (408, 2),
    "SO4": (2776, 5),
    "HCO3": (107, 62),
}
RIVERS = {"North": (9, 0.03), "South": (9, 0.08)}


def make_estuary(seed=3):
    """Invent two rivers, from fresh water down to the lagoon."""
    random = np.random.default_rng(seed)

    def noisy(values, spread=0.05):
        return values * np.exp(
            spread * random.normal(size=len(values))
        )

    parts = []
    for name, (n, most) in RIVERS.items():
        share = most * np.linspace(0, 1, n) ** 2
        share *= np.exp(0.15 * random.normal(size=n))
        part = pd.DataFrame(
            {
                "site": [f"{name[0]}{k}" for k in range(1, n + 1)],
                "river": name,
            }
        )

        for ion, (sea, fresh) in IONS.items():
            local = noisy(np.full(n, float(fresh)), 0.12)
            mixed = share * sea + (1 - share) * local
            part[ion] = noisy(mixed).round(1)
        # Iron settles with the salt, and the mud gives manganese.
        iron = noisy(0.9 * np.exp(-share / 0.012) + 0.08, 0.15)
        part["Fe"] = iron.round(3)
        part["Mn"] = noisy(0.04 + 6 * share, 0.15).round(3)
        part["Zn"] = noisy(np.full(n, 0.03), 0.2).round(3)
        lead = noisy(np.full(n, 0.005), 0.4)
        part["Pb"] = [
            f"{v:.4f}" if v >= 0.005 else "<0.005" for v in lead
        ]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def save(ax, name):
    """Write a figure of the page."""
    file = IMAGES / "user_guide" / f"{name}.png"
    ax.figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def make_figures():
    """The shares, all the substances and one metal."""
    mixing = wx.SeawaterMixing(group="river").fit(DATA / "estuary.csv")
    save(mixing.plot("shares"), "sea_mixing_shares")
    save(mixing.plot(), "sea_mixing_deviations")
    save(mixing.plot("mixing", substance="iron"), "sea_mixing_iron")


if __name__ == "__main__":
    make_estuary().to_csv(DATA / "estuary.csv", index=False)
    make_figures()
