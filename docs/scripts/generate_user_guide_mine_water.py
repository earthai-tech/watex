"""Draw the figures of the pages about the water of a mine."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"
WET = [5, 6, 7, 10, 11]
PILOT = {
    "aeration and filtration": {"iron": (80, 95)},
    "coagulation and filtration": {
        "turbidity": (98.8, 99.7),
        "lead": (50, 80),
        "iron": (50, 80),
    },
}
STEPS = [
    "aeration and filtration",
    "coagulation and filtration",
    "reverse osmosis",
    "limestone filter",
    "chlorination",
]


def save(ax, name):
    """Save a figure where the page looks for it."""
    ax.figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Draw one figure for each tool."""
    mine = wx.simulate_mine_water()
    pit = wx.PitInflow(
        radius=150,
        depth=50,
        conductivity=(3e-7, 3e-6),
        recharge=100,
        floor_conductivity=1e-7,
        rain=1200,
    ).fit()
    save(pit.plot(), "pit_inflow.png")

    source = wx.WaterSource(wet_months=WET).fit(mine.samples)
    save(source.plot(), "water_source.png")
    save(source.plot("arsenic"), "water_source_arsenic.png")

    train = wx.TreatmentTrain(
        STEPS, removals=PILOT, recovery={"reverse osmosis": 0.75}
    ).fit(source)
    save(train.plot(), "treatment_train.png")

    needed = ["e_coli", "turbidity", "ph", "chlorine", "arsenic"]
    gate = wx.BatchRelease(needed).fit(mine.batches)
    save(gate.plot(), "batch_release.png")

    shares = wx.WaterShares(
        {"drinking": 50, "irrigation": 100, "industry": 450},
        recovery={"drinking": 0.75},
    ).fit(mine.flow)
    save(shares.plot(), "water_shares.png")

    field = wx.WaterSource(wet_months=WET, use="irrigation")
    plan = wx.IrrigationPlan(100, area=2, crop="maize")
    plan.fit(field.fit(mine.samples))
    save(plan.plot(), "irrigation_plan.png")

    lines = pd.DataFrame(
        [
            ("water sold", "income", "m3", 500, 450, 520, None),
            ("chemicals", "cost", "m3", 190, 150, 260, None),
            ("energy", "cost", "m3", 60, 45, 90, None),
            ("staff", "cost", "year", 24e6, 22e6, 30e6, None),
            ("analyses", "cost", "year", 6e6, 5e6, 9e6, None),
            ("plant", "investment", None, 90e6, 80e6, 130e6, 12),
        ],
        columns=[
            *("name", "kind", "basis", "amount", "low", "high"),
            "life",
        ],
    )
    cost = wx.ServiceCost(700, load=(0.5, 0.8, 1)).fit(lines)
    save(cost.plot(), "service_cost.png")
    save(cost.plot_effects(), "service_cost_effects.png")


if __name__ == "__main__":
    main()
