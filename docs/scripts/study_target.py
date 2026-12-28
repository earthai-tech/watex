"""Find leachate on your lines, from resistivity and chargeability.

Usage:
    python study_target.py [files] [--wells file]
        [--resistivity 10] [--chargeability 10]

A file is a Res2dinv file with IP, or a table. The results go to a
new folder, "target_results". The wells are a table with x, top,
bottom and target (1 or 0), and with line, the name of the file
without its end, when there are several. Without files, a simulated
landfill with leachate from 40 to 75 m is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx


def simulate_line():
    """Leachate, clay and metal in 18 m of waste."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, ip = mesh.fill(250), mesh.fill(3)
    waste = mesh.box(depth=(0, 18))
    rho[waste], ip[waste] = 25, 8
    for x, depth, value, size in (
        ((40, 75), (6, 16), 3, 40),
        ((110, 145), (5, 14), 5, 5),
        ((175, 200), (4, 12), 25, 60),
    ):
        body = mesh.box(x=x, depth=depth)
        rho[body], ip[body] = value, size
    ground = wx.Ground2D(mesh, rho, chargeability=ip)
    return ground.simulate(plan, random_state=0)


def main():
    """Invert each line, find the target, and write the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--wells")
    parser.add_argument("--resistivity", type=float, default=10)
    parser.add_argument("--chargeability", type=float, default=10)
    given = parser.parse_args()
    lines = {Path(f).stem: f for f in given.files}
    if not lines:
        lines = {"landfill": simulate_line()}
    results = Path("target_results")
    results.mkdir(exist_ok=True)

    sections = {n: wx.IP().fit(data) for n, data in lines.items()}
    for name, ip in sections.items():
        print(
            f"{name}: misfit {ip.misfit_:.1f} %, {ip.ip_misfit_:.2g} "
            f"for the {ip.ip_}"
        )
    model = wx.TargetSection(
        resistivity=(None, given.resistivity),
        polarization=(given.chargeability, None),
    ).fit(sections)
    if given.wells:
        print("The limits, compared with the wells:")
        print(model.check_wells(given.wells).round(0).to_string())
        model = wx.TargetSection().fit(sections, wells=given.wells)
        print("Each well, predicted by the others:")
        print(model.check_wells().round(0).to_string())
    print(model.zones_.round(1).to_string())
    model.zones_.to_csv(results / "zones.csv")
    model.table_.to_csv(results / "blocks.csv", index=False)
    for name in sections:
        figure = model.plot("all", line=name, title=name)
        figure.savefig(results / f"{name}.png", dpi=200)
        plt.close(figure)


if __name__ == "__main__":
    main()
