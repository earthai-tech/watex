"""Check MapShift on the real roads of a town, with known shifts.

Run it from the root of the repository, with the internet. It takes
about one minute.
"""

import numpy as np
import pandas as pd

import watex as wx
from watex.blasting._map_shift import find_crossings
from watex.exceptions import SurveyError

TIMES = 400
TOWN = np.array([(296500, 652300), (298000, 654000)], float)


def try_marks(random, places, crossings, count, wrong, given):
    """Return if the answer is right: None if WATex refuses."""
    real = random.choice(crossings, count, replace=False)
    # The shift of the map, its small errors, and those of the GPS.
    shift = random.normal(0, 10, 2)
    gps = real + shift + random.normal(0, 3, real.shape)
    gps += random.normal(0, 5, real.shape)
    if wrong:
        turn = random.uniform(0, 2 * np.pi)
        gps[0] += 50 * np.array([np.cos(turn), np.sin(turn)])
    marks = pd.DataFrame(gps, columns=["easting", "northing"])
    if given:
        marks[["map_easting", "map_northing"]] = real
    try:
        found = wx.MapShift().fit(marks, None if given else places)
    except SurveyError:
        return None
    away = np.linalg.norm(found.shift_ - shift)
    seen = found.marks_["status"][0] != "good"
    return away, away <= 2.45 * found.shift_error_, seen


def main():
    """Print one row for each way to measure."""
    random = np.random.default_rng(7)
    places = wx.load_places(
        [(295750, 654150), (296050, 654150), (296070, 654370)],
        crs=32630,
        within=2500,
    )
    crossings, _ = find_crossings(places)
    low, high = TOWN
    inside = ((crossings > low) & (crossings < high)).all(axis=1)
    centres = {"town": crossings[inside], "around": crossings[~inside]}
    print({name: len(some) for name, some in centres.items()})
    for given in (True, False):
        for name, chosen in centres.items():
            for count, wrong in ((4, 0), (4, 1), (6, 0), (6, 1)):
                some = [
                    try_marks(
                        random, places, chosen, count, wrong,
                        given,
                    )
                    for _ in range(TIMES)
                ]  # fmt: skip
                done = [s for s in some if s is not None]
                away = np.array([s[0] for s in done])
                inside = np.mean([s[1] for s in done])
                seen = np.mean([s[2] for s in done])
                print(
                    "pointed" if given else "found  ",
                    f"{name:8} {count} marks, {wrong} wrong:",
                    f"answer {len(done) / TIMES:4.0%},",
                    f"error {np.median(away):4.1f} m,",
                    f"over 15 m {np.mean(away > 15):4.0%},",
                    f"in the circle {inside:4.0%},",
                    f"wrong mark seen {seen:4.0%}",
                )


if __name__ == "__main__":
    main()
