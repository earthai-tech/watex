"""Choose where and how deep to drill, from maps and boreholes.

Run it in the folder that holds the files::

    python study_agnibilekrou.py
"""

import pandas as pd

import watex as wx

MAPS = {  # village: its file, and the depth of the rock (m)
    "N'guessankro": ("nguessankro_map.csv", 45),
    "Siakakro": ("siakakro_map.csv", 33),
    "Mossikro": ("mossikro_map.csv", 50),
}
AB, MN = 3000, 20
ROCK = "SCHISTE"
MAX_CHANCE = 0.3


def find_places():
    """Return the places on the axes that luck does not explain."""
    tables = []
    for village, (file, _) in MAPS.items():
        survey = wx.read_gradient(file, ab=AB, mn=MN)
        model = wx.ResistivityMap().fit(survey)
        for note in survey.attrs["log"]:
            if not note.startswith("Column"):
                print(f"{village}: {note}")
        ax = model.plot(max_chance=MAX_CHANCE)
        ax.figure.savefig(f"axes_{file[:-8]}.png", dpi=150)
        tables.append(model.sites_.assign(village=village))
    places = pd.concat(tables, ignore_index=True)
    return places[places["chance"] <= MAX_CHANCE]


def plan_depth():
    """Return the depth to drill under the weathered zone."""
    boreholes = wx.read_boreholes("boreholes.csv", west=True)
    same = boreholes["formation"].str.contains(ROCK)
    model = wx.InflowDepth(below="weathered").fit(boreholes[same])
    print(model.summary())
    return model.depth_


def main():
    """Write the program of the field team."""
    places, below = find_places(), plan_depth()
    rock = {village: depth for village, (_, depth) in MAPS.items()}
    places["depth"] = places["village"].map(rock) + below
    places = places.sort_values("chance").round(2)
    places.to_csv("program.csv", index=False)
    print(places[["village", "line", "station", "chance"]])
    print("Written: program.csv")


if __name__ == "__main__":
    main()
