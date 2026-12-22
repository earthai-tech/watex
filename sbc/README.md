# SBC

SBC is a desktop application for resistivity surveys. It opens your field files, finds the layers or the section, and lets you change the result by hand. [WATex](https://github.com/earthai-tech/watex/tree/v2) does the calculations.

![A sounding in SBC, with its layers and the equivalent models](images/sounding.png)

## What it does

| Data | What you get |
| --- | --- |
| Soundings (VES) | Layers with their 95% intervals. Drag them with the mouse, split or delete them, and see the equivalent models |
| Several soundings | The measured section and the section of the layers, along the line |
| Profiles (ERP) | The station to drill, with the places to avoid |
| Lines of electrodes (ERT, IP) | Measured, calculated and true sections, with topography |

![Resistivity and polarization of a line in SBC](images/line.png)

## Start it

With Python 3.11 or later, from a copy of this repository:

```bash
pip install -e . -e ./sbc
sbc
```

On Windows without Python, each run of the [SBC workflow](https://github.com/earthai-tech/watex/actions/workflows/sbc.yml) builds a folder named `SBC for Windows`. Download it (this needs a GitHub account), extract it, and open `SBC.exe`. The program is not signed, so Windows can show a warning the first time.

## Use it

1. **Open the data** with `File > Open data`, or drop the files on the window. `File > Examples` has data to try. SBC finds out what a file holds, and asks for the columns when it can not.
2. **Check the measurements** in the table. Untick `Use` to leave one out.
3. **Press Invert** (F5). `Stop` ends a long calculation at its next step.
4. **Change the layers** of a sounding: drag them on the graph, click with the right button, or write in the table. `Undo` goes back.
5. **Save** the project (`.sbc`), the figure, or the results as a table.

| Files | Formats |
| --- | --- |
| Soundings and profiles | CSV, text, Excel |
| ERT and IP lines | Res2dinv `.dat`, `.WDA`, or a table of electrodes |

A project keeps the data, the settings and the layers of the soundings. It does not keep the ERT and IP sections: press Invert to calculate them again.

## Layout

SBC follows the programs that geophysicists know. The curve beside the layers, and the layers that follow the mouse, come from IX1D. The table of the layers, and the measured section over the section of the layers, come from IPI2Win. The colors of the sections are those of RES2DINV.

## For developers

```bash
pip install -e . -e "./sbc[dev]"
pytest sbc/tests -c sbc/pyproject.toml
```

`project.py`, `calculations.py` and `reading.py` have no window, so they can be tested and used alone. To build the program for Windows: `pip install "./sbc[exe]"`, then `pyinstaller sbc/packaging/SBC.spec`.
