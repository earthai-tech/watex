![SBC, Geophysical Imaging](design/logo.svg)

# SBC, Geophysical Imaging

SBC is a desktop application for resistivity surveys. It opens your field files, finds the layers or the section, and lets you change the result by hand. [WATex](https://github.com/earthai-tech/watex/tree/v2) does the calculations.

![A sounding in SBC, with its layers and the equivalent models](images/sounding.png)

## What it does

| Data | What you get |
| --- | --- |
| Soundings (VES) | Layers with their 95% intervals. Drag them with the mouse, split or delete them, and see the equivalent models |
| Several soundings | The measured section and the section of the layers, along the line |
| Profiles (ERP) | The station to drill, with the places to avoid |
| Lines of electrodes (ERT, IP) | Measured, calculated and true sections |
| Several frequencies (SIP) and spread-spectrum recordings (SSIP) | Sections of the resistivity and of the phase, without the coupling between the cables, and the spectrum of each block |

Every line can have a topography. The section and the calculation follow the ground.

![An SSIP line on a hill in SBC](images/ssip.png)

The [documentation](../docs/source/app/index.rst) has a first inversion with pictures, and explains every setting.

## Start it

With Python 3.11 or later, from a copy of this repository:

```bash
pip install -e . -e ./sbc
sbc
```

On Windows without Python, take the installer in the [releases](https://github.com/earthai-tech/watex/releases?q=sbc-v), without an account, and open it: license, folder, installation, and SBC opens. `SBC without installation`, the program alone in a folder, is in each run of the [checks of `v2`](https://github.com/earthai-tech/watex/actions/workflows/checks.yml?query=branch%3Av2), which needs a GitHub account. From 0.25, SBC tells when a new version is out and installs it: see [the releases](#publish-a-version). The program is not signed, so Windows can show a warning the first time.

On Linux without Python, take `SBC-<version>-amd64.deb` (Ubuntu, Debian, Mint) or `SBC-x86_64.AppImage` (one file for the other systems) in the same releases, from 0.26. The single file updates itself; the package belongs to the system, so SBC only tells that a new one is out.

## Use it

1. **Open the data** with `File > Open data`, or drop the files on the window. `File > Examples` has data to try. SBC finds out what a file holds, and asks for the columns when it can not. Select the `.SRS` files of a line together, or drop their folder.
2. **Check the measurements** in the table. Untick `Use` to leave one out.
3. **Press Invert** (F5). The tab `Messages` shows each iteration, the time and the curve of the misfit. `Stop` ends a long calculation at its next step. The double arrows at the edges fold the panels, and `Figure alone` (F11) folds them all.
4. **Give the topography** of a line with the button `Topography`: open a table, paste it from Excel, or write it. The distances can be horizontal, or measured on the slope.
5. **Change the layers** of a sounding: drag them on the graph, click with the right button, or write in the table. `Undo` goes back.
6. **Save** the project (`.sbc`), the figure, or the results as a table.

A `?` beside each setting explains it. The button `Help` (F1) opens the page of the method that you are using, the references of the methods, and the versions of the software.

| Files | Formats |
| --- | --- |
| Soundings and profiles | CSV, text, Excel |
| ERT and IP lines | Res2dinv `.dat`, `.WDA`, or a table of electrodes |
| SIP lines | One Res2dinv `.dat` for each frequency, or a table with a column `frequency` |
| SSIP lines | `.SRS` recordings |
| Topography | CSV, text, Excel |

A project keeps the data, the settings, the layers and the sections. SBC never changes a field file.

## If something goes wrong

SBC keeps a copy of an unsaved project every two minutes. After an accident, it offers this copy at the next start. A problem that nobody expected shows a message and SBC stays open. The details are in `sbc.log`, whose place is in the message. Join it, with `Help > About SBC > Copy the versions`, to an [issue](https://github.com/earthai-tech/watex/issues).

## Layout

SBC follows the programs that geophysicists know. The curve beside the layers, and the layers that follow the mouse, come from IX1D. The table of the layers, and the measured section over the section of the layers, come from IPI2Win. The colors of the sections are those of RES2DINV.

## In memory of Professor Sombo Boko Célestin

SBC carries the initials of Professor **Sombo Boko Célestin**, an eminent professor of geophysics in Côte d'Ivoire, who died on 5 October 2026.

At the Université Félix Houphouët-Boigny, in Abidjan, he founded and directed the Laboratory of Applied Geophysics. He trained generations of Ivorian geophysicists, and the author of SBC is one of them.

His laboratory, part of the LGRME since 2022, and his students carry on his work. This software is dedicated to him, with respect and gratitude.

## License

SBC is free for 30 days. After that, it asks for a license key: open `Help > License`, press `Copy the request`, and send the message to the author, Laurent Kouadio (kouadio.laurent@inphb.ci). SBC checks the key without internet. The text is in [LICENSE](LICENSE). WATex, which does the calculations, stays under the BSD 3-Clause license, and so do the versions of SBC up to 0.3.0.

## For developers

```bash
pip install -e . -e "./sbc[dev]"
pytest sbc/tests -c sbc/pyproject.toml
```

`project.py`, `storage.py`, `calculations.py`, `reading.py` and `help.py` have no window, so they can be tested and used alone. To build the program for Windows: `pip install "./sbc[exe]"`, then `pyinstaller sbc/packaging/SBC.spec`. The installer comes from `sbc/packaging/SBC.iss`, with [Inno Setup](https://jrsoftware.org/isinfo.php). On Linux, the same `SBC.spec` and then `sbc/packaging/linux/build.sh` make the package and the single file, and `try.sh` beside it tries them. Build on the oldest system that you want to support: the workflow uses Ubuntu 22.04. The logo and the splash are in `design/`: after a change there, `node sbc/design/render.js` draws the pictures again.

The keys are signed (Ed25519). `src/sbc/license.py` has the public half, and `keys/sbc_keys.py` is the program of the author, who alone has the secret half. Never put a file `secret-key.pem` in the repository.

## Publish a version

1. Write the new number in `src/sbc/__init__.py`, and what changed in `src/sbc/news.md`, `docs/source/app/start/versions.rst` and the changelog. SBC shows `news.md` to the user, so write what they can do now.
2. Put it on `v2`, and wait until the workflow `checks` is green there.
3. Push a tag with the same number: `git tag sbc-v0.26.0 && git push origin sbc-v0.26.0`.
4. When the release is there, write its number in `SBC` of `docs/source/conf.py`: the documentation then downloads this version.

The workflow `sbc-release.yml` then builds and tries the programs for Windows and Linux, and publishes them in the [releases](https://github.com/earthai-tech/watex/releases) of WATex. Every SBC finds it there within a day. To take a version back, delete its release: SBC no longer proposes it, but it stays where it is already installed.

These releases must stay public, because each installed SBC reads them without an account. If the code of SBC moves to a private repository, its workflow must publish the installer in the same place, with a token that can write releases in `earthai-tech/watex`. The versions already installed then go on without a change. The address is `PUBLIC` in `src/sbc/updates.py`; a new address only reaches a user after one more update from the old one.
