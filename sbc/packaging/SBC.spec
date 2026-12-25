# Build the program: pyinstaller sbc/packaging/SBC.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

here = Path(SPECPATH)

analysis = Analysis(
    [str(here / "start.py")],
    # Needed when both packages are installed with pip install -e.
    pathex=[str(here.parents[1]), str(here.parent / "src")],
    # watex loads its modules by name, so PyInstaller can not see them.
    hiddenimports=collect_submodules("watex"),
    datas=collect_data_files("watex")
    + [
        (str(here.parent / "src/sbc/pictures"), "sbc/pictures"),
        (str(here.parent / "src/sbc/news.md"), "sbc"),
    ],
    excludes=["tkinter", "IPython", "pygimli", "simpeg", "pytest"],
)
program = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    exclude_binaries=True,
    name="SBC",
    icon=str(here / "setup/sbc.ico"),
    console=False,
)
COLLECT(program, analysis.binaries, analysis.datas, name="SBC")
