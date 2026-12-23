# Build the program of the author: pyinstaller sbc/keys/SBC-Keys.spec
from pathlib import Path

here = Path(SPECPATH)

analysis = Analysis(
    [str(here / "sbc_keys.py")],
    pathex=[str(here.parent / "src")],
    excludes=["tkinter", "watex", "matplotlib", "pandas", "scipy"],
)
EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    name="SBC-Keys",
    icon=str(here.parent / "packaging/setup/sbc.ico"),
    console=False,
)
