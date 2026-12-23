from __future__ import annotations

import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..api.typing import PathLike, SurveyLike
from ..compat.sklearn import NUMBER, validate_params
from ..exceptions import SurveyError
from ..survey import Shot, SpreadSpectrumSurvey
from ._ert import read_ground

# One value of a spectrum. The last fields are always 1, 0 and 0.
_VALUE = np.dtype(
    [
        ("kept", "u1"),
        ("_0", "u1"),
        ("real", "<f8"),
        ("imag", "<f8"),
        ("_1", "<f4", 3),
    ]
)
_CHANNELS = 6
_VOLTAGE = 1


@validate_params(
    {
        "b": [*NUMBER, None],
    }
)
def read_srs(
    data: PathLike | Sequence[PathLike],
    *,
    b: float | None = None,
    topography: SurveyLike | None = None,
) -> SpreadSpectrumSurvey:
    """Read the ``.SRS`` files of a spread-spectrum survey.

    These files hold the spectra of the current and of each channel,
    for each repeat of the signal. WATex reads these, and not the
    results that the instrument computed from them.

    Parameters
    ----------
    data : str, path-like or list
        A file, a folder, a name with a star such as ``"L22/*.SRS"``,
        or a list of files.
    b : float, optional
        Position of the second current electrode (m). By default it
        is taken as infinitely far, as in a pole-dipole survey: the
        position in the file is often only a default value.

    topography : str, path-like or DataFrame, optional
        A table with ``x`` and ``elevation`` (m).

    Returns
    -------
    SpreadSpectrumSurvey
        What WATex decided is listed in ``survey.log``.

    Examples
    --------
    >>> import watex as wx
    >>> survey = wx.read_srs("L22/*.SRS")  # doctest: +SKIP
    >>> wx.SSIP().fit(survey)  # doctest: +SKIP
    """
    files = _find(data)
    far = np.inf if b is None else float(b)
    shots, written, notes = [], set(), []
    for file in files:
        shot, there, lost = _read(file, far)
        shots.append(shot)
        written.add(there)
        if lost:
            notes.append(
                f"{shot.name} was stopped during a repeat. Only its "
                f"first {len(shot.current)} complete repeats were "
                "read."
            )
    ground = None if topography is None else read_ground(topography)
    survey = SpreadSpectrumSurvey(shots, ground)
    survey.log.extend(notes)
    if b is None:
        places = ", ".join(f"{x:g}" for x in sorted(written))
        survey.log.append(
            "The second current electrode was taken as infinitely "
            f"far. The files say {places} m. If this is its real "
            "place, give it with `b`."
        )
    return survey


def _find(data: PathLike | Sequence[PathLike]) -> list[Path]:
    if not isinstance(data, (str, Path)):
        files = [Path(file) for file in data]
    elif "*" in Path(data).name:
        files = sorted(Path(data).parent.glob(Path(data).name))
    elif Path(data).is_dir():
        files = sorted(
            file
            for file in Path(data).iterdir()
            if file.suffix.lower() == ".srs"
        )
    else:
        files = [Path(data)]
    if not files:
        raise SurveyError(f"No .SRS file matches {str(data)!r}.")
    for file in files:
        if not file.is_file():
            raise SurveyError(f"There is no file {str(file)!r}.")
    return files


class _Cursor:
    """Read values one after the other."""

    def __init__(self, raw: bytes) -> None:
        self.raw, self.at = raw, 0

    def take(self, kinds: str) -> tuple:
        out = struct.unpack_from("<" + kinds, self.raw, self.at)
        self.at += struct.calcsize("<" + kinds)
        return out

    def text(self) -> str:
        size = self.take("i")[0]
        if not 0 <= size < 256:
            raise ValueError
        out = self.raw[self.at : self.at + size]
        self.at += size
        return out.split(b"\0")[0].decode("ascii", "replace")

    def spectra(self) -> tuple[int, int, np.ndarray]:
        """Return the channels, the frequencies and the values."""
        _, channels, _, count, _, _, size = self.take("7i")
        if min(channels, count, size) < 1 or size % (channels * count):
            raise ValueError
        values = np.frombuffer(self.raw, _VALUE, size, self.at)
        self.at += values.nbytes
        spectrum = values["real"] + 1j * values["imag"]
        spectrum[values["kept"] == 0] = np.nan
        return channels, count, spectrum


def _read(path: Path, b: float) -> tuple[Shot, float, int]:
    try:
        return _parse(_Cursor(path.read_bytes()), path.stem, b)
    except (struct.error, ValueError) as error:
        raise SurveyError(
            f"{path.name!r} is not a complete .SRS file."
        ) from error


def _parse(
    file: _Cursor, name: str, b: float
) -> tuple[Shot, float, int]:
    _, stations, _ = file.take("3i")
    file.text()  # The project.
    _, a, _, there, _, _, _ = file.take("i4f2i")
    base, count, _ = file.take("f2i")
    file.text()  # The name of the shot.
    file.take("2ifiB")
    file.text()  # The station that records the current.
    file.take("2f")
    if not (base > 0 and 0 < stations < 1000 and 0 < count < 10000):
        raise ValueError
    places = []
    for _ in range(stations):
        file.take("i")
        file.text()
        file.take("2i")
        flags = file.take("3h" * _CHANNELS)[::3]
        file.take("B")
        spots = file.take("4f" * _CHANNELS)
        file.take("2d")  # Longitude and latitude.
        file.take("f")
        places += [
            (spots[4 * i], spots[4 * i + 2])
            for i, flag in enumerate(flags)
            if flag == _VOLTAGE
        ]
    one, first, current = file.spectra()
    channels, second, voltage = file.spectra()
    if one != 1 or first != count or second != count:
        raise ValueError
    if channels != len(places):
        raise ValueError
    m, n = np.array(places, dtype=float).T
    # In the file, the channels of one frequency are side by side.
    voltage = voltage.reshape(-1, count, channels)
    current = current.reshape(-1, count)
    # A recording that was stopped can miss the last repeat of one.
    whole = min(len(current), len(voltage))
    lost = max(len(current), len(voltage)) - whole
    return (
        Shot(
            name=name,
            a=a,
            b=b,
            m=m,
            n=n,
            frequency=base * np.arange(1, count + 1),
            current=current[:whole],
            voltage=voltage[:whole].transpose(2, 0, 1),
        ),
        there,
        lost,
    )
