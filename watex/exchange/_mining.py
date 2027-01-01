"""Write the results for the programs of mines and engineering."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from ..api.typing import PathLike
from ..exceptions import ValidationError, WatexWarning
from ._dxf import write_dxf
from ._omf import write_omf
from ._shapes import Volume, find_shapes


def write_model(items: Any, path: PathLike) -> Path:
    """Write results for Leapfrog, AutoCAD and other 3D programs.

    The other program shows the sections, the blocks, the bodies and
    the boreholes at their true places.

    Parameters
    ----------
    items : object or mapping
        One result, or a name for each one. A result is a
        :class:`~watex.GroundBlock`, such as that of
        :func:`~watex.make_block` or of ``block_`` in
        :class:`~watex.ERT3D`, a :class:`~watex.TargetBodies`, an
        :class:`~watex.OreEstimate`, a
        :class:`~watex.QuarryEstimate`, or :class:`~watex.Boreholes`.
        A section goes with its path, as in
        :func:`~watex.make_block`: ``(ert, [(0, 0), (155, 0)])``.
        A table with ``easting``, ``northing`` and ``elevation`` gives
        places. With ``azimuth``, ``dip`` and ``length`` too, it gives
        boreholes to drill. A :class:`~watex.SiteModel` gives all its
        shapes, so that a file can change its format.
    path : str or path-like
        ``.omf`` for the Open Mining Format 0.9, which holds all the
        values. ``.dxf`` for the surfaces, the sections and the lines
        only.

    Returns
    -------
    Path
        The file.

    See Also
    --------
    read_model : Read such a file.
    write_ert : Write the measurements for another inversion.

    Notes
    -----
    Give the coordinates in metres, in the system of the mine. A
    block follows the hills, and the format wants flat cells, so a
    value can move by half a layer there. The expected grades and the
    chances keep their doubt: in the other program, show the chance
    beside the grade.

    Examples
    --------
    >>> import numpy as np
    >>> import watex as wx
    >>> plan = wx.make_survey(n_electrodes=16, spacing=5)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> rock = mesh.box(depth=(6, np.inf))
    >>> line = wx.Ground2D(mesh, np.where(rock, 900, 90)).simulate(
    ...     plan, random_state=0
    ... )
    >>> ert = wx.ERT().fit(line)
    >>> path = [(500, 200), (575, 200)]
    >>> line = {"P1": (ert, path)}
    >>> file = wx.write_model(line, "site.omf")  # doctest: +SKIP
    """
    path = Path(path)
    kind = path.suffix.lower()
    if kind not in (".omf", ".dxf"):
        raise ValidationError(
            f"{path.name!r}: use a name that ends with .omf for "
            "Leapfrog and the programs of mines, or .dxf for AutoCAD."
        )
    from .. import __version__

    shapes = find_shapes(items)
    notes = f"Written by WATex {__version__}. Distances are in metres."
    if kind == ".omf":
        write_omf(path, shapes, notes)
        return path
    drawn = [s for s in shapes if not isinstance(s, Volume)]
    if len(drawn) < len(shapes):
        warnings.warn(
            "A DXF file holds no cells with values. The blocks are "
            "left out: write them in an .omf file.",
            WatexWarning,
            stacklevel=2,
        )
    write_dxf(path, drawn, notes)
    return path
