"""Everything that SBC asks watex to calculate. No window here."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

import watex as wx
from watex.exceptions import ValidationError
from watex.forward import LayeredEarth

from .project import Fence, LayerModel, Line, Profile, Sounding


def invert_sounding(sounding: Sounding) -> LayerModel:
    """Find the layers under a sounding."""
    ves = wx.VerticalSounding(
        n_layers=sounding.n_layers,
        array=sounding.array,
        error=sounding.error,
    ).fit(_measured(sounding))
    # The ohmic area is not shown here, so neither is its note.
    notes = [n for n in ves.fit_log_ if "ohmic area" not in n]
    return LayerModel(
        ves.resistivity_,
        ves.thickness_,
        dict(ves.segments_),
        ves.layers_,
        ves.covariance_,
        notes,
    )


def start_model(sounding: Sounding) -> LayerModel:
    """Return simple layers to edit by hand, without inversion."""
    rows = _measured(sounding).sort_values("ab2")
    n = sounding.n_layers
    x, y = np.log(rows["ab2"]), np.log(rows["resistivity"])
    edges = np.linspace(x.iloc[0], x.iloc[-1], n + 1)
    middle = np.interp((edges[1:] + edges[:-1]) / 2, x, y)
    # A sounding sees to about 0.4 times AB/2.
    bottom = 0.4 * np.exp(edges[1:-1])
    return LayerModel(np.exp(middle), np.diff(bottom, prepend=0))


def respond(
    sounding: Sounding,
    model: LayerModel,
    ab2: np.ndarray,
    mn2: np.ndarray | None,
) -> np.ndarray:
    """Return the apparent resistivity that the layers give."""
    if sounding.array == "wenner" and mn2 is None:
        mn2 = ab2 / 3
    ground = LayeredEarth(model.resistivity, model.thickness)
    out = ground.response(ab2, mn2)
    if mn2 is not None and sounding.array == "schlumberger":
        out = out * [model.shifts.get(float(m), 1.0) for m in mn2]
    return out


def calculated(sounding: Sounding, model: LayerModel) -> np.ndarray:
    """Return the values at each row of the table, NaN if empty."""
    data = sounding.data
    out = np.full(len(data), np.nan)
    good = (data["ab2"] > 0).to_numpy()
    if not good.any():
        return out
    ab2 = data["ab2"].to_numpy()[good]
    mn2 = data["mn2"].to_numpy()[good]
    # Without MN at each measurement, the inversion uses none.
    known = (mn2 > 0) & (mn2 < ab2) & ("mn2" in sounding.used())
    values = respond(sounding, model, ab2, None)
    if known.any():
        values[known] = respond(
            sounding, model, ab2[known], mn2[known]
        )
    out[good] = values
    return out


def misfit(sounding: Sounding, model: LayerModel) -> float:
    """Return the RMS difference in percent, as watex computes it."""
    data = sounding.data
    ratio = data["resistivity"].to_numpy() / calculated(
        sounding, model
    )
    ratio = ratio[data["use"].to_numpy() & (ratio > 0)]
    if not ratio.size:
        return float("nan")
    return float(100 * np.sqrt(np.mean(np.log(ratio) ** 2)))


def equivalent_models(
    sounding: Sounding,
    model: LayerModel,
    *,
    worse: float = 0.1,
    most: int = 30,
    seed: int = 0,
) -> list[LayerModel]:
    """Return other layers that explain the data almost as well.

    They are drawn from the uncertainty of the inversion. Only those
    with a misfit at most ``worse`` higher are kept: 0.1 for 10
    percent more, and at least half a percent.
    """
    if model.covariance is None:
        raise ValidationError(
            "Invert the sounding first. The equivalent models come "
            "from the uncertainty of the inversion."
        )
    best = np.log(np.append(model.resistivity, model.thickness))
    values, axes = np.linalg.eigh(model.covariance)
    # Directions that the data do not fix can be very long.
    size = np.minimum(np.sqrt(np.maximum(values, 0)), 1.0)
    rng = np.random.default_rng(seed)
    reached = misfit(sounding, model)
    limit = max((1 + worse) * reached, reached + 0.5)
    found = []
    for step in rng.standard_normal((600, len(best))):
        layers = np.exp(best + axes @ (size * step))
        rho, thick = np.split(layers, [model.n_layers])
        other = model.edited(rho, thick)
        if misfit(sounding, other) <= limit:
            found.append(other)
            if len(found) == most:
                break
    return found


def study_profile(profile: Profile) -> wx.ResistivityProfiling:
    """Find where to drill on a profile."""
    return wx.ResistivityProfiling(
        station=profile.station,
        constraints=read_places(profile.constraints),
        buffer=profile.buffer,
        method=profile.method,
    ).fit(profile.used())


def read_places(text: str) -> dict[float, str] | None:
    """Read ``"120 waste site; 250"`` as positions and reasons."""
    found = {}
    for part in re.split(r"[;\n]", text):
        if not part.strip():
            continue
        match = re.fullmatch(
            r"\s*(-?\d+(?:[.,]\d+)?)\s*(?:m\b)?[\s:]*(.*?)\s*", part
        )
        if match is None:
            raise ValidationError(
                f"{part.strip()!r} does not start with a position. "
                "Write each place as: 120 waste site; 250 road"
            )
        place = float(match[1].replace(",", "."))
        found[place] = match[2] or "no drilling"
    return found or None


def invert_line(line: Line) -> wx.ERT:
    """Find the section under a line of electrodes."""
    return line.make_inversion().fit(line.used())


def invert_volume(fence: Fence, lines: list[Line]) -> wx.ERT3D:
    """Find the ground under all the lines, in one inversion."""
    if fence.guessed:
        raise ValidationError(
            "Give the places of the lines first. An inversion in 3D "
            "needs the true distances between them."
        )
    places = fence.used()
    surveys = {}
    for line in lines:
        path = places[places["line"] == line.name]
        if line.name not in fence.hidden and len(path) > 1:
            surveys[line.name] = (line.used(), path)
    names = ["style", "robust", "error", "flatness", "depth"]
    names.append("max_iter")
    options = {name: getattr(fence, name) for name in names}
    # When every line is an IP one, the volume has its polarization.
    used = [line for line in lines if line.name in surveys]
    polarized = all(line.method == "IP" for line in used)
    method = wx.IP3D if used and polarized else wx.ERT3D
    return method(**options).fit(surveys, topography=fence.heights())


def find_bodies(fence: Fence) -> wx.TargetBodies:
    """Find the bodies to drill in the block of the ground."""
    if fence.result is None:
        raise ValidationError(
            "Press Invert in 3D first. The bodies are looked for in "
            "its block."
        )
    block = fence.result.block_
    rho = fence.least_resistivity, fence.most_resistivity
    size = fence.least_ip, fence.most_ip
    limits = {}
    if rho != (None, None):
        limits["resistivity"] = rho
    if size != (None, None):
        if "chargeability" not in block.values:
            raise ValidationError(
                "This block has no chargeability. Leave its limits "
                "empty, or invert lines with IP."
            )
        limits["chargeability"] = size
    if not limits:
        raise ValidationError(
            "Say what a body is: write at least one limit of the "
            "resistivity or of the chargeability."
        )
    return wx.TargetBodies(density=fence.density, **limits).fit(block)


def _measured(sounding: Sounding) -> pd.DataFrame:
    rows = sounding.used()
    if rows.empty:
        raise ValidationError(
            f"{sounding.name} has no measurement. Write AB/2 and the "
            "resistivity in the table."
        )
    return rows
