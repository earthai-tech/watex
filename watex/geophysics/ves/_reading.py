"""What the layers of a sounding can mean for a borehole."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.registry import Reference, register
from ...decorators import with_docs
from ...exceptions import ValidationError
from ...utils.validation import check_option, short

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ._sounding import VerticalSounding

_Z95 = 1.96
# The soil is the first layer, down to this depth (m).
_SOIL = 3.0
# A layer this part of the depth of the last reading is not seen well.
_DEEP = 0.5

#: Limits of the weathered ground: upper resistivity (ohm.m), name and
#: prospect. Table 1 of Akanbi (2018).
WEATHERED = (
    (50.0, "Clay", "poor"),
    (150.0, "Sand and clay", "moderate"),
    (400.0, "Sand and gravel", "good"),
    (np.inf, "Hardpan or dry ground", "poor"),
)
#: The same for the rock under it.
ROCK = (
    (600.0, "Fractured rock", "good"),
    (1800.0, "Slightly weathered rock", "moderate"),
    (np.inf, "Fresh rock", "negligible"),
)
#: Protection by the conductance of the cover (S): lower limit and
#: name. Henriet (1976), modified by Oladapo et al. (2004).
PROTECTION = (
    (10.0, "excellent"),
    (5.0, "very good"),
    (0.7, "good"),
    (0.2, "moderate"),
    (0.1, "weak"),
    (0.0, "poor"),
)


@register(
    "ves.interpretation",
    summary="Ground, rock and protection under a sounding",
    status="experimental",
    assumptions=(
        "Hard rock under a weathered ground. The limits come from "
        "south-western Nigeria: a borehole nearby must confirm them. "
        "Clay, salt water and wet sand can have the same resistivity."
    ),
    reference=Reference(
        authors=("Akanbi, O. A.",),
        year=2018,
        title=(
            "Hydrogeological characterisation and prospect of "
            "basement aquifers of Ibarapa region, southwestern "
            "Nigeria"
        ),
        journal="Applied Water Science",
        volume="8",
        pages="89",
        doi="10.1007/s13201-018-0731-9",
    ),
)
@dataclass(frozen=True)
class SoundingInterpretation:
    """What the layers of a sounding can mean.

    :meth:`watex.VerticalSounding.interpret` makes it.

    Attributes
    ----------
    layers : DataFrame
        One row for each layer: its depths, its resistivity, the
        ``ground`` it can be, what it can be ``also`` inside the 95
        percent interval, and its ``prospect`` for water.
    curve_type : str
        Shape of the curve: H, K, A or Q, or several letters from
        four layers on.
    rock_depth : float
        Depth of the last layer when it is more resistive (m), or NaN.
    rock_interval : tuple of float
        Its 95 percent interval (m).
    conductance : float
        Sum of thickness / resistivity over the last layer (S).
    transverse_resistance : float
        Sum of thickness x resistivity over the last layer (ohm.m2).
    protection : str
        How well this cover protects the water from the surface.
    notes : list of str
        What to remember, and what the sounding cannot tell.
    """

    layers: pd.DataFrame
    curve_type: str
    rock_depth: float
    rock_interval: tuple[float, float]
    conductance: float
    transverse_resistance: float
    protection: str
    notes: list[str] = field(default_factory=list)
    _model: Any = field(default=None, repr=False, compare=False)

    def __str__(self) -> str:
        lines = [f"Interpretation of a sounding, {self.curve_type}"]
        for i, row in self.layers.iterrows():
            to = (
                f"to {short(row['bottom'])} m"
                if np.isfinite(row["bottom"])
                else "and below"
            )
            text = (
                f"  {i}. {short(row['top'])} m {to}: {row['ground']}, "
                f"{short(row['resistivity'])} ohm.m"
            )
            if row["prospect"]:
                text += f", {row['prospect']} prospect"
            lines.append(text)
        lines += [f"  - {note}" for note in self.notes]
        return "\n".join(lines)

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: Any = "all",
        ax: Any = None,
        *,
        xscale: str = "log",
        grid: str | Mapping[str, Any] | None = None,
        shape: str | float | None = None,
        axis_color: str | Mapping[str, str] | None = None,
    ) -> Axes | Figure:
        """Draw the sounding with its ground.

        Parameters
        ----------
        kind : str or list of str, default="all"
            As in :meth:`watex.VerticalSounding.plot`.
        ax : matplotlib Axes or sequence of them, optional
            Axes to draw on, one for each view.
        xscale : {"log", "linear"}, default="log"
            Scale of AB/2.
        %(curve_look)s

        Returns
        -------
        matplotlib Axes for one view, Figure for several
        """
        from ._plot import draw_views

        check_option(xscale, ("log", "linear"), "xscale")
        return draw_views(
            *(self._model, kind, ax, xscale, grid, axis_color, shape),
            reading=self,
        )


def curve_type(resistivity: np.ndarray) -> str:
    """Return the letters of a curve, one for three layers."""
    if len(resistivity) == 1:
        return "one layer"
    up = np.diff(resistivity) > 0
    if len(resistivity) == 2:
        return "rising curve" if up[0] else "falling curve"
    letters = {
        (False, True): "H",
        (True, False): "K",
        (True, True): "A",
        (False, False): "Q",
    }
    pairs = zip(up[:-1].tolist(), up[1:].tolist(), strict=True)
    return "type " + "".join(letters[pair] for pair in pairs)


def interpret(
    model: VerticalSounding,
    geology: str | Mapping[str, tuple[float, float]],
) -> SoundingInterpretation:
    """Read the layers of a fitted sounding."""
    own = _read_geology(geology)
    table = model.layers_
    rho = model.resistivity_
    n = len(rho)
    depth = model.depth_
    low, high = _depth_interval(model)
    rising = n > 1 and rho[-1] > rho[-2]
    rows = []
    for i in range(n):
        classes = own
        role = "layer"
        if own is None:
            role = "rock" if rising and i == n - 1 else "weathered"
            classes = ROCK if role == "rock" else WEATHERED
            if i == 0 and n > 1 and depth[0] <= _SOIL:
                role = "soil"
        row = table.iloc[i]
        ground, prospect, also = _name(
            classes,
            rho[i],
            row["resistivity_low"],
            row["resistivity_high"],
        )
        if role == "soil":
            ground, prospect, also = "Soil", "", ""
        rows.append(
            {
                "top": depth[i - 1] if i else 0.0,
                "bottom": depth[i] if i < n - 1 else np.inf,
                "bottom_low": low[i] if i < n - 1 else np.nan,
                "bottom_high": high[i] if i < n - 1 else np.nan,
                "resistivity": rho[i],
                "ground": ground,
                "also": also,
                "prospect": prospect,
            }
        )
    layers = pd.DataFrame(
        rows, index=pd.RangeIndex(1, n + 1, name="layer")
    )
    thickness = model.thickness_
    conductance = float(np.sum(thickness / rho[:-1]))
    protection = (
        next(
            name for least, name in PROTECTION if conductance >= least
        )
        if n > 1
        else ""
    )
    rock = float(depth[-1]) if rising else float("nan")
    interval = (
        (float(low[-1]), float(high[-1]))
        if rising
        else (float("nan"), float("nan"))
    )
    notes = _explain(
        model,
        layers,
        own is not None,
        rock,
        interval,
        conductance,
        protection,
    )
    return SoundingInterpretation(
        layers=layers,
        curve_type=curve_type(rho),
        rock_depth=rock,
        rock_interval=interval,
        conductance=conductance,
        transverse_resistance=float(np.sum(thickness * rho[:-1])),
        protection=protection,
        notes=notes,
        _model=model,
    )


def _read_geology(geology: Any) -> tuple | None:
    """Return the ranges of the user, or None for the usual ones."""
    if geology == "basement":
        return None
    if not isinstance(geology, Mapping) or not geology:
        raise ValidationError(
            "`geology` must be 'basement', or a dict of your own "
            "ranges in ohm.m, such as {'clay': (5, 50), 'sand': "
            f"(50, 400)}}. Got {geology!r}."
        )
    classes = []
    for name, limits in geology.items():
        try:
            low, high = (float(v) for v in limits)
        except (TypeError, ValueError):
            low = high = float("nan")
        if not 0 <= low < high:
            raise ValidationError(
                f"`geology` needs a low and a high resistivity for "
                f"{name!r}, such as (50, 400), got {limits!r}."
            )
        classes.append((low, high, str(name), ""))
    return tuple(classes)


def _name(
    classes: tuple, value: float, low: float, high: float
) -> tuple[str, str, str]:
    """Return the ground, its prospect, and the other possible ones."""
    if len(classes[0]) == 3:
        ends = [0.0, *(c[0] for c in classes)]
        classes = tuple((ends[i], *c) for i, c in enumerate(classes))
    inside = [c for c in classes if c[0] <= value <= c[1]]
    # The narrowest range says the most.
    inside.sort(key=lambda c: c[1] / max(c[0], 1e-3))
    possible = [c for c in classes if c[0] < high and c[1] > low]
    if inside:
        name, prospect = inside[0][2:]
    else:
        name, prospect = "Not in your table", ""
    also = [c[2] for c in possible if c[2] != name]
    return name, prospect, ", ".join(dict.fromkeys(also))


def _depth_interval(
    model: VerticalSounding,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the 95 percent interval of the bottom of each layer."""
    n = len(model.resistivity_)
    cov = model.covariance_[n:, n:]
    # The logarithm of a depth changes with each thickness over it.
    part = np.tril(np.ones((n - 1, n - 1))) * model.thickness_
    part /= model.depth_[:, None]
    spread = np.sqrt(np.einsum("ij,jk,ik->i", part, cov, part))
    factor = np.exp(_Z95 * spread)
    return model.depth_ / factor, model.depth_ * factor


def _explain(
    model: VerticalSounding,
    layers: pd.DataFrame,
    own: bool,
    rock: float,
    interval: tuple[float, float],
    conductance: float,
    protection: str,
) -> list[str]:
    notes = []
    last = float(model.data_["ab2"].max())
    bottom = "last layer" if own else "rock"
    if np.isfinite(rock):
        text = f"The {bottom} starts at {short(rock)} m"
        # Layers drawn by hand have no interval.
        if np.isfinite(interval).all():
            text += (
                f", between {short(interval[0])} and "
                f"{short(interval[1])} m"
            )
        notes.append(f"{text}.")
        if rock > _DEEP * last:
            notes.append(
                f"It is deep for AB/2 up to {last:g} m. A longer AB "
                "would confirm it."
            )
    elif len(layers) > 1:
        notes.append(
            "The last layer is less resistive than the one above, so "
            "the sounding did not reach a resistive rock."
        )
    if len(layers) > 1:
        notes.append(
            f"The cover has a conductance of {conductance:.2g} S: "
            f"{protection} protection from the surface."
        )
    for i, row in layers.iterrows():
        if row["also"]:
            notes.append(
                f"Layer {i} can also be: {row['also'].lower()}."
            )
    if 200 * model.error < model.misfit_:
        notes.append(
            f"The misfit is {model.misfit_:.0f} percent, so do not "
            "rely on these layers yet."
        )
    return notes
