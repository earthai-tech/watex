"""Steps for several frequencies: SIP, and recordings of SSIP."""

from __future__ import annotations

from ..exceptions import ValidationError
from ._work import Option, Work, step


@step(
    "frequencies",
    "Range of frequencies",
    group="Reject",
    kinds=("spectral",),
    options=(
        Option("low", "Least", None, low=0, unit="Hz", empty="first"),
        Option("high", "Most", None, low=0, unit="Hz", empty="last"),
    ),
)
def frequencies(
    work: Work, *, low: float | None, high: float | None
) -> str:
    """Leave out the frequencies outside of a range. The coupling
    between the cables is strongest at the highest ones.
    """
    band = work.spectra["frequency"]
    keep = band >= (0 if low is None else low)
    keep &= band <= (band.max() if high is None else high)
    if keep.sum() < 2:
        raise ValidationError(
            "SIP needs two frequencies or more. This range keeps "
            f"{int(keep.sum())} of {len(band)}."
        )
    for name, values in work.spectra.items():
        work.spectra[name] = values[..., keep]
    return f"{int((~keep).sum())} frequencies left out."
