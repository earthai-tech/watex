"""What a country, or a company, accepts from a blast."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..api.typing import ArrayLike, NDArray
from ..exceptions import ValidationError

_PEOPLE = (
    "People, 500 m: circular 2 of 2003 of the safety administration "
    "of the mines of India, because no number was found here"
)
_FRENCH_ORDER = (
    "Speed: French order of 22 September 1994, article 22-2",
    "Air: French circular 96-52 of 2 July 1996, on article 22",
)


@dataclass(frozen=True)
class BlastRules:
    """The limits that a blast must respect.

    Each country has its own ones, and a company or a contract can ask
    for more. Give your values, or change those of a country with
    :meth:`change`.

    Parameters
    ----------
    name : str, default="My rules"
        Name in the tables and the figures.
    speed : float, default=10.0
        Highest speed of the ground at a house (mm/s).
    weights : sequence of (float, float), optional
        How much a frequency counts: pairs of a frequency (Hz) and of
        the factor that multiplies the measured speed. Between them,
        the line is straight on logarithmic axes. By default, all the
        frequencies count the same.
    air : float, optional
        Highest pressure of the air (dB, linear).
    house_distance : float, default=0.0
        No blast closer than this to a house (m).
    other_distance : float, default=0.0
        No work closer than this to a road, a well or a sacred place
        (m), without the agreement that the law asks for.
    sources : sequence of str, optional
        Where each value comes from.
    people_distance : float, default=500.0
        Nobody outside a shelter closer than this to a blast (m). The
        500 m are those of the Indian safety administration, after a
        rock that flew 412 m. Your country can ask for more.

    Examples
    --------
    >>> import watex as wx
    >>> rules = wx.blast_rules("france")
    >>> rules.limit()
    10.0
    >>> rules.limit([2, 10, 80]).round(1).tolist()
    [4.0, 10.0, 26.7]
    >>> strict = rules.change(name="Old houses", speed=5)
    >>> strict.limit()
    5.0
    """

    name: str = "My rules"
    speed: float = 10.0
    weights: tuple[tuple[float, float], ...] = ()
    air: float | None = None
    house_distance: float = 0.0
    other_distance: float = 0.0
    sources: tuple[str, ...] = ()
    people_distance: float = 500.0

    def __post_init__(self) -> None:
        for name in ("speed", "air"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ValidationError(
                    f"`{name}` must be over 0. Got {value}."
                )
        for name in (
            "house_distance",
            "other_distance",
            "people_distance",
        ):
            if not getattr(self, name) >= 0:
                raise ValidationError(
                    f"`{name}` must be 0 or more. Got "
                    f"{getattr(self, name)}."
                )
        pairs = tuple((float(f), float(w)) for f, w in self.weights)
        if pairs and not (
            np.min(pairs) > 0
            and np.all(np.diff(pairs, axis=0)[:, 0] > 0)
        ):
            raise ValidationError(
                "`weights` needs pairs (frequency, factor) over 0, "
                "from the lowest frequency to the highest."
            )
        object.__setattr__(self, "weights", pairs)
        object.__setattr__(self, "sources", tuple(self.sources))

    def change(self, **values: Any) -> BlastRules:
        """Return the same rules with other values.

        Parameters
        ----------
        **values : object
            Any parameter of the class.

        Returns
        -------
        BlastRules
            The new rules. These ones do not change.
        """
        try:
            return replace(self, **values)
        except TypeError as error:
            raise ValidationError(str(error)) from None

    def limit(
        self, frequency: ArrayLike | None = None
    ) -> float | NDArray:
        """Return the highest speed that can be measured (mm/s).

        Parameters
        ----------
        frequency : array-like, optional
            Main frequency of the ground (Hz). Without it, the factor
            is 1.

        Returns
        -------
        float or ndarray
            One limit for each frequency.
        """
        if frequency is None or not self.weights:
            shape = np.shape(0 if frequency is None else frequency)
            out = np.full(shape, float(self.speed))
            return out if shape else float(out)
        known, factor = np.log(np.array(self.weights)).T
        f = np.asarray(frequency, float)
        if not np.all(f > 0):
            raise ValidationError("`frequency` must be over 0 Hz.")
        out = self.speed / np.exp(np.interp(np.log(f), known, factor))
        return out if f.shape else float(out)


_FRANCE = BlastRules(
    name="France",
    speed=10.0,
    weights=((1, 5), (5, 1), (30, 1), (80, 3 / 8)),
    air=125.0,
    sources=(*_FRENCH_ORDER, _PEOPLE),
)
#: Rules that WATex knows. The names have no accent and no capital.
RULES = {
    "france": _FRANCE,
    "cote d'ivoire": _FRANCE.change(
        name="Côte d'Ivoire",
        house_distance=500.0,
        other_distance=100.0,
        sources=(
            "Houses, 500 m: practice of the profession, not found in "
            "a published text. Ask the Mines administration",
            "Other places, 100 m: mining code of 2014, article 113",
            "No Ivorian limit was found for the speed and the air. "
            "The French ones are used",
            *_FRENCH_ORDER,
            _PEOPLE,
        ),
    ),
}


def blast_rules(country: str) -> BlastRules:
    """Return the rules that WATex knows for a country.

    They help to begin. The law can change: read the ``sources``, and
    ask the administration before a blast.

    Parameters
    ----------
    country : {"france", "cote d'ivoire"}
        Name of the country, with or without accents.

    Returns
    -------
    BlastRules
        Its rules. Use ``change`` to adapt them.

    Examples
    --------
    >>> import watex as wx
    >>> wx.blast_rules("Côte d'Ivoire").house_distance
    500.0
    """
    plain = unicodedata.normalize("NFKD", str(country))
    plain = plain.encode("ascii", "ignore").decode().lower().strip()
    if plain not in RULES:
        raise ValidationError(
            f"WATex has no rules for {country!r}. It knows "
            f"{', '.join(RULES)}. Write yours with BlastRules(...)."
        )
    return RULES[plain]
