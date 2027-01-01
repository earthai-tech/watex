"""Registry of scientific methods and their references.

An algorithm taken from a publication is registered next to its code,
so its authors can be cited and its assumptions are easy to find.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import pandas as pd

from ..exceptions import ValidationError

__all__ = ["Reference", "cite", "register", "show_methods"]

T = TypeVar("T")
_STATUSES = ("stable", "experimental")


@dataclass(frozen=True)
class Reference:
    """A publication. Authors are written ``"Family, Given"``."""

    authors: tuple[str, ...]
    year: int
    title: str
    journal: str
    doi: str
    volume: str = ""
    pages: str = ""

    def to_bibtex(self, key: str) -> str:
        """Return a BibTeX entry."""
        fields = {
            "author": " and ".join(self.authors),
            "title": "{" + self.title + "}",
            "journal": self.journal,
            "year": str(self.year),
            "volume": self.volume,
            "pages": self.pages,
            "doi": self.doi,
        }
        body = ",\n".join(
            f"  {k} = {{{v}}}" for k, v in fields.items() if v
        )
        body = body.replace("&", r"\&")  # LaTeX stops at a bare one
        return f"@article{{{key},\n{body}\n}}"

    def to_text(self) -> str:
        """Return a readable one-line reference."""
        where = ", ".join(
            x for x in (self.journal, self.volume, self.pages) if x
        )
        text = (
            f"{'; '.join(self.authors)} ({self.year}). {self.title}. "
            f"{where}."
        )
        # An old report has none.
        return (
            f"{text} https://doi.org/{self.doi}" if self.doi else text
        )


@dataclass(frozen=True)
class _Method:
    name: str
    domain: str
    summary: str
    status: str
    assumptions: str
    reference: Reference | None


_METHODS: dict[str, _Method] = {}

_SOFTWARE = Reference(
    authors=("Kouadio, Kouao Laurent", "Liu, Jianxin", "Liu, Rong"),
    year=2023,
    title="watex: machine learning research in water exploration",
    journal="SoftwareX",
    volume="22",
    pages="101367",
    doi="10.1016/j.softx.2023.101367",
)


def register(
    name: str,
    *,
    summary: str,
    status: str = "experimental",
    assumptions: str = "",
    reference: Reference | None = None,
) -> Callable[[T], T]:
    """Register the decorated function or class as a scientific method.

    Parameters
    ----------
    name : str
        ``"domain.method"``, for example ``"pumping.theis"``.
    summary : str
        One line that says what the method does.
    status : {"stable", "experimental"}
        ``"stable"`` requires validation against independent values.
    assumptions : str, optional
        Conditions under which the method is valid.
    reference : Reference, optional
        The publication to cite.
    """
    domain, dot, method = name.partition(".")
    if not (domain and dot and method):
        raise ValidationError(
            f"Method name must be 'domain.method', got {name!r}."
        )
    if status not in _STATUSES:
        raise ValidationError(
            f"Status must be one of {_STATUSES}, got {status!r}."
        )
    if name in _METHODS:
        raise ValidationError(
            f"Method {name!r} is already registered."
        )

    def decorate(obj: T) -> T:
        _METHODS[name] = _Method(
            name, domain, summary, status, assumptions, reference
        )
        return obj

    return decorate


def show_methods(domain: str | None = None) -> pd.DataFrame:
    """List the scientific methods of the subpackages loaded so far."""
    columns = ["name", "summary", "status", "assumptions", "doi"]
    rows: list[tuple[Any, ...]] = [
        (
            m.name,
            m.summary,
            m.status,
            m.assumptions,
            m.reference.doi if m.reference else "",
        )
        for m in sorted(_METHODS.values(), key=lambda m: m.name)
        if domain is None or m.domain == domain
    ]
    return pd.DataFrame(rows, columns=columns)


def cite(name: str = "watex", *, format: str = "text") -> str:
    """Return the reference of a method, or of WATex itself.

    Parameters
    ----------
    name : str, default="watex"
        A name listed by :func:`show_methods`.
    format : {"text", "bibtex"}

    Examples
    --------
    >>> import watex as wx
    >>> print(wx.cite())  # doctest: +ELLIPSIS
    Kouadio, Kouao Laurent; Liu, Jianxin; Liu, Rong (2023). watex: ...
    """
    if format not in ("text", "bibtex"):
        raise ValidationError(
            f"Format must be 'text' or 'bibtex', got {format!r}."
        )
    if name == "watex":
        reference = _SOFTWARE
    elif name not in _METHODS:
        raise ValidationError(
            f"Unknown method {name!r}. See show_methods()."
        )
    elif (found := _METHODS[name].reference) is None:
        raise ValidationError(
            f"Method {name!r} has no publication to cite."
        )
    else:
        reference = found
    if format == "text":
        return reference.to_text()
    family = (
        reference.authors[0].partition(",")[0].lower().replace(" ", "")
    )
    return reference.to_bibtex(f"{family}{reference.year}")
