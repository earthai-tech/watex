"""Errors and warnings raised by WATex.

Every error derives from :class:`WatexError`, and from the matching
standard class, so ``except ValueError`` keeps working.
"""

from __future__ import annotations

from sklearn.exceptions import NotFittedError as _SklearnNotFittedError

__all__ = [
    "ConvergenceWarning",
    "DependencyError",
    "NotFittedError",
    "RemovedNameError",
    "SurveyError",
    "ValidationError",
    "WatexDeprecationWarning",
    "WatexError",
    "WatexWarning",
]


class WatexError(Exception):
    """Parent of every WATex error."""


class ValidationError(WatexError, ValueError):
    """Input data or a parameter is not valid."""


class SurveyError(ValidationError):
    """A field survey is incomplete or inconsistent."""


class NotFittedError(WatexError, _SklearnNotFittedError):
    """A result was requested before ``fit``."""


class DependencyError(WatexError, ImportError):
    """An optional package is needed but not installed."""


class RemovedNameError(WatexError, ImportError):
    """A name of WATex 0.3 is gone. The message says what to use.

    It is an ``ImportError`` because Python replaces the message of
    any other error in ``from watex import name``.
    """


class WatexWarning(UserWarning):
    """Parent of every WATex warning."""


class ConvergenceWarning(WatexWarning):
    """A solver stopped before reaching its target."""


class WatexDeprecationWarning(WatexWarning, FutureWarning):
    """An old name still works but will be removed."""
