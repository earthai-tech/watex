from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator, clone

from ..api.progress import Tracked
from ..exceptions import ValidationError
from ._plugins import make_step


class NamedParts(Tracked, BaseEstimator):
    """Options of the parts, such as ``ves__n_layers``.

    scikit-learn uses them in ``set_params`` and in searches. A
    subclass gives its parts in ``_parts`` and stores new ones in
    ``_set_parts``.
    """

    def _parts(self) -> dict[str, Any]:
        raise NotImplementedError

    def _set_parts(self, parts: dict[str, Any]) -> None:
        raise NotImplementedError

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the options, with those of each part if ``deep``."""
        out = super().get_params(deep=False)
        if deep:
            for name, part in self._parts().items():
                out[name] = part
                part = make_step(part)
                if hasattr(part, "get_params"):
                    out |= {
                        f"{name}__{key}": value
                        for key, value in part.get_params().items()
                    }
        return out

    def set_params(self, **params: Any):
        """Change options, such as ``ves__n_layers=4``."""
        own = super().get_params(deep=False)
        for key in [k for k in params if k in own]:
            setattr(self, key, params.pop(key))
        # A whole part first, then its options.
        for key, value in sorted(
            params.items(), key=lambda item: "__" in item[0]
        ):
            name, _, option = key.partition("__")
            parts = dict(self._parts())
            if name not in parts:
                known = ", ".join([*own, *parts])
                raise ValidationError(
                    f"{type(self).__name__} has no option {name!r}. "
                    f"Options are: {known}."
                )
            if option:
                part = make_step(parts[name])
                if not hasattr(part, "set_params"):
                    raise ValidationError(
                        f"The step {name!r} is a function. It has no "
                        "options to change."
                    )
                # The object of the user stays as it is.
                value = clone(part).set_params(**{option: value})
            parts[name] = value
            self._set_parts(parts)
        return self
