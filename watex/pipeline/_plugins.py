"""Find methods and steps by name, in WATex and in other packages."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any, TypeVar

import pandas as pd

from ..base import BaseSurveyModel
from ..exceptions import DependencyError, ValidationError
from ..utils.validation import check_option

T = TypeVar("T")

# Names of the methods of WATex, and where they are. They are imported
# at the first use.
_BUILT_IN = {
    "erp": "watex.geophysics.erp:ResistivityProfiling",
    "erp_map": "watex.geophysics.erp:ResistivityMap",
    "ves": "watex.geophysics.ves:VerticalSounding",
    "ert": "watex.geophysics.ert:ERT",
    "madf": "watex.geophysics.madf:MADF",
    "ip": "watex.geophysics.ip:IP",
    "target": "watex.geophysics.target:TargetSection",
    "water_content": "watex.geophysics.moisture:WaterContent",
    "sip": "watex.geophysics.sip:SIP",
    "ssip": "watex.geophysics.ssip:SSIP",
    "sp": "watex.geophysics.sp:SelfPotential",
    "sp_section": "watex.geophysics.sp:SPSection",
    "inflows": "watex.hydrogeology:InflowDepth",
    "pumping": "watex.hydrogeology:PumpingTest",
    "step_test": "watex.hydrogeology:StepDrawdownTest",
    "hydraulic_section": "watex.hydrogeology:HydraulicSection",
    "water": "watex.water:WaterQuality",
    "turbidity": "watex.hydrology:TurbidityCurve",
    "rating": "watex.hydrology:SedimentRating",
    "gaps": "watex.hydrology:GapFiller",
    "flux": "watex.hydrology:SedimentFlux",
    "sediment_quality": "watex.hydrology:SedimentQuality",
    "contaminants": "watex.hydrology:ContaminantFlux",
    "budget": "watex.hydrology:FluxBudget",
}
# Entry point group that another package declares: kind of plug-in.
_GROUPS = {"watex.methods": "method", "watex.steps": "step"}


@dataclass(frozen=True)
class _Plugin:
    name: str
    kind: str
    package: str
    version: str
    target: str
    load: Callable[[], Any]
    #: Why the plug-in cannot be used, or "".
    problem: str = ""


# Plug-ins of this session, added by `register_plugin`.
_session: dict[str, _Plugin] = {}


def register_plugin(
    name: str, plugin: T | None = None
) -> T | Callable[[T], T]:
    """Give a name to your method or step, for this session.

    A package does not need it: it declares its plug-ins in its
    ``pyproject.toml``, and WATex finds them. See the Notes.

    Parameters
    ----------
    name : str
        Short name, such as ``"refraction"``. Use it then like the
        names of WATex.
    plugin : class or function, optional
        A method is a class made from
        :class:`~watex.base.BaseSurveyModel`. A step is a function
        that takes the data and returns the new data, or a class with
        ``transform``. Leave it out to use this function as a
        decorator.

    Returns
    -------
    class or function
        The plug-in, unchanged.

    See Also
    --------
    show_plugins : List the names.
    check_plugin : Test that a plug-in follows the rules.

    Notes
    -----
    In the ``pyproject.toml`` of a package:

    .. code-block:: toml

        [project.entry-points."watex.methods"]
        refraction = "my_package:Refraction"

        [project.entry-points."watex.steps"]
        remove_spikes = "my_package:remove_spikes"

    Examples
    --------
    >>> import watex as wx
    >>> @wx.register_plugin("smooth")
    ... def smooth(profile):
    ...     rho = profile["resistivity"]
    ...     profile["resistivity"] = rho.rolling(3, 1, True).median()
    ...     return profile
    >>> line = wx.datasets.load_gbalo(line=1)
    >>> pipeline = wx.SurveyPipeline(["smooth", "erp"]).fit(line)
    >>> pipeline.fit_log_[0]
    "Step 'smooth' was applied."
    """
    if plugin is None:
        return lambda obj: register_plugin(name, obj)
    _check_name(name)
    if name in _BUILT_IN:
        raise ValidationError(
            f"{name!r} is a name of WATex. Choose another one."
        )
    module = getattr(plugin, "__module__", "")
    title = getattr(plugin, "__qualname__", repr(plugin))
    target = f"{module}:{title}"
    # The same cell of a notebook can run again.
    if name in _session and _session[name].target != target:
        raise ValidationError(
            f"{name!r} is already the name of "
            f"{_session[name].target}. Choose another one."
        )
    kind = "method" if _is_method(plugin) else "step"
    _check_kind(name, plugin, kind)
    _session[name] = _Plugin(
        name, kind, "this session", "", target, lambda: plugin
    )
    return plugin


def show_plugins(kind: str | None = None) -> pd.DataFrame:
    """List the methods and steps that you can use by name.

    Other packages are not imported, only found.

    Parameters
    ----------
    kind : {"method", "step"}, optional
        List only this kind.

    Returns
    -------
    DataFrame
        One row for each name: its kind, the package that gives it,
        and in ``problem`` why it cannot be used, if so.

    Examples
    --------
    >>> import watex as wx
    >>> table = wx.show_plugins("method")
    >>> table.loc["erp", "target"]
    'watex.geophysics.erp:ResistivityProfiling'
    """
    if kind is not None:
        check_option(kind, tuple(_GROUPS.values()), "kind")
    columns = ["kind", "package", "version", "target", "problem"]
    rows = [p for p in _find_all() if kind is None or p.kind == kind]
    return pd.DataFrame(
        [[getattr(p, c) for c in columns] for p in rows],
        index=pd.Index([p.name for p in rows], name="name"),
        columns=columns,
    )


def make_step(step: Any, *, method: bool = False) -> Any:
    """Return the object of a step given by name, class or object.

    With ``method``, it must be a method, such as ERP.
    """
    label = repr(step)
    if isinstance(step, str):
        step = _load(step, "method" if method else None)
    if inspect.isclass(step):
        step = step()
    if method and not isinstance(step, BaseSurveyModel):
        raise ValidationError(
            f"{label} is not a method. Give a name such as 'erp', or "
            "an object such as ResistivityProfiling()."
        )
    if not _is_usable(step):
        raise ValidationError(
            f"{label} is not a step. Give a name, a function, or an "
            "object with `transform`."
        )
    return step


def _find_all() -> list[_Plugin]:
    from .. import __version__

    found = [
        _Plugin(
            name,
            "method",
            "watex",
            __version__,
            target,
            _importer(target),
        )
        for name, target in _BUILT_IN.items()
    ]
    found += _session.values()
    taken = {p.name: p.package for p in found}
    installed = _installed()
    packages: dict[str, set[str]] = {}
    for p in installed:
        packages.setdefault(p.name, set()).add(p.package)
    for p in sorted(installed, key=lambda p: (p.name, p.package)):
        others = packages[p.name] - {p.package}
        problem = ""
        if p.name in taken:
            problem = f"{taken[p.name]} already has this name"
        elif others:
            problem = f"{', '.join(sorted(others))} has this name too"
        found.append(
            _Plugin(
                p.name,
                p.kind,
                p.package,
                p.version,
                p.target,
                p.load,
                problem,
            )
        )
    return found


def _installed() -> list[_Plugin]:
    """Return the plug-ins that installed packages declare."""
    found = {}
    for group, kind in _GROUPS.items():
        for entry in entry_points(group=group):
            package = entry.dist.name if entry.dist else "unknown"
            version = entry.dist.version if entry.dist else ""
            # A package can be on the Python path twice.
            found.setdefault(
                (entry.name, kind, package),
                _Plugin(
                    entry.name,
                    kind,
                    package,
                    version,
                    entry.value,
                    _loader(entry, kind, package),
                ),
            )
    return list(found.values())


def _importer(target: str) -> Callable[[], Any]:
    module, _, name = target.partition(":")
    return lambda: getattr(importlib.import_module(module), name)


def _loader(
    entry: EntryPoint, kind: str, package: str
) -> Callable[[], Any]:
    def load() -> Any:
        try:
            plugin = entry.load()
        except Exception as error:
            raise DependencyError(
                f"The plug-in {entry.name!r} of the package {package} "
                f"cannot be loaded: {error!r}. Update the package, or "
                "tell its authors."
            ) from error
        _check_name(entry.name)
        _check_kind(entry.name, plugin, kind)
        return plugin

    return load


def _load(name: str, kind: str | None) -> Any:
    if name in _BUILT_IN and kind != "step":
        # No need to look at the installed packages.
        return _importer(_BUILT_IN[name])()
    plugins = _find_all()
    named = [p for p in plugins if p.name == name]
    usable = [p for p in named if not p.problem]
    if named and not usable:
        raise ValidationError(
            f"Several packages give {name!r}: "
            f"{', '.join(p.package for p in named)}. Import the one "
            "you want, and give the class or function, not its name."
        )
    if usable and kind not in (None, usable[0].kind):
        raise ValidationError(
            f"{name!r} is a {usable[0].kind}, not a {kind}."
        )
    names = [
        p.name
        for p in plugins
        if not p.problem and kind in (None, p.kind)
    ]
    check_option(name, names, kind or "step")
    return usable[0].load()


def _is_method(plugin: Any) -> bool:
    return inspect.isclass(plugin) and issubclass(
        plugin, BaseSurveyModel
    )


def _is_usable(step: Any) -> bool:
    return (
        callable(step)
        or hasattr(step, "transform")
        or isinstance(step, BaseSurveyModel)
    )


def _check_name(name: Any) -> None:
    good = isinstance(name, str) and name.isidentifier()
    if not good or "__" in name:
        raise ValidationError(
            "The name of a plug-in has letters, digits and single "
            f"underscores, such as 'remove_spikes'. Got {name!r}."
        )


def _check_kind(name: str, plugin: Any, kind: str) -> None:
    if kind == "method" and not _is_method(plugin):
        raise ValidationError(
            f"The method {name!r} must be a class made from "
            "watex.base.BaseSurveyModel."
        )
    if kind == "step" and (
        _is_method(plugin)
        or not _is_usable(plugin)
        or (
            inspect.isclass(plugin)
            and not hasattr(plugin, "transform")
        )
    ):
        raise ValidationError(
            f"The step {name!r} must be a function, or a class with "
            "`transform`. A class made from BaseSurveyModel is a "
            "method."
        )
