"""Options of a command, made from the arguments of a function.

An argument of Python and its option have the same name, the same
default and the same explanation, so they cannot disagree.
"""

from __future__ import annotations

import argparse
import inspect
import re
from collections.abc import Callable
from typing import Any

from ..api._grid import GRIDS, read_shape
from ..exceptions import ValidationError

#: Arguments that make no sense in a terminal, or that have an option
#: of their own.
SKIPPED = {
    "ax",
    "data",
    "ert",
    "initial_model",
    "levels",
    "return_X_y",
    "self",
    "solver_options",
    "verbose",
}

#: Explanations that differ in a terminal.
TEXTS = {
    "columns": "Name of a column in your file, and its WATex name, "
    "such as rho=resistivity. Repeat it for each column. Common "
    "names are found without it.",
    "constraints": "Distance along the line where you cannot drill, "
    "with the reason if you want: 360=road. Repeat it for each place.",
    "estimator": "Model that learns the flow, such as random_forest. "
    "See GroundwaterRegressor.",
    "fixed": "A layer known from a borehole, that must not change, "
    "such as thickness_1=2. Repeat it for each value.",
    "grid": "Grid of the sounding curve. paper is the brown "
    "logarithmic paper. [default: dotted]",
    "curve_shape": "Shape of the sounding curve: tall, equal, paper, "
    "fill, or the length of a decade of resistivity over a decade of "
    "AB/2, such as 1.2. [default: tall]",
    "axis_color": "Color of the axes, such as navy.",
    "line_color": "Color of the line and its points, such as "
    "darkgreen.",
    "smooth": "Join the stations with a smooth curve. An odd number, "
    "such as 5, averages that many stations first. The measured "
    "points stay in the figure.",
    "limits": "Your own limit for one element, such as nitrate=50. "
    "Repeat it for each element.",
    "pumping_rate": "Constant flow of the pump, in the unit of "
    "--flow-unit.",
    "start": "First date to draw, such as 2014-10-01.",
    "end": "Last date to draw.",
    "stations": "Write S1, S2 and so on along the ground.",
}

#: Explanations of the look that differ in a terminal.
LOOKS = {
    "title": 'Your own title, or "" for no title.',
    "size": "Width and height of the figure in inches, such as 12,6.",
    "font_size": "Size of the text.",
    "line_width": "Width of the lines.",
    "colors": "Color of water, matter, flux, estimated, outlet, "
    "limit or none, or of a station, a substance or a method, such "
    "as matter=navy. Repeat it for each color.",
    "labels": "Your own words for a text of the figure, such as "
    "Flow=Discharge. Repeat it for each text.",
    "legend": "Place of the legend.",
    "date_format": "Format of the dates, such as %d/%m/%Y.",
}


def describe(
    function: Callable[..., Any],
) -> dict[str, tuple[str, str]]:
    """Return the type and the text of each argument, from its doc."""
    doc = inspect.getdoc(function) or ""
    match = re.search(
        r"^Parameters\n-+\n(.*?)(?=^\w[\w ]*\n-+\n|\Z)",
        doc,
        flags=re.DOTALL | re.MULTILINE,
    )
    found: dict[str, tuple[str, str]] = {}
    if match is None:
        return found
    for entry in re.split(r"\n(?=\w)", match[1].strip("\n")):
        head, _, text = entry.partition("\n")
        name, _, kind = head.partition(" : ")
        for each in name.split(", "):
            found[each] = (kind, _plain(text))
    return found


def add_options(
    parser: argparse._ActionsContainer,
    function: Callable[..., Any],
    *,
    doc: Callable[..., Any] | None = None,
    skip: set[str] = frozenset(),
) -> list[str]:
    """Add one option for each argument that a terminal can give.

    Return the names of the arguments. ``doc`` is the object that
    explains them, if it is not the function.
    """
    texts = describe(doc or function)
    names = []
    for name, argument in inspect.signature(
        function
    ).parameters.items():
        if name in SKIPPED | skip:
            continue
        kind, text = texts.get(name, ("", ""))
        annotation = str(argument.annotation)
        # Other methods have a shape too, such as that of a body.
        if name == "shape" and "tall" in kind:
            text = TEXTS["curve_shape"]
        # Only the smoothing of a profile counts stations.
        if name != "smooth" or annotation != "float":
            text = TEXTS.get(name, text)
        how = _how(name, annotation, kind)
        if how is None:
            continue
        required = argument.default is argument.empty
        text = how.pop("help", text) + _default(argument.default)
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            default=argparse.SUPPRESS,
            required=required,
            help=text.replace("%", "%%"),
            **how,
        )
        names.append(name)
    return names


def add_look(parser: argparse._ActionsContainer) -> list[str]:
    """Add the options of ``set_plot_style``, for one figure."""
    from ..plotting import set_plot_style

    several = {"action": "append", "type": pair(str)}
    shapes = {
        "title": {"metavar": "TEXT"},
        "size": {"type": _size, "metavar": "WIDTH,HEIGHT"},
        "font_size": {"type": float, "metavar": "NUMBER"},
        "line_width": {"type": float, "metavar": "NUMBER"},
        "colors": {**several, "metavar": "NAME=COLOR"},
        "labels": {**several, "metavar": "TEXT=YOURS"},
        "date_format": {"metavar": "FORMAT"},
    }
    for name, (kind, text) in describe(set_plot_style).items():
        choices = re.match(r"\{(.*)\}, default", kind)
        if choices:
            how = {"choices": re.findall(r'"([^"]*)"', choices[1])}
        else:
            how = shapes.get(
                name, {"action": argparse.BooleanOptionalAction}
            )
        default = kind.partition("default=")[2].strip('"')
        default = {"True": "yes", "False": "no"}.get(default, default)
        text = LOOKS.get(name, text)
        if default:
            text = f"{text} [default: {default}]"
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            default=argparse.SUPPRESS,
            help=text.strip().replace("%", "%%"),
            **how,
        )
    return list(describe(set_plot_style))


#: Views that need ``explore``, which a terminal does not have.
_NEED_EXPLORE = {
    *("low", "median", "high", "uncertainty"),
    *("ip_low", "ip_median", "ip_high"),
}


def describe_views(function: Callable[..., Any]) -> str:
    """Return the help of ``--view``, or "" without any choice."""
    kind, text = describe(function).get("kind", ("", ""))
    names = dict.fromkeys(re.findall(r'"(\w+)"', f"{kind} {text}"))
    names = [n for n in names if n not in _NEED_EXPLORE]
    if not names:
        return ""
    several = (
        " With commas, the views share one figure: "
        f"{names[1]},{names[0]}."
        if "list of str" in kind
        else ""
    )
    return (
        f"What to draw: {', '.join(names)}.{several} "
        f"[default: {names[0]}]"
    )


def given(values: argparse.Namespace, names: list[str]) -> dict:
    """Return the options that the user typed, ready for Python."""
    found = {
        n: getattr(values, n) for n in names if hasattr(values, n)
    }
    for name, value in found.items():
        if value and isinstance(value, list):
            if isinstance(value[0], tuple):
                found[name] = _join(value)
    return found


def _shape(text: str) -> str | float:
    """Read the shape of a sounding curve."""
    try:
        value: str | float = float(text)
    except ValueError:
        value = text
    try:
        read_shape(value)
    except ValidationError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return value


_TIMES = (
    "ahead",
    "hidden",
    "max_gap",
    "max_step",
    "max_travel",
    "step",
)


def _how(name: str, annotation: str, kind: str) -> dict | None:
    """Return the arguments of ``add_argument``, or None."""
    if name == "columns":
        return {
            "action": "append",
            "type": pair(str),
            "metavar": "YOURS=WATEX",
        }
    if name == "grid":
        return {"choices": list(GRIDS)}
    if name == "shape" and "tall" in kind:
        return {"type": _shape, "metavar": "SHAPE"}
    if name in ("axis_color", "line_color"):
        return {"metavar": "COLOR"}
    if name == "smooth" and annotation != "float":
        return {
            "nargs": "?",
            "const": True,
            "type": int,
            "metavar": "STATIONS",
        }
    if name == "constraints" and "tuple[float, float]" in annotation:
        return {
            "action": "append",
            "type": _place_on_map,
            "metavar": "LINE,STATION[=REASON]",
            "help": "Place where you cannot drill, with the reason if "
            "you want: 100,40=cemetery. Repeat it for each place.",
        }
    if name == "constraints":
        return {
            "action": "append",
            "type": _place,
            "metavar": "PLACE[=REASON]",
        }
    if annotation.startswith("Mapping[str, SurveyLike]"):
        return {
            "action": "append",
            "type": pair(str),
            "metavar": "NAME=FILE",
            "help": "File of another station of the river, with its "
            "name. Repeat it for each station.",
        }
    if annotation.startswith("Mapping[str, float]"):
        return {
            "action": "append",
            "type": pair(float),
            "metavar": "NAME=VALUE",
        }
    if annotation.startswith("Mapping[str, tuple[float, float]]"):
        return {
            "action": "append",
            "type": pair(_two_numbers),
            "metavar": "NAME=LOW,HIGH",
            "help": "Your own limits in mg/kg for one substance, such "
            "as lead=30,100. Repeat it for each substance.",
        }
    if annotation.startswith("float | Sequence[float]"):
        return {"type": _values, "metavar": "NUMBER[,NUMBER...]"}
    if annotation.startswith("Sequence[int]"):
        return {"type": _whole_numbers, "metavar": "N[,N...]"}
    if annotation.startswith("Sequence[str]"):
        return {"action": "append", "metavar": "NAME"}
    if annotation in ("bool", "Stations"):
        # Stations can also have names, which need Python.
        return {"action": argparse.BooleanOptionalAction}
    choices = re.match(r"\{(.*)\}", kind)
    types = {part.strip() for part in annotation.split("|")} - {"None"}
    if types == {"str"} and choices:
        return {"choices": re.findall(r'"([^"]*)"', choices[1])}
    if types == {"float"}:
        return {"type": float, "metavar": "NUMBER"}
    if types == {"int"} or name == "random_state":
        return {"type": int, "metavar": "N"}
    if types == {"float", "str"}:
        unit = "FLOW" if name == "shift" else "NUMBER"
        return {"type": _value_or_name, "metavar": f"{unit} or NAME"}
    if annotation == "tuple[float, float]":
        return {"type": _two_values, "metavar": "NUMBER,NUMBER"}
    if annotation.startswith("Limits"):
        return {
            "type": _limits,
            "metavar": "LOW,HIGH",
        }
    if annotation.startswith("Range"):
        return {"type": _range, "metavar": "NUMBER or LOW,HIGH"}
    if types == {"int", "str"}:
        return {"type": _number_or_name, "metavar": "N or NAME"}
    if name in (
        "step",
        "max_gap",
        "max_step",
        "hidden",
        "max_travel",
        "ahead",
    ):
        return {"metavar": "TIME"}
    if name in ("start", "end"):
        return {"metavar": "DATE"}
    if types == {"str"} or name == "estimator":
        return {"metavar": "NAME"}
    if "SurveyLike" in types:
        return {"metavar": "FILE"}
    return None


def _number_or_name(text: str) -> int | str:
    try:
        return int(text)
    except ValueError:
        return text


def _value_or_name(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        return text


def _two_values(text: str) -> tuple[float, float]:
    try:
        return _two_numbers(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not two numbers, such as 1,5"
        ) from None


def _range(text: str) -> float | tuple[float, float]:
    """Read one number, or the lowest and the highest ones."""
    try:
        return _two_numbers(text) if "," in text else float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a number, such as 0.5, or a lowest and "
            "a highest one, such as 0.3,0.8"
        ) from None


def _values(text: str) -> float | tuple[float, ...]:
    """Read one number, or several with commas."""
    try:
        found = tuple(float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a number, such as 0.5, or several "
            "ones, such as 0.3,0.8"
        ) from None
    return found if len(found) > 1 else found[0]


def _whole_numbers(text: str) -> list[int]:
    try:
        return [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not whole numbers, such as 5,6,7"
        ) from None


def _limits(text: str) -> tuple[float | None, float | None]:
    """Read two limits, where an empty one is no limit."""
    try:
        low, high = (
            float(part) if part.strip() else None
            for part in text.split(",")
        )
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a lowest and a highest value, such as "
            "2,10, or ,10 without a lowest one"
        ) from None
    return low, high


def pair(convert: Callable[[str], Any]) -> Callable[[str], tuple]:
    def read(text: str) -> tuple:
        name, equal, value = text.partition("=")
        if not (name and equal and value):
            raise argparse.ArgumentTypeError(
                f"{text!r} must have the form name=value"
            )
        try:
            return name, convert(value)
        except ValueError:
            wanted = (
                "two numbers, such as 30,100"
                if convert is _two_numbers
                else "a number"
            )
            raise argparse.ArgumentTypeError(
                f"{value!r} is not {wanted}"
            ) from None

    return read


def _two_numbers(text: str) -> tuple[float, float]:
    low, high = (float(part) for part in text.split(","))
    return low, high


def _size(text: str) -> tuple[float, float]:
    try:
        return _two_numbers(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a width and a height, such as 12,6"
        ) from None


def _place(text: str) -> tuple:
    place, _, reason = text.partition("=")
    try:
        return float(place), reason
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{place!r} is not a distance along the line"
        ) from None


def _place_on_map(text: str) -> tuple:
    place, _, reason = text.partition("=")
    try:
        line, station = (float(part) for part in place.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{place!r} is not a line and a station, such as 100,40"
        ) from None
    return (line, station), reason


def _join(pairs: list[tuple]) -> dict:
    return dict(pairs)


def _default(value: Any) -> str:
    if value is None or value is inspect.Parameter.empty:
        return ""
    if isinstance(value, bool):
        value = "yes" if value else "no"
    return f" [default: {value}]"


def _plain(text: str) -> str:
    """Remove the marks of the documentation."""
    text = re.sub(r":\w+:`~?(?:[\w.]*\.)?(\w+)`", r"\1", text)
    return " ".join(text.replace("``", "").split())
