from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..exceptions import WatexError
from ._options import TEXTS, add_options, describe, given

#: Commands that run one method: name of the method, and its help.
METHODS = {
    "erp": ("erp", "best place to drill on a resistivity profile"),
    "ves": ("ves", "layers under a vertical electrical sounding"),
    "ert": ("ert", "section of the resistivity under a line"),
    "ip": ("ip", "section of the polarization, clay or water"),
    "sip": ("sip", "sections of the phase at several frequencies"),
    "ssip": ("ssip", "the same, from raw .SRS recordings"),
    "timelapse": ("", "what changed under a line between two dates"),
    "sp": ("sp", "sources of a self-potential profile"),
    "pumping": ("pumping", "properties of an aquifer"),
    "step-test": ("step_test", "losses and efficiency of a borehole"),
    "water": ("water", "quality of water samples"),
}
OTHERS = {
    "rank": "rank the sites of a survey before you drill",
    "check": "show how WATex reads a file, without any calculation",
    "example": "write a field dataset of WATex in a file",
    "methods": "list the methods, also those of other packages",
}
#: Methods that read several files.
SEVERAL = {"sip", "ssip", "timelapse"}


class _Help(argparse.HelpFormatter):
    """Help with one line for each short option."""

    def __init__(self, prog: str, **options: Any) -> None:
        super().__init__(prog, max_help_position=30, **options)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line, and return its exit code.

    Parameters
    ----------
    argv : sequence of str, optional
        The words after ``watex``. By default, those of the terminal.

    Returns
    -------
    int
        0 if all went well, 1 if the calculation failed, 2 if the
        command is not correct.

    Examples
    --------
    >>> from watex.cli import main
    >>> main(["check", "erp", "no_file.csv"])
    1
    """
    words = list(sys.argv[1:] if argv is None else argv)
    try:
        values = _parser(words).parse_args(words)
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            warnings.showwarning = _show_warning
            values._run(values)
    except SystemExit as stop:
        # argparse stops this way, also after --help.
        return int(stop.code or 0)
    except (WatexError, OSError) as error:
        _tell("error", error)
        return 1
    except KeyboardInterrupt:
        _tell("error", "stopped")
        return 130
    return 0


def _parser(words: list[str]) -> argparse.ArgumentParser:
    from .. import __version__

    parser = argparse.ArgumentParser(
        prog="watex",
        formatter_class=_Help,
        description="Water exploration in a terminal.",
        epilog="'watex COMMAND --help' explains one command.",
    )
    parser.add_argument(
        "--version", action="version", version=f"watex {__version__}"
    )
    commands = parser.add_subparsers(
        title="commands", metavar="COMMAND", required=True
    )
    asked = next((w for w in words if not w.startswith("-")), None)
    # Only the options of the command that runs are made: the others
    # would import all the methods.
    for name, (_, text) in METHODS.items():
        command = commands.add_parser(
            name, help=text, formatter_class=_Help
        )
        if name == asked:
            _add_method(command, name)
    for name, text in OTHERS.items():
        command = commands.add_parser(
            name, help=text, formatter_class=_Help
        )
        if name == asked:
            _BUILD[name](command)
    known = {*METHODS, *OTHERS}
    if asked and asked not in known and asked in _plugins():
        _add_method(
            commands.add_parser(asked, formatter_class=_Help), asked
        )
    return parser


def _plugins() -> set[str]:
    from ..pipeline import show_plugins

    table = show_plugins("method")
    usable = table[(table["problem"] == "")]
    return set(usable.index[usable["package"] != "watex"])


def _class_of(name: str) -> Any:
    if name == "timelapse":
        from ..geophysics.ert import TimeLapse

        return TimeLapse
    from ..pipeline._plugins import make_step

    method = METHODS.get(name, (name,))[0]
    return type(make_step(method, method=True))


def _add_method(parser: argparse.ArgumentParser, name: str) -> None:
    method = _class_of(name)
    parser.description = _first_line(method)
    several = name in SEVERAL
    parser.add_argument(
        "data",
        metavar="DATE=FILE" if name == "timelapse" else "FILE",
        nargs="+" if several else None,
        help="files of the field" if several else "file of the field",
    )
    reading = parser.add_argument_group("reading of the file")
    fit = add_options(reading, method.fit, skip={"surveys"})
    settings = parser.add_argument_group("settings of the method")
    init = add_options(settings, method.__init__, doc=method)
    results = parser.add_argument_group("results")
    _add_files(results)
    plot = []
    if hasattr(method, "plot"):
        plot = _add_plot(results, method)
    if name == "pumping":
        results.add_argument(
            "--available-drawdown",
            type=float,
            metavar="NUMBER",
            help="Drawdown that you accept (m). Gives the flow that "
            "the borehole can keep for --years.",
        )
        results.add_argument(
            "--years",
            type=float,
            default=10.0,
            metavar="NUMBER",
            help="Duration of this pumping. [default: 10]",
        )
    if name == "water":
        results.add_argument(
            "--treatment",
            choices=["home", "village", "plant"],
            help="Propose treatments, up to this size.",
        )
    parser.set_defaults(
        _run=_run_method,
        _method=method,
        _names={"init": init, "fit": fit, "plot": plot},
    )


def _add_files(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--table",
        type=Path,
        metavar="FILE",
        help="Write the results in a .csv or .xlsx file.",
    )
    group.add_argument(
        "--figure",
        type=Path,
        metavar="FILE",
        help="Draw the results in a .png, .pdf or .svg file.",
    )
    group.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Show the progress. -vv shows each step.",
    )


def _add_plot(
    group: argparse._ArgumentGroup, method: Any
) -> list[str]:
    names = add_options(group, method.plot, skip={"kind", "dates"})
    kind, _ = describe(method.plot).get("kind", ("", ""))
    if kind:
        group.add_argument(
            "--view",
            dest="kind",
            default=argparse.SUPPRESS,
            metavar="NAME[,NAME]",
            help=TEXTS["kind"],
        )
        names.append("kind")
    return names


def _run_method(values: argparse.Namespace) -> None:
    names = values._names
    drawing = given(values, names["plot"])
    if drawing and values.figure is None:
        words = ", ".join(
            "--view" if n == "kind" else f"--{n.replace('_', '-')}"
            for n in drawing
        )
        raise _usage(f"{words} needs --figure FILE")
    _check_files(values)
    settings = given(values, names["init"])
    model = values._method(verbose=values.verbose, **settings)
    model.fit(_data(values), **given(values, names["fit"]))
    print(model.summary())
    if getattr(values, "available_drawdown", None) is not None:
        flow = model.long_term_yield(
            available_drawdown=values.available_drawdown,
            years=values.years,
        )
        print(
            f"Flow for {values.years:g} years: "
            f"{flow:.3g} {model.flow_unit}"
        )
    if getattr(values, "treatment", None):
        plan = model.treatment(values.treatment)
        print()
        print(
            plan.to_string(index=False)
            if len(plan)
            else "Nothing to treat."
        )
    if values.table:
        _write_table(_table_of(model), values.table)
    if values.figure:
        kind = drawing.get("kind")
        if kind and "," in kind:
            drawing["kind"] = [k.strip() for k in kind.split(",")]
        _save_figure(lambda: model.plot(**drawing), values.figure)


def _data(values: argparse.Namespace) -> Any:
    data = values.data
    if isinstance(data, str):
        return data
    if values._method.__name__ == "TimeLapse":
        dates = dict(
            text.split("=", 1)
            if "=" in text
            else (Path(text).stem, text)
            for text in data
        )
        if len(dates) < 2:
            raise _usage(
                "give two files or more, with different dates"
            )
        return dates
    # One word can be a pattern, such as "L22_F*.dat". Windows does
    # not replace it by the files.
    return data[0] if len(data) == 1 else data


def _build_rank(parser: argparse.ArgumentParser) -> None:
    from ..workflows import GroundwaterExploration as Study

    parser.description = _first_line(Study)
    parser.add_argument(
        "surveys",
        metavar="SURVEYS",
        help="table of the parameters of the known sites",
    )
    parser.add_argument(
        "boreholes",
        metavar="BOREHOLES",
        nargs="?",
        help="table of their flows, if the first one has none",
    )
    parser.add_argument(
        "--candidates",
        metavar="FILE",
        required=True,
        help="Table of the places to rank, with the same parameters.",
    )
    reading = parser.add_argument_group("reading of the file")
    fit = add_options(
        reading, Study.fit, skip={"surveys", "boreholes"}
    )
    settings = parser.add_argument_group("settings of the method")
    init = add_options(settings, Study.__init__, doc=Study)
    results = parser.add_argument_group("results")
    _add_files(results)
    parser.set_defaults(
        _run=_run_rank,
        _method=Study,
        _names={"init": init, "fit": fit},
    )


def _run_rank(values: argparse.Namespace) -> None:
    _check_files(values)
    study = values._method(
        verbose=values.verbose, **given(values, values._names["init"])
    )
    study.fit(
        values.surveys,
        values.boreholes,
        **given(values, values._names["fit"]),
    )
    sites = study.predict(values.candidates)
    print(study.summary())
    print()
    print(sites.to_string(float_format="%.6g"))
    if values.table:
        _write_table(sites, values.table, index=True)
    if values.figure:
        _save_figure(lambda: study.plot(sites), values.figure)


def _build_check(parser: argparse.ArgumentParser) -> None:
    parser.description = "Show how WATex reads a file."
    names = [m for m in METHODS if m != "timelapse"]
    parser.add_argument(
        "name", metavar="METHOD", choices=names, help=", ".join(names)
    )
    parser.add_argument("data", metavar="FILE", nargs="+", help="file")
    parser.add_argument(
        "--table",
        type=Path,
        metavar="FILE",
        help="Write what was read in a .csv or .xlsx file.",
    )
    parser.set_defaults(_run=_run_check, figure=None)


def _run_check(values: argparse.Namespace) -> None:
    _check_files(values)
    method = _class_of(values.name)
    data = values.data if len(values.data) > 1 else values.data[0]
    found = method._reader(data)
    table = getattr(found, "data", found)
    rows = "row" if len(table) == 1 else "rows"
    print(f"{len(table)} {rows}, read as {values.name}")
    print(table.head(5).to_string(index=False))
    log = getattr(found, "log", None) or table.attrs.get("log", [])
    for message in log:
        print(f"- {message}")
    if values.table:
        _write_table(table, values.table)


def _build_example(parser: argparse.ArgumentParser) -> None:
    from .. import datasets

    parser.description = "Write a field dataset of WATex in a file."
    names = [n.removeprefix("load_") for n in datasets.__all__]
    parser.add_argument(
        "name", metavar="NAME", choices=names, help=", ".join(names)
    )
    parser.add_argument(
        "file", metavar="FILE", type=Path, help="file to write"
    )
    parser.add_argument(
        "--line", type=int, metavar="N", help="One line of a profile."
    )
    parser.add_argument(
        "--sounding", metavar="NAME", help="One sounding."
    )
    parser.set_defaults(_run=_run_example)


def _run_example(values: argparse.Namespace) -> None:
    import inspect

    from .. import datasets

    load = getattr(datasets, f"load_{values.name}")
    options = {}
    for name in ("line", "sounding"):
        value = getattr(values, name)
        if value is None:
            continue
        if name not in inspect.signature(load).parameters:
            raise _usage(f"{values.name} has no --{name}")
        options[name] = value
    _write_table(load(**options), values.file)


def _build_methods(parser: argparse.ArgumentParser) -> None:
    parser.description = "List the methods that you can use."
    parser.set_defaults(_run=_run_methods)


def _run_methods(values: argparse.Namespace) -> None:
    for name, (_, text) in METHODS.items():
        print(f"{name:12} {text}")
    for name in sorted(_plugins()):
        print(f"{name:12} {_first_line(_class_of(name))}")


_BUILD = {
    "rank": _build_rank,
    "check": _build_check,
    "example": _build_example,
    "methods": _build_methods,
}


def _check_files(values: argparse.Namespace) -> None:
    """Refuse a bad result file before a long calculation."""
    if values.table and values.table.suffix not in (".csv", ".xlsx"):
        raise _usage("--table needs a .csv or .xlsx file")
    if values.figure:
        kinds = (".png", ".pdf", ".svg", ".jpg")
        if values.figure.suffix not in kinds:
            raise _usage("--figure needs a .png, .pdf or .svg file")
    for path in (values.table, values.figure):
        if path and not path.parent.is_dir():
            raise _usage(f"the folder {path.parent} does not exist")


def _table_of(model: Any) -> Any:
    """Return the most detailed table: blocks, layers or sources."""
    for name in ("section_", "changes_", "layers_", "sources_"):
        if hasattr(model, name):
            return getattr(model, name)
    return model.to_frame()


def _write_table(table: Any, path: Path, index: bool = False) -> None:
    if path.suffix == ".xlsx":
        table.to_excel(path, index=index)
    elif path.suffix == ".csv":
        table.to_csv(path, index=index)
    else:
        raise _usage(f"{path} must end with .csv or .xlsx")
    print(f"Written: {path}")


def _save_figure(draw: Any, path: Path) -> None:
    import matplotlib

    # A terminal has no window to show.
    with matplotlib.rc_context({"backend": "agg"}):
        axes = draw()
        figure = getattr(axes, "figure", None) or axes
        figure.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Written: {path}")


def _first_line(method: Any) -> str:
    return (method.__doc__ or "").strip().partition("\n")[0]


def _usage(message: str) -> SystemExit:
    _tell("error", message)
    return SystemExit(2)


def _show_warning(message, *_: Any, **__: Any) -> None:
    _tell("warning", message)


def _tell(kind: str, message: object) -> None:
    print(f"watex: {kind}: {message}", file=sys.stderr)
