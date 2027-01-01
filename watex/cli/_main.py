from __future__ import annotations

import argparse
import inspect
import re
import sys
import textwrap
import warnings
from collections.abc import Callable, Sequence
from glob import glob
from pathlib import Path
from typing import Any

import numpy as np

from ..exceptions import SurveyError, WatexError, WatexWarning
from ._options import (
    _two_numbers,
    _values,
    _whole_numbers,
    add_look,
    add_options,
    describe_views,
    given,
    pair,
)

#: Commands that run one method: name of the method, and its help.
METHODS = {
    "erp": ("erp", "best place to drill on a resistivity profile"),
    "erp-map": ("erp_map", "axes and places to check on many lines"),
    "ves": ("ves", "layers under a vertical electrical sounding"),
    "ert": ("ert", "section of the resistivity under a line"),
    "madf": ("madf", "unusual parts of a line, such as a leak"),
    "ip": ("ip", "section of the polarization, clay or water"),
    "target": ("target", "leachate, from the resistivity and the IP"),
    "water-content": (
        "water_content",
        "how much water a waste or a soil holds, with a range",
    ),
    "sip": ("sip", "sections of the phase at several frequencies"),
    "ssip": ("ssip", "the same, from raw .SRS recordings"),
    "timelapse": ("", "what changed under a line between two dates"),
    "sp": ("sp", "sources of a self-potential profile"),
    "sp-section": ("sp_section", "where water leaves and arrives"),
    "inflows": ("inflows", "how deep to drill, from old boreholes"),
    "pumping": ("pumping", "properties of an aquifer"),
    "step-test": ("step_test", "losses and efficiency of a borehole"),
    "hydraulic-section": (
        "hydraulic_section",
        "hydraulic conductivity between boreholes",
    ),
    "water": ("water", "quality of water samples"),
    "turbidity": ("turbidity", "suspended matter from the turbidity"),
    "rating": ("rating", "suspended matter from the flow of a river"),
    "gaps": ("gaps", "missing values of a river station"),
    "flux": ("flux", "suspended matter that a river carries"),
    "sediment-quality": (
        "sediment_quality",
        "metals, PAHs and PCBs against limits of toxicity",
    ),
    "contaminants": (
        "contaminants",
        "metals, PAHs and PCBs that a river carries",
    ),
    "budget": ("budget", "part of each tributary, and what is stored"),
    "jar-tests": ("", "best dose of coagulant in each jar test"),
    "plant-sensors": ("", "wrong values of the sensors of a plant"),
    "dose": ("", "dose of coagulant for a new water, with a range"),
    "flood-forecast": (
        "",
        "turbidity some hours ahead, from the rain",
    ),
    "pit-inflow": ("", "water that a mine must pump out of its pit"),
    "water-source": ("", "values to plan for, from some samples"),
    "treatment-train": (
        "",
        "water after several treatments, or the ones to choose",
    ),
    "batches": ("", "treated water to release, to hold or to reject"),
    "irrigation": ("", "area, salt and metals of an irrigation"),
    "service-cost": ("", "price of a cubic metre, and its risk"),
    "water-watch": ("", "state of a water, and the alerts to send"),
    "probe-correction": ("", "probes corrected from the cleanings"),
    "station-network": ("", "where on a river a pollution came in"),
    "station-power": ("", "solar panel and battery of a station"),
}
#: Methods that are not steps of a pipeline.
DIRECT = {
    "jar-tests": "JarTest",
    "plant-sensors": "SensorCheck",
    "dose": "DoseAdvisor",
    "flood-forecast": "TurbidityForecast",
    "pit-inflow": "PitInflow",
    "water-source": "WaterSource",
    "treatment-train": "TreatmentTrain",
    "batches": "BatchRelease",
    "irrigation": "IrrigationPlan",
    "service-cost": "ServiceCost",
    "water-watch": "WaterWatch",
    "probe-correction": "ProbeCorrection",
    "station-network": "StationNetwork",
    "station-power": "StationPower",
}
#: Those of them that learn from the records of a plant.
PLANT = ("jar-tests", "plant-sensors", "dose", "flood-forecast")
#: Those that read the messages of a station.
STATIONS = ("water-watch", "probe-correction", "station-network")
#: Commands that also need the electrical section of the line.
GUIDED = ("sp-section", "hydraulic-section")
OTHERS = {
    "collect": "join the surveys of many sites in one table",
    "rank": "rank the sites of a survey before you drill",
    "check": "show how WATex reads a file, without any calculation",
    "convert": "write an ERT or IP file for another program",
    "example": "write a field dataset of WATex in a file",
    "methods": "list the methods, also those of other packages",
}
#: Methods that read a station, which can need its turbidity curve.
RIVERS = ("turbidity", "rating", "gaps", "flux", "contaminants")
#: Those that add the flux over the time.
LOADS = ("flux", "contaminants")
#: Arguments of ``fit`` that have their own word in a terminal.
_ASKED = {
    *("surveys", "samples", "outlet", "inputs", "substance"),
    *("visits", "parts"),
}
#: Its samples come from boreholes, and not from a river.
WASTE = "water-content"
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
    options: list[str] = []
    try:
        values = _parser(words).parse_args(words)
        options = values._options
        with warnings.catch_warnings():
            # Those of other packages say nothing about the data.
            warnings.simplefilter("ignore")
            warnings.simplefilter("default", WatexWarning)
            warnings.showwarning = _warn_once(options)
            values._run(values)
    except SystemExit as stop:
        # argparse stops this way, also after --help.
        return int(stop.code or 0)
    except (WatexError, OSError) as error:
        _tell("error", _for_terminal(str(error), options))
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
            command.set_defaults(_options=[])
            if name == "check":
                _build_check(
                    command,
                    next((w for w in words if w in METHODS), ""),
                )
            else:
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
    if name in DIRECT:
        import watex

        return getattr(watex, DIRECT[name])
    from ..pipeline._plugins import make_step

    method = METHODS.get(name, (name,))[0]
    return type(make_step(method, method=True))


def _add_method(parser: argparse.ArgumentParser, name: str) -> None:
    method = _class_of(name)
    parser.description = _first_line(method)
    several = name in SEVERAL
    if name == "pit-inflow":
        _build_pit(parser, method)
        return
    parser.add_argument(
        "data",
        metavar="DATE=FILE" if name == "timelapse" else "FILE",
        nargs="+" if several else None,
        help="Files of the field."
        if several
        else "File of the field.",
    )
    reading = parser.add_argument_group("reading of the file")
    fit = add_options(
        reading,
        method.fit,
        # The samples of a river have their own words.
        skip=(_ASKED | {"lines"})
        - ({"samples"} if name in (WASTE, "plant-sensors") else set()),
    )
    if name == "timelapse":
        reading.add_argument(
            "--ip",
            action="store_true",
            help="Follow the chargeability or the phase too.",
        )
    if name in GUIDED:
        _add_guide(reading, name)
    settings = parser.add_argument_group("settings of the method")
    skip = {"limits"} if name in (*PLANT, "water-watch") else set()
    init = add_options(
        settings, method.__init__, doc=method, skip=skip
    )
    if name in ("dose", "plant-sensors"):
        init += _add_plant(settings, name)
    if name in STATIONS:
        init += _add_station(reading, settings, name)
    if name == "treatment-train":
        _add_train(settings)
    results = parser.add_argument_group("results")
    if name == "water-watch":
        _add_alerts(results)
    _add_files(results)
    plot = []
    if hasattr(method, "plot"):
        plot = _add_plot(results, method)
        if "style" in inspect.signature(method.plot).parameters:
            look = parser.add_argument_group("look of the figure")
            plot += add_look(look)
    if name in ("erp", "ves"):
        results.add_argument(
            "--interpret",
            action="store_true",
            help="Say what the result can mean: the ground of each "
            "layer, or all the anomalies of the line. The figure "
            "shows it too.",
        )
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
        results.add_argument(
            "--uses",
            action="store_true",
            help="Say if each sample is good to drink, for the crops "
            "and for the cattle. --table writes it.",
        )
    if name == "budget":
        _add_budget(reading, results)
    if name in RIVERS:
        _add_river(reading, results, name)
    parser.set_defaults(
        _run=_run_method,
        _method=method,
        _names={"init": init, "fit": fit, "plot": plot},
        _options=[*init, *fit, *plot],
    )


def _build_pit(parser: argparse.ArgumentParser, method: Any) -> None:
    """Ask for a pit, which has numbers and no file."""
    settings = parser.add_argument_group("the pit and its ground")
    init = add_options(settings, method.__init__, doc=method)
    fit = add_options(settings, method.fit)
    results = parser.add_argument_group("results")
    results.add_argument(
        "--well",
        action="append",
        type=float,
        metavar="NUMBER",
        help="Distance of a well from the center of the pit (m), to "
        "know how much its water falls. Repeat it for each well.",
    )
    _add_files(results)
    parser.set_defaults(
        _run=_run_method,
        _method=method,
        _names={"init": init, "fit": fit, "plot": []},
        _options=[*init, *fit],
    )


def _add_train(group: argparse._ArgumentGroup) -> None:
    """Let WATex choose the steps, or plan for the worst days."""
    for action in group._group_actions:
        if action.dest == "steps":
            action.required = False
            action.help = (
                "Treatment, from the raw water to the tank. Repeat "
                "it for each one. Without it, WATex proposes some."
            )
    group.add_argument(
        "--scale",
        choices=["home", "village", "plant"],
        default="village",
        help="Largest installation to propose, without --steps. "
        "[default: village]",
    )
    group.add_argument(
        "--wet-months",
        type=_whole_numbers,
        metavar="N[,N...]",
        help="Months of the rain, such as 5,6,7, as for watex "
        "water-source.",
    )
    group.add_argument(
        "--each-sample",
        action="store_true",
        help="Treat each sample, and not the values to plan for.",
    )


def _run_train(model: Any, values: argparse.Namespace) -> Any:
    """Fit the train, or return the table of the proposed ones."""
    from ..io import read_water
    from ..water import WaterSource

    water = read_water(
        values.data, **given(values, values._names["fit"])
    )
    use = {
        n: getattr(model, n)
        for n in ("use", "limits")
        if getattr(model, n) is not None
    }
    if len(water) > 1 and not values.each_sample:
        months = values.wet_months
        water = WaterSource(wet_months=months, **use).fit(water)
        print(f"Values to plan for, from {len(water.data_)} samples.")
    if model.steps is None:
        return model.propose(water, scale=values.scale, **use)
    model.fit(water)
    return None


def _show_mine(model: Any) -> None:
    """Print the table of a method for the water of a mine."""
    if hasattr(model, "drawdown"):
        return
    table = model.to_frame()
    if hasattr(model, "released_") and "decision" in table:
        table = table[table["decision"] != "release"]
        if table.empty:
            print("Every batch can leave.")
            return
    print(_plain_table(table))
    effects = getattr(model, "effects_", None)
    if effects is not None and len(effects):
        print("Result of the year at the two ends of each range:")
        print(_plain_table(effects))


def _plain_table(table: Any) -> str:
    return table.to_string(index=False, na_rep="", float_format=_short)


def _add_river(
    reading: argparse._ArgumentGroup,
    results: argparse._ArgumentGroup,
    name: str,
) -> None:
    """Join the steps from the turbidity to the flux."""
    if name == "turbidity":
        results.add_argument(
            "--station",
            metavar="FILE",
            help="A station with a date and a turbidity. --table "
            "writes it with its concentration.",
        )
        return
    reading.add_argument(
        "--samples",
        metavar="FILE",
        help="Samples with turbidity and concentration, for a "
        "station that has only the turbidity.",
    )
    if name == "contaminants":
        reading.add_argument(
            "--contents",
            metavar="FILE",
            required=True,
            help="Content of the suspended matter, one row for each "
            "sample, as watex sediment-quality reads it.",
        )
        results.add_argument(
            "--year-start",
            type=int,
            default=1,
            metavar="N",
            help="First month of the year. [default: 1]",
        )
    if name in LOADS:
        _add_complete(reading)
        results.add_argument(
            "--by",
            choices=["year", "month", "day", "month of the year"],
            default="year",
            help="Periods of --table. [default: year]",
        )


def _add_plant(group: argparse._ArgumentGroup, name: str) -> list[str]:
    """Ask for the limits of a pump or of the sensors."""
    how: dict[str, Any] = {
        "metavar": "LOW,HIGH",
        "help": "Lowest and highest dose that the plant can give "
        "(mg/L), such as 3,80.",
    }
    if name == "plant-sensors":
        how = {
            "action": "append",
            "metavar": "NAME=LOW,HIGH",
            "help": "Range of an instrument, such as "
            "turbidity=0,1000. Repeat it for each one.",
        }
    else:
        group.add_argument(
            "--water",
            metavar="FILE",
            help="Raw water that needs a dose, one row for each. "
            "--table writes its doses.",
        )
    read = _two_numbers if name == "dose" else pair(_two_numbers)
    group.add_argument(
        "--limits", type=read, default=argparse.SUPPRESS, **how
    )
    return ["limits"]


def _add_station(
    reading: argparse._ArgumentGroup,
    settings: argparse._ArgumentGroup,
    name: str,
) -> list[str]:
    """Ask for the visits, and for the limits of a place."""
    reading.add_argument(
        "--visits",
        metavar="FILE",
        required=name == "probe-correction",
        help="Notes of the cleanings: date, quantity, before, after, "
        "standard and reading."
        if name == "probe-correction"
        else "Table with the date of each cleaning. A clean probe "
        "jumps, and this is not an alert.",
    )
    if name != "water-watch":
        return []
    settings.add_argument(
        "--limits",
        action="append",
        type=pair(_values),
        default=argparse.SUPPRESS,
        metavar="NAME=[LOW,]HIGH",
        help="Limit of this place, such as turbidity=50 or "
        "ph=6.5,8.5. Repeat it for each quantity.",
    )
    return ["limits"]


def _add_alerts(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--sms",
        action="store_true",
        help="Write the text of each alert, ready to send.",
    )
    group.add_argument(
        "--rules",
        type=Path,
        metavar="FILE",
        help="Write the rules of today in a .json file, for the board "
        "of the station.",
    )
    group.add_argument(
        "--events",
        metavar="FILE",
        help="What really happened, with start and end: count what "
        "the alerts saw and missed.",
    )
    group.add_argument(
        "--samples",
        metavar="FILE",
        help="With --events, analyses with date and confirmed.",
    )


def _fit_station(model: Any, values: argparse.Namespace) -> None:
    options = given(values, values._names["fit"])
    if values._method.__name__ != "StationNetwork":
        options["visits"] = values.visits
    model.fit(values.data, **options)


def _show_station(model: Any, values: argparse.Namespace) -> None:
    """Print the alerts, the reaches or the errors of the probes."""
    from ..io._table import read_table
    from ..iot import AlertReview

    table = model.to_frame()
    if not hasattr(model, "alerts_"):
        print(_plain_table(table))
        if hasattr(model, "reaches_") and model.hours_ >= 0:
            visits = values.visits
            if visits is not None:
                visits, _ = read_table(visits)
            print("Where each pollution came in:")
            print(_plain_table(model.locate(visits=visits)))
        return
    if values.sms:
        print("\n".join(model.messages()) or "No alert.")
    elif table.empty:
        print("No alert.")
    else:
        keep = ["start", "end", "state", "reason"]
        print(_plain_table(table[keep]))
    if values.rules:
        print(f"Written: {model.write_rules(values.rules)}")
    if values.events:
        review = AlertReview()
        review.fit(model, values.events, samples=values.samples)
        print()
        _show_summary(review, [])
    elif values.samples:
        raise _usage("--samples needs --events")


def _show_plant(model: Any, values: argparse.Namespace) -> None:
    """Print the tables of a treatment plant."""
    if hasattr(model, "problems_"):
        table = model.problems_
        print(
            table.to_string(index=False)
            if len(table)
            else "No problem was found."
        )
        return
    if not hasattr(model, "comparison_"):
        table = model.to_frame().round(1)
        print(table.head(10).to_string(index=False))
        if len(table) > 10:
            print(f"... {len(table) - 10} more: use --table FILE")
        return
    print("Tests that the model did not know:")
    print(model.comparison_.round(2).to_string())
    if hasattr(model, "advise"):
        if values.water:
            advice = model.advise(values.water)
            print("Doses for the new water, the last rows:")
            print(advice.round(1).tail(5).to_string(index=False))
    else:
        print("After the last row of the file:")
        print(model.predict().round(2).to_string(index=False))


def _add_complete(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--complete",
        action="store_true",
        help="Estimate the missing concentrations first, as watex "
        "gaps does.",
    )
    group.add_argument(
        "--max-gap",
        metavar="TIME",
        help="With --complete, leave longer gaps empty, such as 30D.",
    )


def _add_budget(
    reading: argparse._ArgumentGroup, results: argparse._ArgumentGroup
) -> None:
    """Ask for the stations upstream."""
    reading.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        type=pair(str),
        metavar="NAME=FILE",
        help="Tributaries and stations upstream, with their names.",
    )
    _add_complete(reading)
    results.add_argument(
        "--by",
        choices=["year", "month", "month of the year"],
        help="Write one row for each period in --table. By default, "
        "one row for each station.",
    )


def _fit_budget(model: Any, values: argparse.Namespace) -> None:
    from ..hydrology import GapFiller

    def read(file: str) -> Any:
        if not values.complete:
            return file
        print(f"{Path(file).name}: ", end="")
        filler = GapFiller(
            max_gap=values.max_gap, verbose=values.verbose
        ).fit(file)
        print(f"{filler.filled_:.3g} % estimated")
        return filler

    model.fit(
        read(values.data),
        {name: read(file) for name, file in values.inputs},
        **given(values, values._names["fit"]),
    )


def _find_river(values: argparse.Namespace) -> dict[str, Any]:
    """Return what ``fit`` reads, with the concentration."""
    from ..hydrology import GapFiller, TurbidityCurve
    from ..io import read_river

    options = given(values, values._names["fit"])
    if values.samples is None and not getattr(
        values, "complete", False
    ):
        return {"data": values.data, **options}
    reading = {
        n: options.pop(n) for n in ("columns", "sheet") if n in options
    }
    data = read_river(values.data, **reading)
    if values.samples is not None:
        curve = TurbidityCurve().fit(values.samples)
        print(
            f"Turbidity curve of {Path(values.samples).name}: "
            f"C = {curve.factor_:.3g} T^{curve.power_:.3g}, usual "
            f"error x{curve.error_factor_:.2f}"
        )
        data = curve.transform(data)
        others = options.get("stations", {})
        for name, file in others.items():
            other = read_river(file)
            if "turbidity" in other:
                others[name] = curve.transform(other)
    if getattr(values, "complete", False):
        data = GapFiller(
            max_gap=values.max_gap, verbose=values.verbose
        ).fit(data)
        _show_summary(data, values._options)
    return {"data": data, **options}


def _add_guide(group: argparse._ArgumentGroup, name: str) -> None:
    """Ask for the electrical section, or for what replaces it."""
    choice = group.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--ert",
        metavar="FILE",
        help="Resistivity line at the same place, as watex ert "
        "reads it. Its section is found first.",
    )
    if name == "sp-section":
        choice.add_argument(
            "--resistivity",
            type=float,
            metavar="NUMBER",
            help="One resistivity for all the ground (ohm.m), when "
            "there is no line.",
        )
    else:
        choice.add_argument(
            "--ip",
            metavar="FILE",
            help="Polarization line at the same place, as watex ip "
            "reads it. Better than --ert with clay or salt water.",
        )
    group.add_argument(
        "--topography",
        metavar="FILE",
        help="A table with x and elevation (m), for this line.",
    )


def _find_guide(values: argparse.Namespace) -> dict[str, Any]:
    """Return the section that ``fit`` needs, under its name."""
    from ..geophysics.ert import ERT
    from ..geophysics.ip import IP

    if getattr(values, "resistivity", None) is not None:
        return {"resistivity": values.resistivity}
    kind, file = (ERT, values.ert) if values.ert else (IP, values.ip)
    section = kind(verbose=values.verbose).fit(
        file, topography=values.topography
    )
    print(
        f"{kind.__name__} of {Path(file).name}: "
        f"misfit {section.misfit_:.3g} %"
    )
    sp = values._method.__name__ == "SPSection"
    return {"resistivity" if sp else "guide": section}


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
    # The topography is that of the file, which `fit` reads.
    skip = {"kind", "dates", "topography"}
    names = add_options(group, method.plot, skip=skip)
    views = describe_views(method.plot)
    if views:
        group.add_argument(
            "--view",
            dest="kind",
            default=argparse.SUPPRESS,
            metavar="NAME[,NAME]",
            help=views,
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
    if values._method.__name__ == "TreatmentTrain":
        settings.setdefault("steps", None)
    model = values._method(verbose=values.verbose, **settings)
    if getattr(values, "ip", False):
        from ..geophysics.ip import IP

        model.set_params(ert=IP())
    if hasattr(values, "inputs"):
        _fit_budget(model, values)
    elif hasattr(values, "well"):
        model.fit(**given(values, names["fit"]))
    elif hasattr(values, "each_sample"):
        proposed = _run_train(model, values)
        if proposed is not None:
            if values.figure:
                raise _usage("--figure needs --steps")
            print(_plain_table(proposed))
            for note in proposed.attrs["log"]:
                print(textwrap.fill(f"Note: {note}", 78))
            if values.table:
                _write_table(proposed, values.table)
            return
    elif hasattr(values, "visits"):
        _fit_station(model, values)
    elif hasattr(values, "samples") and "samples" not in names["fit"]:
        river = _find_river(values)
        if getattr(values, "contents", None):
            river["samples"] = values.contents
            model.set_params(flux=_flux_from(values.year_start))
        model.fit(**river)
    else:
        more = _find_guide(values) if hasattr(values, "ert") else {}
        model.fit(_data(values), **given(values, names["fit"]), **more)
    if hasattr(model, "substances_"):
        # Their table says the same, with the names.
        _show_summary(
            model, values._options, ("substances", "status", "total")
        )
        _show_substances(model.table_)
    elif type(model).__name__ == "JarTest":
        # The table that follows has all the results.
        _show_summary(model, values._options, tuple(model._results))
    else:
        _show_summary(model, values._options)
    if type(model).__name__ in [DIRECT[n] for n in PLANT]:
        _show_plant(model, values)
    elif hasattr(values, "visits"):
        _show_station(model, values)
    elif type(model).__name__ in DIRECT.values():
        _show_mine(model)
    if getattr(values, "well", None):
        falls = model.drawdown(values.well)
        for place, fall in zip(values.well, falls, strict=True):
            print(f"Water at {place:g} m falls by {fall:.3g} m")
    if hasattr(model, "balance_"):
        table = model.table_.reset_index()
        print(table.to_string(index=False, float_format=_short))
    for name in ("zones_", "sites_"):
        table = getattr(model, name, None)
        if table is not None and len(table):
            print(table.round(2).to_string(index=False))
    if hasattr(model, "mean_") and hasattr(model, "zone"):
        print("Water of the whole section:")
        print(model.zone().round(3).to_string())
        if model.samples_ is not None and _several(model.samples_):
            print("Each borehole, predicted by the others:")
            print(model.check_samples().round(2).to_string())
    if getattr(values, "wells", None):
        print("Each well, predicted by the others:")
        print(model.check_wells().round(0).to_string(na_rep="-"))
    drawn = model
    if getattr(values, "interpret", False):
        drawn = model.interpret()
        print()
        print(drawn)
    if getattr(values, "available_drawdown", None) is not None:
        flow = model.long_term_yield(
            available_drawdown=values.available_drawdown,
            years=values.years,
        )
        print(
            f"Flow for {values.years:g} "
            f"{'year' if values.years == 1 else 'years'}: "
            f"{flow:.3g} {model.flow_unit}"
        )
    if getattr(values, "treatment", None):
        plan = model.treatment(values.treatment)
        print()
        _show_treatment(plan)
    if getattr(values, "uses", False):
        print()
        print(_plain_table(model.uses()))
    if values.table:
        _write_table(_river_table(model, values), values.table)
    if values.figure:
        kind = drawing.get("kind")
        if kind and "," in kind:
            drawing["kind"] = [k.strip() for k in kind.split(",")]
        _save_figure(lambda: drawn.plot(**drawing), values.figure)


def _several(samples: Any) -> bool:
    return samples["site"].nunique() > 1


def _flux_from(month: int) -> Any:
    from ..hydrology import SedimentFlux

    return SedimentFlux(year_start=month)


def _short(x: float) -> str:
    """Write three digits that count, without any exponent."""
    if abs(x) < 1000:
        return f"{x:,.3g}"
    return f"{float(f'{x:.3g}'):,.0f}"


def _show_substances(table: Any) -> None:
    """Print one row for each contaminant."""
    shown = table.drop(
        columns=["samples", "below", "low", "high"]
        if "status" in table
        else []
    )
    print(
        shown.reset_index().to_string(
            index=False,
            na_rep="",
            float_format=_short,
        )
    )


def _river_table(model: Any, values: argparse.Namespace) -> Any:
    """Return the series or the loads of a river, or the results."""
    if getattr(values, "uses", False):
        return model.uses()
    if getattr(values, "by", None):
        return model.by(values.by).reset_index()
    if getattr(values, "station", None):
        return model.transform(values.station)
    if hasattr(model, "filled_"):
        return model.data_
    if getattr(values, "water", None):
        return model.advise(values.water)
    for name in ("clean_", "corrected_", "tested_"):
        if hasattr(model, name):
            return getattr(model, name)
    if hasattr(model, "balance_"):
        return model.table_.reset_index()
    if hasattr(model, "trends_"):
        trends = model.trends_.rename(
            columns={"low": "trend_low", "high": "trend_high"}
        )
        return model.table_.join(trends).reset_index()
    return _table_of(model)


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
        help="Table of the parameters of the known sites.",
    )
    parser.add_argument(
        "boreholes",
        metavar="BOREHOLES",
        nargs="?",
        help="Table of their flows, if the first one has none.",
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
        _options=[*init, *fit],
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
    _show_summary(study, values._options)
    print()
    print(sites.to_string(float_format="%.2f"))
    if values.table:
        _write_table(sites, values.table, index=True)
    if values.figure:
        _save_figure(lambda: study.plot(sites), values.figure)


def _build_collect(parser: argparse.ArgumentParser) -> None:
    from ..geophysics.erp import ResistivityProfiling
    from ..geophysics.ves import VerticalSounding

    parser.description = (
        "Join the surveys of many sites in one table, ready for "
        "watex rank. The name of a file is that of its site."
    )
    parser.add_argument(
        "file",
        metavar="TABLE",
        type=Path,
        help="Table to write, .csv or .xlsx.",
    )
    reading = parser.add_argument_group("surveys")
    for name, text in (
        ("--erp", "Resistivity profiles, one for each site."),
        ("--ves", "Soundings, one for each site."),
    ):
        reading.add_argument(
            name, nargs="+", default=[], metavar="FILE", help=text
        )
    reading.add_argument(
        "--sites",
        metavar="FILE",
        help="Table with a column site, and what you know about each "
        "one, such as geology, easting and northing.",
    )
    reading.add_argument(
        "--skip-errors",
        action="store_true",
        help="Leave out the files that cannot be used, and name them.",
    )
    names = {}
    for title, method, keep in (
        ("profiles", ResistivityProfiling, {"method"}),
        ("soundings", VerticalSounding, _VES_OPTIONS),
    ):
        group = parser.add_argument_group(f"settings of the {title}")
        every = inspect.signature(method).parameters
        names[title] = add_options(
            group, method.__init__, doc=method, skip={*every} - keep
        )
    for kind, title in (("erp", "profiles"), ("ves", "soundings")):
        reading.add_argument(
            f"--{kind}-columns",
            action="append",
            type=pair(str),
            default=[],
            metavar="YOURS=WATEX",
            help=f"Your names of the columns of the {title}. Repeat "
            "it for each column.",
        )
    parser.set_defaults(
        _run=_run_collect,
        _names=names,
        _options=sum(names.values(), []),
    )


_VES_OPTIONS = {"n_layers", "array", "search_depth", "area_method"}


def _run_collect(values: argparse.Namespace) -> None:
    from ..geophysics.erp import ResistivityProfiling
    from ..geophysics.ves import VerticalSounding
    from ..io._table import read_table
    from ..learning import collect_features

    if not values.erp and not values.ves:
        raise _usage("give the files of --erp, of --ves or of both")
    _check_output(values.file, "TABLE")
    sites: dict[str, list[Any]] = {}
    for name, kind, title in (
        ("erp", ResistivityProfiling, "profiles"),
        ("ves", VerticalSounding, "soundings"),
    ):
        files = getattr(values, name)
        columns = dict(getattr(values, f"{name}_columns")) or None
        settings = given(values, values._names[title])
        for file in _find_files(files):
            try:
                model = kind(**settings).fit(file, columns=columns)
            except (WatexError, OSError) as error:
                text = _for_terminal(
                    str(error).replace(
                        "columns={", f"{name}_columns={{"
                    ),
                    values._options,
                )
                if not values.skip_errors:
                    raise type(error)(f"{file}: {text}") from error
                _tell("warning", f"{file} is left out: {text}")
                continue
            sites.setdefault(Path(file).stem, []).append(model)
    if not sites:
        raise SurveyError("No file could be used.")
    table = collect_features(sites).rename_axis("site").reset_index()
    if values.sites:
        known, _ = read_table(values.sites)
        if "site" not in known:
            raise SurveyError(
                f"{values.sites} has no column 'site'. Columns are: "
                f"{', '.join(map(str, known))}."
            )
        known["site"] = known["site"].astype(str)
        missing = sorted(set(table["site"]) - set(known["site"]))
        if missing:
            _tell(
                "warning",
                f"{values.sites} does not have {', '.join(missing)}",
            )
        # What the author of the table wrote has priority.
        same = [c for c in table if c in known and c != "site"]
        table = table.drop(columns=same).merge(
            known, on="site", how="left"
        )
    count = "site" if len(table) == 1 else "sites"
    print(f"{len(table)} {count}, {table.shape[1] - 1} columns")
    print(_short_table(table))
    _write_table(table, values.file)


def _short_table(table: Any) -> str:
    """The first columns, as many as a terminal shows."""
    text = ""
    for count in range(2, table.shape[1] + 1):
        wider = table.iloc[:10, :count].to_string(
            index=False, float_format="%.4g"
        )
        if len(wider.partition("\n")[0]) > 78:
            break
        text = wider
    return text


def _find_files(names: list[str]) -> list[str]:
    """Replace each star, which Windows leaves to the program."""
    files: list[str] = []
    for name in names:
        found = sorted(glob(name)) if "*" in name else [name]
        if not found:
            raise SurveyError(f"No file matches {name!r}.")
        files += found
    return files


def _reader_of(name: str) -> Any:
    return _class_of(name)._reader


def _build_check(
    parser: argparse.ArgumentParser, name: str = ""
) -> None:
    parser.description = "Show how WATex reads a file."
    methods = [m for m in METHODS if m != "timelapse"]
    parser.add_argument(
        "name",
        metavar="METHOD",
        choices=methods,
        help=", ".join(methods),
    )
    parser.add_argument(
        "data", metavar="FILE", nargs="+", help="Files."
    )
    parser.add_argument(
        "--table",
        type=Path,
        metavar="FILE",
        help="Write what was read in a .csv or .xlsx file.",
    )
    names = []
    if name in methods:
        group = parser.add_argument_group("reading of the file")
        names = add_options(group, _reader_of(name), skip={"by", "b"})
    parser.set_defaults(
        _run=_run_check, _options=names, _names=names, figure=None
    )


def _run_check(values: argparse.Namespace) -> None:
    _check_files(values)
    data = values.data if len(values.data) > 1 else values.data[0]
    found = _reader_of(values.name)(
        data, **given(values, values._names)
    )
    table = getattr(found, "data", found)
    rows = "row" if len(table) == 1 else "rows"
    print(f"{len(table)} {rows}, read as {values.name}")
    print(table.head(5).to_string(index=False))
    log = getattr(found, "log", None) or table.attrs.get("log", [])
    for message in log:
        print(f"- {message}")
    if values.table:
        _write_table(table, values.table)


def _build_convert(parser: argparse.ArgumentParser) -> None:
    from ..io import read_ert

    parser.description = (
        "Write an ERT or IP file for another program. The end of the "
        "new name chooses the format."
    )
    parser.add_argument(
        "data", metavar="FILE", help="File that watex ert reads."
    )
    parser.add_argument(
        "file",
        metavar="NEW",
        type=Path,
        help=".dat for Res2dinv or Res3dinv, .ohm for pyGIMLi and "
        "BERT, .obs for SimPEG and UBC-GIF, .csv for a table.",
    )
    parser.add_argument(
        "--site",
        action="store_true",
        help="The electrodes are on a site in 3D, not on one line.",
    )
    group = parser.add_argument_group("reading of the file")
    names = add_options(group, read_ert)
    parser.set_defaults(
        _run=_run_convert, _options=names, _names=names
    )


def _run_convert(values: argparse.Namespace) -> None:
    from ..io import read_ert, read_ert3d, write_ert

    _check_folder(values.file)
    options = given(values, values._names)
    if values.site:
        reads = inspect.signature(read_ert3d).parameters
        wrong = [name for name in options if name not in reads]
        if wrong:
            raise _usage(f"a site has no --{wrong[0]}")
    survey = (read_ert3d if values.site else read_ert)(
        values.data, **options
    )
    write_ert(survey, values.file)
    # What the new file holds, read again.
    back = (read_ert3d if values.site else read_ert)(values.file)
    kinds = [
        name
        for name in ("resistivity", "chargeability", "phase")
        if name in back.data
    ]
    print(
        f"{len(back)} measurements with {len(back.electrodes)} "
        f"electrodes: {', '.join(kinds)}"
    )
    for message in survey.log:
        print(f"- {message}")
    print(f"Written: {values.file}")


def _build_example(parser: argparse.ArgumentParser) -> None:
    from ._examples import DATES, FIELD, FOLDERS, SIMULATED

    parser.description = "Write a file to try the commands."
    parser.add_argument(
        "name",
        metavar="NAME",
        choices=[*FIELD, *SIMULATED, *FOLDERS],
        help=f"from the field: {', '.join(FIELD)}; "
        f"simulated: {', '.join([*SIMULATED, *FOLDERS])}",
    )
    parser.add_argument(
        "file",
        metavar="FILE",
        type=Path,
        help=f"File to write. A folder for {' and '.join(FOLDERS)}.",
    )
    parser.add_argument(
        "--line",
        type=int,
        metavar="N",
        help="One line of gbalo or tankesse.",
    )
    parser.add_argument(
        "--sounding",
        metavar="NAME",
        help="One sounding of boundiali, gbalo or semien.",
    )
    parser.add_argument(
        "--date", choices=list(DATES), help="Date of timelapse."
    )
    parser.add_argument(
        "--part",
        choices=["known", "new", "tests", "line", "wells", "samples"],
        help="Part of bagoue: the boreholes with their flow (known), "
        "or 20 others without it (new). Part of hydraulic-section: "
        "the pumping tests or the resistivity line. Part of target: "
        "the line or the wells. Part of water-content: the line or "
        "the samples.",
    )
    parser.add_argument(
        "--station",
        choices=["New Mara Bridge", "Emarti"],
        help="Station of mara. Emarti is upstream.",
    )
    parser.set_defaults(_run=_run_example)


def _run_example(values: argparse.Namespace) -> None:
    from ._examples import FIELD, FOLDERS, SIMULATED

    if values.name in FOLDERS:
        _check_folder(values.file)
        files = FOLDERS[values.name]()
        for name, table in files.items():
            path = values.file / name
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
        print(f"Written: {len(files)} files in {values.file}")
        return
    make = (FIELD | SIMULATED)[values.name]
    options = {}
    for name in ("line", "sounding", "date", "part", "station"):
        value = getattr(values, name)
        if value is None:
            continue
        if name not in inspect.signature(make).parameters:
            raise _usage(f"{values.name} has no --{name}")
        options[name] = value
    _write_table(make(**options), values.file)


def _build_methods(parser: argparse.ArgumentParser) -> None:
    parser.description = "List the methods that you can use."
    parser.set_defaults(_run=_run_methods)


def _run_methods(values: argparse.Namespace) -> None:
    for name, (_, text) in METHODS.items():
        print(f"{name:18} {text}")
    for name in sorted(_plugins()):
        print(f"{name:18} {_first_line(_class_of(name))}")


_BUILD = {
    "rank": _build_rank,
    "collect": _build_collect,
    "convert": _build_convert,
    "example": _build_example,
    "methods": _build_methods,
}


def _check_files(values: argparse.Namespace) -> None:
    """Refuse a bad result file before a long calculation."""
    if values.table:
        _check_output(values.table, "--table")
    if values.figure:
        kinds = (".png", ".pdf", ".svg", ".jpg")
        if values.figure.suffix not in kinds:
            raise _usage("--figure needs a .png, .pdf or .svg file")
        _check_folder(values.figure)


def _check_output(path: Path, name: str) -> None:
    if path.suffix not in (".csv", ".xlsx"):
        raise _usage(f"{name} needs a .csv or .xlsx file")
    _check_folder(path)


def _check_folder(path: Path) -> None:
    if not path.parent.is_dir():
        raise _usage(f"the folder {path.parent} does not exist")


def _table_of(model: Any) -> Any:
    """Return the most detailed table, such as blocks or layers."""
    tables = ("section_", "changes_", "layers_", "sources_")
    for name in (*tables, "points_", "table_"):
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
        if isinstance(axes, np.ndarray):
            axes = axes.flat[0]
        figure = getattr(axes, "figure", None) or axes
        figure.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Written: {path}")


def _first_line(method: Any) -> str:
    return (method.__doc__ or "").strip().partition("\n")[0]


def _usage(message: str) -> SystemExit:
    _tell("error", message)
    return SystemExit(2)


def _warn_once(options: list[str]) -> Callable[..., None]:
    """Show a warning that comes back with other numbers only once."""
    seen = set()

    def show(message: Warning | str, *_: Any, **__: Any) -> None:
        text = _for_terminal(str(message), options)
        kind = re.sub(r"\d+(\.\d+)?", "0", text)
        if kind not in seen:
            seen.add(kind)
            _tell("warning", text)

    return show


def _for_terminal(message: str, options: list[str]) -> str:
    """Name the options as they are typed, not as in Python."""
    message = re.sub(
        r"(erp_|ves_|)columns=\{'([^']*)': '([^']*)'\}",
        lambda m: f'--{m[1].replace("_", "-")}columns "{m[2]}={m[3]}"',
        message,
    )
    message = message.replace(
        ", or read them all with read_soundings", ""
    )
    message = message.replace(
        "TurbidityCurve gives it from the turbidity.",
        "Add --samples FILE to find it from the turbidity.",
    ).replace("see GapFiller.", "see watex gaps.")

    def typed(name: str) -> str:
        name = "view" if name == "kind" else name
        return f"--{name.replace('_', '-')}"

    message = re.sub(
        r"(\w+)='([^']*)'",
        lambda m: (
            f'{typed(m[1])} "{m[2]}"' if m[1] in options else m[0]
        ),
        message,
    )
    message = re.sub(
        r"\b(\w+)=(\d+(?:\.\d+)?)",
        lambda m: f"{typed(m[1])} {m[2]}" if m[1] in options else m[0],
        message,
    )
    return re.sub(
        r"`(\w+)`",
        lambda m: typed(m[1]) if m[1] in options else m[0],
        message,
    )


def _show_summary(
    model: Any, options: list[str], skip: tuple[str, ...] = ()
) -> None:
    """Print the results, with the long notes on several lines."""
    renamed = r"Column '([^']*)' was read as '([^']*)'\. ?"
    text = _for_terminal(str(model.summary()), options)
    for line in text.splitlines():
        if line.split()[0] in skip:
            continue
        columns = re.findall(renamed, line)
        if len(columns) > 1:
            names = ", ".join(f"{a} as {b}" for a, b in columns)
            line = re.sub(renamed, "", line).replace(
                "(note: ", f"(note: Columns were read: {names}. "
            )
            line = line.replace(". )", ".)")
        note = line.startswith("  (") and len(line) > 78
        print(
            textwrap.fill(line, 78, subsequent_indent="   ")
            if note
            else line
        )


def _show_treatment(plan: Any) -> None:
    """Print the treatments below each limit that is passed."""
    if plan.empty:
        print("No treatment is needed.")
    for (site, substance), rows in plan.groupby(
        ["site", "substance"], sort=False
    ):
        needed = rows["needed"].iloc[0]
        print(f"{site}, {substance}: remove {needed:.0f}% or more")
        for row in rows.itertuples():
            removes = (
                "no usual figure"
                if row.removes != row.removes
                else f"removes {row.removes:.0f}%"
            )
            print(
                f"  {row.treatment}: {removes}, enough: {row.enough}"
            )
            print(f"    {row.caution}")


def _tell(kind: str, message: object) -> None:
    print(f"watex: {kind}: {message}", file=sys.stderr)
