"""Directive that writes the options of a command of ``watex``.

``.. cli-options:: erp`` makes one table for each group of ``watex erp
--help``. A new option appears without any change here.
"""

import argparse
import re

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

from watex.cli._main import _parser
from watex.utils.validation import COLUMN_ALIASES


def find_groups(command):
    """Return the title and the options of each group."""
    commands = next(
        a
        for a in _parser(command.split())._actions
        if isinstance(a, argparse._SubParsersAction)
    )
    parser = commands.choices[command.split()[0]]
    for group in parser._action_groups:
        options = [
            a
            for a in group._group_actions
            if not isinstance(a, argparse._HelpAction)
        ]
        if options:
            title = group.title.capitalize()
            yield title.replace("Positional", "Required"), options


def describe(option):
    """Return the name, the explanation and the default."""
    text = (option.help or "").replace("%%", "%")
    text, _, default = text.partition(" [default: ")
    name = option.metavar or ""
    if option.option_strings:
        names = [n for n in option.option_strings if "--no-" not in n]
        value = "" if option.nargs == 0 else name
        if option.choices:
            value = "NAME"
            text += f" Values: {', '.join(option.choices)}."
        name = f"{', '.join(names)} {value}".strip()
    if option.required and option.option_strings:
        default = "required"
    text = re.sub(r"([\\*`_|])", r"\\\1", text)
    # As code, or two hyphens become a dash.
    text = re.sub(r"(?<!\S)(--?[a-z][a-z-]*)", r"``\1``", text)
    return f"``{name}``", text, default.rstrip("]")


class CliOptions(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True

    def run(self):
        lines = []
        for title, options in find_groups(self.arguments[0]):
            lines += [
                f".. rubric:: {title}",
                "",
                ".. list-table::",
                "   :header-rows: 1",
                "   :widths: 34 52 14",
                "",
                "   * - Option",
                "     - Use",
                "     - Default",
            ]
            for option in options:
                name, text, default = describe(option)
                lines += [
                    f"   * - {name}",
                    f"     - {text}",
                    f"     - {default}",
                ]
            lines.append("")
        holder = nodes.container()
        content = StringList(lines, source=self.name)
        self.state.nested_parse(content, 0, holder)
        return holder.children


class ColumnNames(SphinxDirective):
    """List the names that a file can use, from a column to another."""

    required_arguments = 2

    def run(self):
        known = list(COLUMN_ALIASES)
        first, last = map(known.index, self.arguments)
        lines = [
            ".. list-table::",
            "   :header-rows: 1",
            "   :widths: 24 76",
            "",
            "   * - Name in WATex",
            "     - Also found as",
        ]
        for name in known[first : last + 1]:
            words = ", ".join(f"``{o}``" for o in COLUMN_ALIASES[name])
            lines += [f"   * - ``{name}``", f"     - {words}"]
        holder = nodes.container()
        content = StringList(lines, source=self.name)
        self.state.nested_parse(content, 0, holder)
        return holder.children


def setup(app):
    app.add_directive("column-names", ColumnNames)
    app.add_directive("cli-options", CliOptions)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
