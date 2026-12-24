"""Directives that list the tools of the window of the processing.

``sbc-steps:: line`` lists the steps for the lines of ERT and IP, and
``sbc-statistics:: Quality`` the tables and figures of one family.
SBC and these pages read the same lists of WATex, so a new step comes
here without any text to write.
"""

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

from watex.processing._work import GROUPS, STEPS
from watex.statistics._registry import VIEWS

_MAKES = {"table": "Table", "figure": "Figure"}


class _Tools(SphinxDirective):
    """A table with the texts of the window."""

    def table(self, titles, widths, rows):
        lines = [
            ".. list-table::",
            "   :header-rows: 1",
            f"   :widths: {widths}",
            "",
        ]
        for row in [titles, *rows]:
            for i, cell in enumerate(row):
                lines.append(f"   {'  -' if i else '* -'} {cell}")
        holder = nodes.container()
        content = StringList(lines, source=__file__)
        self.state.nested_parse(content, 0, holder)
        return holder.children


class StepsOfKind(_Tools):
    """The steps for one kind of data, in the order of the window."""

    required_arguments = 1
    option_spec = {"without": directives.unchanged}

    def run(self):
        kind = self.arguments[0]
        known = self.options.get("without")
        steps = [
            step
            for step in STEPS.values()
            if kind in step.kinds
            and known not in step.kinds
            and not step.hidden
        ]
        steps.sort(key=lambda step: GROUPS.index(step.group))
        return self.table(
            ("Family", "Step", "What it does"),
            "12 28 60",
            [
                (step.group, f"**{step.title}**", step.tip)
                for step in steps
            ],
        )


class StatisticsOfGroup(_Tools):
    """The tables and figures of one family."""

    required_arguments = 1

    def run(self):
        return self.table(
            ("Name", "Kind", "What it shows"),
            "28 12 60",
            [
                (f"**{view.title}**", _MAKES[view.makes], view.tip)
                for view in VIEWS.values()
                if view.group == self.arguments[0]
            ],
        )


def setup(app):
    app.add_directive("sbc-steps", StepsOfKind)
    app.add_directive("sbc-statistics", StatisticsOfGroup)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
