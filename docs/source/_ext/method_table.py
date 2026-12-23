"""Directives that write what is registered in WATex.

``method-table`` lists the methods and ``method-references`` their
publications. A new method appears without any change here.
"""

import importlib
import pkgutil
from urllib.parse import quote

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

import watex as wx


def load_all():
    """Import every public subpackage, which registers its methods."""
    for module in pkgutil.walk_packages(wx.__path__, "watex."):
        if "._" not in module.name:
            importlib.import_module(module.name)


class FromRegistry(SphinxDirective):
    """Base of the directives. ``make_lines`` returns the text."""

    def run(self):
        load_all()
        content = StringList(self.make_lines(), source=self.name)
        holder = nodes.container()
        self.state.nested_parse(content, 0, holder)
        return holder.children


class MethodTable(FromRegistry):
    def make_lines(self):
        lines = [
            ".. list-table::",
            "   :header-rows: 1",
            "   :widths: 24 34 42",
            "",
            "   * - Method",
            "     - What it does",
            "     - What it assumes",
        ]
        for row in wx.show_methods().itertuples():
            assumes = row.assumptions
            if not isinstance(assumes, str):
                assumes = " ".join(assumes)
            link = ""
            if row.doi:
                link = (
                    f" (`paper <https://doi.org/{quote(row.doi)}>`__)"
                )
            lines += [
                f"   * - ``{row.name}``",
                f"     - {row.summary}{link}",
                f"     - {assumes.replace('**', '^')}",
            ]
        return lines


class MethodReferences(FromRegistry):
    def make_lines(self):
        methods = wx.show_methods()
        cited = {wx.cite()} | {
            wx.cite(name)
            for name in methods["name"][methods["doi"] != ""]
        }
        return [f"- {text}" for text in sorted(cited)]


def setup(app):
    app.add_directive("method-table", MethodTable)
    app.add_directive("method-references", MethodReferences)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
