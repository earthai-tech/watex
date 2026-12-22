"""Directive that writes the help of SBC in the pages of the site.

``sbc-settings:: Soundings`` explains each setting of one part, with
the words of its "?" in the application. They are written only once,
in ``sbc/src/sbc/help.py``, which needs no window.
"""

import sys
from pathlib import Path

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

_CODE = Path(__file__).parents[3] / "sbc" / "src"
_MARKS = {"<b>": "**", "</b>": "**", "<i>": "*", "</i>": "*"}


class SettingsOfPart(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True

    def run(self):
        sys.path.insert(0, str(_CODE))
        try:
            from sbc import help as pages
        finally:
            sys.path.remove(str(_CODE))
        self.env.note_dependency(pages.__file__)
        lines = []
        for name in pages.PARTS[self.arguments[0]]:
            title, text = pages.SETTINGS[name]
            for tag, mark in _MARKS.items():
                text = text.replace(tag, mark)
            lines += [title, f"    {text}", ""]
        holder = nodes.container()
        content = StringList(lines, source=pages.__file__)
        self.state.nested_parse(content, 0, holder)
        return holder.children


def setup(app):
    app.add_directive("sbc-settings", SettingsOfPart)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
