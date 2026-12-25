"""Directive that writes the help of SBC in the pages of the site.

``sbc-settings:: Soundings`` explains each setting of one part, with
the words of its "?" in the application. SBC, whose code is not in this
repository, writes them in ``app/settings.json``.
"""

import json
from pathlib import Path

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

_TEXTS = Path(__file__).parents[1] / "app" / "settings.json"
_MARKS = {"<b>": "**", "</b>": "**", "<i>": "*", "</i>": "*"}


class SettingsOfPart(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True

    def run(self):
        self.env.note_dependency(str(_TEXTS))
        parts = json.loads(_TEXTS.read_text("utf-8"))
        lines = []
        for setting in parts[self.arguments[0]]:
            text = setting["text"]
            for tag, mark in _MARKS.items():
                text = text.replace(tag, mark)
            lines += [setting["title"], f"    {text}", ""]
        holder = nodes.container()
        content = StringList(lines, source=str(_TEXTS))
        self.state.nested_parse(content, 0, holder)
        return holder.children


def setup(app):
    app.add_directive("sbc-settings", SettingsOfPart)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
