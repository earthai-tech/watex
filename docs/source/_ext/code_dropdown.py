"""The ``code-dropdown`` directive: a long script in a closed panel.

It takes the options of ``literalinclude``, plus ``title`` and
``open``. It comes from the documentation of pyCSAMT.
"""

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.directives.code import LiteralInclude


class code_dropdown(nodes.General, nodes.Element):  # noqa: N801
    """The panel around the included code."""


class CodeDropdown(LiteralInclude):
    option_spec = {
        **LiteralInclude.option_spec,
        "title": directives.unchanged,
        "open": directives.flag,
    }

    def run(self):
        included = super().run()
        title = self.options.get("title", "View the source code")
        panel = code_dropdown(title=title)
        panel["open"] = "open" in self.options
        panel.extend(included)
        return [panel]


def visit_html(translator, node):
    opened = " open" if node["open"] else ""
    title = translator.encode(node["title"])
    translator.body.append(
        f'<details class="wx-code"{opened}><summary>'
        '<span class="wx-code-icon" aria-hidden="true">&lt;/&gt;'
        f"</span><span>{title}</span></summary>"
    )


def depart_html(translator, node):
    translator.body.append("</details>")


def ignore(translator, node):
    """Other builders show the code without a panel."""


def setup(app):
    plain = (ignore, ignore)
    app.add_node(
        code_dropdown,
        html=(visit_html, depart_html),
        latex=plain,
        text=plain,
        man=plain,
        texinfo=plain,
    )
    app.add_directive("code-dropdown", CodeDropdown)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
