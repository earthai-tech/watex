"""The ``paper`` directive: a reference that opens on a click.

Closed, it shows the short name and the DOI. Open, it shows the
complete reference, written below the directive, and a link.

    .. paper:: Kouadio et al. (2022)
       :doi: 10.1029/2021WR031623
       :kind: paper

       Kouadio, K. L., ... *Water Resources Research*, **58**.
"""

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective

KINDS = {"paper": "Open the paper", "data": "Open the data"}


class paper(nodes.General, nodes.Element):  # noqa: N801
    """The panel around the complete reference."""


class Paper(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True
    has_content = True
    option_spec = {
        "doi": directives.unchanged_required,
        "kind": lambda text: directives.choice(text, tuple(KINDS)),
        "open": directives.flag,
    }

    def run(self):
        self.assert_has_content()
        doi = self.options.get("doi")
        if not doi:
            raise self.error("A paper needs the option :doi:.")
        kind = self.options.get("kind", "paper")
        panel = paper(name=self.arguments[0], doi=doi, kind=kind)
        panel["open"] = "open" in self.options
        self.state.nested_parse(
            self.content, self.content_offset, panel
        )
        address = f"https://doi.org/{doi}"
        link = nodes.reference("", KINDS[kind], refuri=address)
        panel += nodes.paragraph(
            "",
            "",
            link,
            nodes.Text(f": {address}"),
            classes=["wx-doi"],
        )
        self.set_source_info(panel)
        return [panel]


def visit_html(translator, node):
    opened = " open" if node["open"] else ""
    name, doi = map(translator.encode, (node["name"], node["doi"]))
    translator.body.append(
        f'<details class="wx-paper wx-paper-{node["kind"]}"{opened}>'
        '<summary><span class="wx-paper-icon" aria-hidden="true">'
        f'</span><span class="wx-paper-name">{name}</span>'
        f'<span class="wx-paper-doi">doi: {doi}</span></summary>'
        '<div class="wx-paper-text">'
    )


def depart_html(translator, node):
    translator.body.append("</div></details>")


def ignore(translator, node):
    """Other builders show the reference without a panel."""


def setup(app):
    plain = (ignore, ignore)
    app.add_node(
        paper,
        html=(visit_html, depart_html),
        latex=plain,
        text=plain,
        man=plain,
        texinfo=plain,
    )
    app.add_directive("paper", Paper)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
