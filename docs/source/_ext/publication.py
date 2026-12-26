"""The ``publication`` directive: a paper of the publications page.

    .. publication:: The complete title of the paper
       :doi: 10.1029/2021WR031623
       :authors: Kouadio, K. L., Kouame, L. N.
       :year: 2022
       :journal: Water Resources Research
       :volume: 58
       :pages: e2021WR031623
       :picture: /images/tutorials/bagoue/decision.png
       :alt: What the picture shows
       :study: tutorial-bagoue

       One or two sentences: what it is about, and the part of WATex.

The picture comes from WATex, never from the paper. A paper without
one takes ``:icon:``, a name of Font Awesome. The authors are pairs of
a family name and initials, so that the button can copy a BibTeX
entry; ``et al.`` may end the list. ``:study:`` is the label of the
tutorial that does the study again.
"""

import re
from html import escape

from docutils import nodes
from docutils.parsers.rst import directives
from example_cards import small_copy
from sphinx.util.docutils import SphinxDirective

# As many names as a reader needs to know the paper.
SHOWN = 4


class publication(nodes.General, nodes.Element):  # noqa: N801
    """One paper, with its picture and its buttons."""


def split_authors(text):
    """Give ["Kouadio, K. L.", ...] and True if others follow."""
    text, others = re.subn(r",?\s*et al\.$", "", text.strip())
    parts = text.split(", ")
    if len(parts) % 2:
        raise ValueError("Write each author as 'Family, I. J.'.")
    pairs = zip(parts[::2], parts[1::2], strict=True)
    return [", ".join(pair) for pair in pairs], bool(others)


def names_of(authors, others):
    names = [
        " ".join(reversed(author.split(", "))) for author in authors
    ]
    if others or len(names) > SHOWN:
        return ", ".join(names[:SHOWN]) + " et al."
    return " and ".join(
        filter(None, [", ".join(names[:-1]), names[-1]])
    )


def key_of(authors, year, title):
    words = re.findall(r"[a-z0-9]+", title.lower())
    first = next(word for word in words if len(word) > 3)
    family = re.sub(r"\W", "", authors[0].split(", ")[0]).lower()
    return f"{family}{year}{first}"


def bibtex_of(node):
    fields = {
        "author": " and ".join(
            node["authors"] + ["others"] * node["others"]
        ),
        "title": "{" + node["title"] + "}",
        "journal": node["journal"].replace("&", r"\&"),
        "year": node["year"],
        "volume": node["volume"],
        "pages": node["pages"].replace("-", "--"),
        "doi": node["doi"],
    }
    lines = [f"  {k} = {{{v}}}," for k, v in fields.items() if v]
    return "\n".join([f"@article{{{node['key']},", *lines, "}"])


class Publication(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True
    has_content = True
    option_spec = {
        "doi": directives.unchanged_required,
        "authors": directives.unchanged_required,
        "year": directives.positive_int,
        "journal": directives.unchanged_required,
        "volume": directives.unchanged,
        "pages": directives.unchanged,
        "picture": directives.path,
        "alt": directives.unchanged_required,
        "icon": directives.unchanged_required,
        "study": directives.unchanged_required,
    }

    def run(self):
        self.assert_has_content()
        options = self.options
        for name in ("doi", "authors", "year", "journal"):
            if not options.get(name):
                raise self.error(f"A publication needs :{name}:.")
        if ("picture" in options) == ("icon" in options):
            raise self.error("Give either :picture: or :icon:.")
        if ("picture" in options) != ("alt" in options):
            raise self.error("A :picture: needs its :alt:.")
        try:
            authors, others = split_authors(options["authors"])
        except ValueError as error:
            raise self.error(str(error)) from None
        title = " ".join(self.arguments[0].split())
        year = options["year"]
        node = publication(
            title=title,
            authors=authors,
            others=others,
            year=str(year),
            doi=options["doi"],
            journal=options["journal"],
            volume=options.get("volume", ""),
            pages=options.get("pages", ""),
            icon=options.get("icon", ""),
            alt=options.get("alt", ""),
            key=key_of(authors, year, title),
        )
        if "picture" in options:
            node["picture"], path = self.env.relfn2path(
                options["picture"]
            )
            self.env.note_dependency(path)
        self.set_source_info(node)
        self.state.nested_parse(
            self.content, self.content_offset, node
        )
        links = nodes.paragraph(classes=["wx-publication-links"])
        links += nodes.reference(
            "",
            "Read the paper",
            refuri=f"https://doi.org/{node['doi']}",
        )
        if "study" in options:
            study, messages = self.parse_inline(
                f":ref:`Do this study <{options['study']}>`"
            )
            links += study + messages
        node += links
        return [node]


def visit_html(self, node):
    say, value = self.encode, self.attval
    if "picture" in node:
        name, size = small_copy(self.builder, node["picture"])
        width, height = size
        cover = (
            f'<img src="{self.builder.imgpath}/{name}" loading="lazy" '
            f'alt="{value(node["alt"])}" width="{width}" '
            f'height="{height}">'
        )
    else:
        icon = value(node["icon"])
        cover = f'<i class="fa-solid {icon}" aria-hidden="true"></i>'
    place = f"<em>{say(node['journal'])}</em>"
    place += f" <b>{say(node['volume'])}</b>" if node["volume"] else ""
    place += f", {say(node['pages'])}" if node["pages"] else ""
    self.body.append(
        f'<article class="wx-publication" id="{node["key"]}">'
        f'<div class="wx-publication-cover">{cover}</div>'
        '<div class="wx-publication-text">'
        f'<p class="wx-publication-when"><span>{node["year"]}</span> '
        f"{place}</p>"
        f'<p class="wx-publication-title">'
        f'<a href="https://doi.org/{value(node["doi"])}">'
        f"{say(node['title'])}</a></p>"
        '<p class="wx-publication-who">'
        f"{say(names_of(node['authors'], node['others']))}</p>"
    )


def depart_html(self, node):
    bibtex = escape(bibtex_of(node)).replace("\n", "&#10;")
    self.body.append(
        f'<button type="button" data-copy="{bibtex}" hidden>'
        "Copy BibTeX</button></div></article>"
    )


def visit_plain(self, node):
    """Other builders show the sentences and the links only."""


def setup(app):
    plain = (visit_plain, visit_plain)
    app.add_node(
        publication,
        html=(visit_html, depart_html),
        latex=plain,
        text=plain,
        man=plain,
        texinfo=plain,
    )
    app.add_directive("publication", Publication)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
