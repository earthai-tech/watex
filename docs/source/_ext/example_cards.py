"""The ``example-cards`` directive: pages shown by their pictures.

Each entry becomes a card. Its pictures are the figures of the page
and of the pages below it, so they are never listed by hand: a new
figure in the page is in the card at the next build.

    .. example-cards::
       :family: Resistivity
       :columns: 3

       ERT: resistivity section </user_guide/resistivity/ert>
          A section of the ground, with its topography.

The reader moves the pictures sideways inside the card. A picture
opens the page at its figure, and the title opens the page. A button
at the top of the page keeps only the cards of one family. The cards
use small copies, because one page can show two hundred figures.
"""

import re
import zlib
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import directives
from PIL import Image
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)

# Of the small copies, in pixels: twice that of a card on the page.
WIDTH = 860

_ENTRY = re.compile(r"(?:(?P<title>.+?)\s*<)?(?P<page>[^<>]+)>?$")
_SENTENCE = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")


class example_cards(nodes.General, nodes.Element):  # noqa: N801
    """The grid of cards."""


class example_card(nodes.General, nodes.Element):  # noqa: N801
    """One page: its pictures, then its title and its text."""


class example_picture(nodes.image):  # noqa: N801
    """A figure of the page, with the address of its place."""


class ExampleCards(SphinxDirective):
    has_content = True
    option_spec = {
        "family": directives.unchanged_required,
        "columns": lambda text: directives.choice(text, ("2", "3")),
        "pictures": directives.positive_int,
    }

    def run(self):
        self.assert_has_content()
        parsed = nodes.Element()
        self.state.nested_parse(
            self.content, self.content_offset, parsed
        )
        grid = example_cards(
            columns=self.options.get("columns", "3"),
            family=self.options.get("family", "Others"),
        )
        self.set_source_info(grid)
        for item in parsed.findall(nodes.definition_list_item):
            term, text = item.children[0], item.children[-1]
            entry = _ENTRY.match(term.astext())
            _, page = self.env.relfn2path(entry["page"] + ".rst")
            page = self.env.path2doc(page)
            if page not in self.env.found_docs:
                raise self.error(f"There is no page {entry['page']}.")
            card = example_card(
                page=page,
                title=entry["title"],
                most=self.options.get("pictures", 8),
            )
            card += text.children
            grid += card
        if not grid.children:
            raise self.error("Write each page, and its text below it.")
        return [grid]


def pages_below(env, page):
    """Give the page and those of its tables of contents, in order."""
    found = [page]
    for child in env.toctree_includes.get(page, []):
        found += [
            name
            for name in pages_below(env, child)
            if name not in found
        ]
    return found


def pictures_of(env, page):
    """Give the figures of one page, without the numbered icons."""
    pictures = []
    for figure in env.get_doctree(page).findall(nodes.figure):
        image = next(figure.findall(nodes.image), None)
        if image is None or "*" not in image.get("candidates", {}):
            continue
        caption = next(figure.findall(nodes.caption), None)
        words = caption.astext() if caption else image.get("alt", "")
        words = " ".join(words.split())
        picture = example_picture(
            uri=image["uri"],
            candidates=dict(image["candidates"]),
            alt=image.get("alt", ""),
            caption=_SENTENCE.split(words)[0],
            page=page,
            anchor=figure["ids"][0] if figure["ids"] else "",
        )
        pictures.append(picture)
    return pictures


def choose(groups, most):
    """Take the first picture of each page, then the second ones."""
    places = [
        (turn, i)
        for i, group in enumerate(groups)
        for turn in range(len(group))
    ]
    kept = sorted(sorted(places)[:most], key=lambda place: place[::-1])
    return [groups[i][turn] for turn, i in kept]


def small_copy(builder, uri):
    """Write a small picture, and give its name and its size."""
    source = Path(builder.srcdir, uri)
    content = zlib.crc32(source.read_bytes())
    name = f"cards/{source.stem}-{content:08x}.webp"
    path = Path(builder.outdir, builder.imagedir, name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as opened:
            figure = opened.convert("RGBA")
        figure.thumbnail((WIDTH, WIDTH), Image.Resampling.LANCZOS)
        page = Image.new("RGBA", figure.size, "white")
        page.alpha_composite(figure)
        page.convert("RGB").save(path, quality=82)
    with Image.open(path) as copy:
        return name, copy.size


def fill_cards(app, doctree, docname):
    env = app.env
    for card in doctree.findall(example_card):
        pages = pages_below(env, card["page"])
        groups = [pictures_of(env, page) for page in pages]
        pictures = choose(groups, card["most"])
        if not pictures:
            logger.warning(
                "No figure for the card of %s",
                card["page"],
                location=card.parent,
            )
        card["title"] = (
            card["title"] or env.titles[card["page"]].astext()
        )
        card["pages"] = len(pages)
        card[:0] = pictures


def pages_with_cards(app, env):
    """Write these pages again when a figure changes elsewhere."""
    return sorted(getattr(env, "example_cards_pages", ()))


def note_page(app, doctree):
    if next(doctree.findall(example_cards), None):
        env = app.env
        if not hasattr(env, "example_cards_pages"):
            env.example_cards_pages = set()
        env.example_cards_pages.add(env.docname)


def forget_page(app, env, docname):
    getattr(env, "example_cards_pages", set()).discard(docname)


def merge_pages(app, env, docnames, other):
    env.example_cards_pages = getattr(
        env, "example_cards_pages", set()
    ) | getattr(other, "example_cards_pages", set())


def visit_cards(self, node):
    self.body.append(
        f'<div class="wx-examples" data-columns="{node["columns"]}" '
        f'data-family="{self.attval(node["family"])}">'
    )


def depart_cards(self, node):
    self.body.append("</div>")


def visit_card(self, node):
    pictures = [
        child
        for child in node.children
        if isinstance(child, example_picture)
    ]
    address = self.builder.get_relative_uri(
        self.docnames[0], node["page"]
    )
    title = self.encode(node["title"])
    self.body.append(
        '<article class="wx-example"><div class="wx-reel">'
        '<div class="wx-reel-track" role="group" tabindex="0" '
        f'aria-label="{self.attval("Pictures: " + node["title"])}">'
    )
    for picture in pictures:
        picture.walkabout(self)
    text = [child for child in node.children if child not in pictures]
    self.body.append(
        '</div></div><div class="wx-example-text">'
        f'<p class="wx-example-title"><a href="{address}">{title}'
        "</a></p>"
    )
    for child in text:
        child.walkabout(self)
    self.body.append("</div></article>")
    raise nodes.SkipNode


def visit_picture(self, node):
    page = self.builder.get_relative_uri(
        self.docnames[0], node["page"]
    )
    name, (width, height) = small_copy(self.builder, node["uri"])
    source = f"{self.builder.imgpath}/{name}"
    self.body.append(
        f'<a href="{page}#{node["anchor"]}" tabindex="-1">'
        f'<img src="{source}" alt="{self.attval(node["alt"])}" '
        f'width="{width}" height="{height}" loading="lazy">'
        f"<span>{self.encode(node['caption'])}</span></a>"
    )
    raise nodes.SkipNode


def ignore(self, node):
    """Other builders show the texts, without the pictures."""


def skip(self, node):
    raise nodes.SkipNode


def setup(app):
    others = ("latex", "text", "man", "texinfo")
    app.add_node(
        example_cards,
        html=(visit_cards, depart_cards),
        **{name: (ignore, ignore) for name in others},
    )
    app.add_node(
        example_card,
        html=(visit_card, None),
        **{name: (ignore, ignore) for name in others},
    )
    app.add_node(
        example_picture,
        html=(visit_picture, None),
        **{name: (skip, None) for name in others},
    )
    app.add_directive("example-cards", ExampleCards)
    app.connect("doctree-read", note_page)
    app.connect("env-purge-doc", forget_page)
    app.connect("env-merge-info", merge_pages)
    app.connect("env-updated", pages_with_cards)
    app.connect("doctree-resolved", fill_cards)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
