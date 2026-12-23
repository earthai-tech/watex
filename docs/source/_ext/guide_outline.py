"""Close the long branches of the outline of a section.

A ``toctree`` with the class ``wx-outline`` lists every section of
every chapter, down to the third level. This extension puts the
sections of a chapter in a panel that opens with an arrow, without any
JavaScript. On the first page of the guide (``wx-outline-root``), the
parts stay open. The idea comes from the documentation of pyCSAMT.
"""

import re

from bs4 import BeautifulSoup

# "7.2.1. Title" is the last level that an outline shows.
_LAST_LEVEL = re.compile(r"\d+\.\d+\.\d+\.")


def stop_at_third_level(outline):
    """Remove the sections under a title such as 7.2.1.

    Pages stay, such as those of "Detailed guides", because the
    outline is the way to find them.
    """
    for entry in outline.find_all("li"):
        link = entry.find("a", recursive=False)
        below = entry.find("ul", recursive=False)
        if below is None or not _LAST_LEVEL.match(link.get_text()):
            continue
        for item in below.find_all("li", recursive=False):
            if "#" in item.find("a", recursive=False)["href"]:
                item.decompose()
        if below.find("li") is None:
            below.decompose()


def close_chapters(soup, chapters):
    """Move the sections of each chapter to a closed panel."""
    for chapter in chapters.find_all("li", recursive=False):
        sections = chapter.find("ul", recursive=False)
        link = chapter.find("a", recursive=False)
        # The link of a section has a fragment, not that of a page.
        if sections is not None or "#" not in link["href"]:
            chapter["class"] = [
                *chapter.get("class", []),
                "wx-chapter",
            ]
        if sections is None:
            continue
        title = link.get_text()
        summary = soup.new_tag(
            "summary", attrs={"aria-label": f"Sections of {title}"}
        )
        arrow = soup.new_tag(
            "i",
            attrs={
                "class": "fa-solid fa-chevron-down",
                "aria-hidden": "true",
            },
        )
        summary.append(arrow)
        # Chapters with the same name close each other.
        panel = soup.new_tag("details", attrs={"name": "wx-outline"})
        panel.append(summary)
        panel.append(sections.extract())
        chapter.append(panel)


def close_outlines(app, pagename, templatename, context, doctree):
    """Change the outlines of one page."""
    body = context.get("body")
    if not body or "wx-outline" not in body:
        return
    soup = BeautifulSoup(body, "html.parser")
    for outline in soup.select("div.wx-outline"):
        top = outline.find("ul", recursive=False)
        if top is None:
            continue
        stop_at_third_level(top)
        if "wx-outline-root" in outline["class"]:
            for part in top.find_all("li", recursive=False):
                chapters = part.find("ul", recursive=False)
                if chapters is not None:
                    close_chapters(soup, chapters)
        else:
            close_chapters(soup, top)
    context["body"] = str(soup)


def setup(app):
    app.connect("html-page-context", close_outlines)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
