"""Close the long branches of the outline of a section.

A ``toctree`` with the class ``wx-outline`` lists every section of
every chapter. This extension puts the sections of a chapter in a
panel that opens with an arrow, without any JavaScript. On the first
page of the guide (``wx-outline-root``), the parts stay open. The idea
comes from the documentation of pyCSAMT.
"""

from bs4 import BeautifulSoup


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
