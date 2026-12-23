"""Give a new address to each image that changes.

A browser keeps the images of a site. When a new one has the name of
an old one, a reader can see the old drawing in the new page. Here,
the address ends with a sum of the content, such as
``section.webp?v=1c291ca3``, as Sphinx does for the style sheets.
"""

import re
import zlib
from functools import lru_cache
from pathlib import Path

ADDRESS = re.compile(
    r'((?:src|href)=")((?:\.\./)*)(_images|_static)/'
    r'([^"?#]+\.(?:gif|jpg|png|svg|webp))(?=")'
)


@lru_cache(maxsize=None)
def sum_of(path):
    return f"{zlib.crc32(Path(path).read_bytes()):08x}"


def add_sums(app, pagename, templatename, context, doctree):
    body = context.get("body")
    if not body:
        return
    source = Path(app.srcdir)
    images = {
        name: source / path
        for path, name in app.builder.images.items()
    }

    def change(found):
        start, up, folder, name = found.groups()
        path = (
            images.get(name)
            if folder == "_images"
            else source / folder / name
        )
        if path is None or not path.is_file():
            return found[0]
        return f"{start}{up}{folder}/{name}?v={sum_of(path)}"

    context["body"] = ADDRESS.sub(change, body)


def setup(app):
    # After the other extensions have written in the page.
    app.connect("html-page-context", add_sums, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
