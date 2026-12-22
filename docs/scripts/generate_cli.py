"""Run the commands of the CLI pages, as a reader does.

Write what each command answers in the page, and keep its figures::

    python docs/scripts/generate_cli.py          # all the pages
    python docs/scripts/generate_cli.py erp ves  # these ones

Read the difference with git before you commit it.
"""

import contextlib
import io
import os
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

from watex.cli import main

SOURCE = Path(__file__).resolve().parents[1] / "source"
IMAGES = SOURCE / "images" / "cli"
BLOCK = re.compile(
    r"(?<=^\.\. code-block:: console\n\n)(?:   .*\n|\n(?=   ))+",
    flags=re.MULTILINE,
)


FILE = re.compile(
    r"^\.\. code-block:: text\n   :caption: (.*)\n\n"
    r"((?:   .*\n|\n(?=   ))+)",
    flags=re.MULTILINE,
)


def write_files(text, folder):
    """Write the files that a page shows, under their captions."""
    for name, lines in FILE.findall(text):
        content = "".join(
            f"{line[3:]}\n" for line in lines.splitlines()
        )
        path = Path(folder, name)
        path.write_text(content, encoding="utf8")


def answer(line):
    """Return what ``watex`` prints, with its messages."""
    out = io.StringIO()
    with (
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(out),
    ):
        main(shlex.split(line)[1:])
    return out.getvalue()


def update_page(page):
    """Run the examples of one page, all in the same folder."""

    def run_block(match):
        lines = []
        for line in match[0].splitlines():
            if line.startswith("   $ "):
                lines += [line.strip(), *answer(line[5:]).splitlines()]
        return "".join(f"   {x}".rstrip() + "\n" for x in lines)

    text = page.read_text(encoding="utf8")
    start = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        write_files(text, folder)
        text = BLOCK.sub(run_block, text)
        for figure in Path(folder).glob("*.png"):
            name = f"{page.stem}_{figure.name}"
            if name in text:
                IMAGES.mkdir(parents=True, exist_ok=True)
                shutil.copy(figure, IMAGES / name)
        os.chdir(start)
    page.write_text(text, encoding="utf8")


if __name__ == "__main__":
    for path in sorted((SOURCE / "cli").rglob("*.rst")):
        if len(sys.argv) < 2 or path.stem in sys.argv[1:]:
            print(path.name)
            update_page(path)
