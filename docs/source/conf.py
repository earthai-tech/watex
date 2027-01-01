"""Sphinx configuration of the WATex documentation.

Build it with::

    pip install -e ".[docs]"
    sphinx-build -W docs/source docs/_build/html
"""

import os
import sys

import matplotlib

import watex

matplotlib.use("Agg")
sys.path.insert(0, os.path.abspath("_ext"))

project = "WATex"
author = "Laurent Kouadio"
copyright = "2022-2026, earthai-tech"
release = watex.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_copybutton",
    "sphinx_design",
    "api_search",
    "cli_options",
    "code_dropdown",
    "example_cards",
    "fresh_images",
    "guide_outline",
    "guide_search",
    "method_table",
    "paper",
    "publication",
    "question",
    "sbc_settings",
    "sbc_tools",
]
exclude_patterns = ["images/README.md"]
templates_path = ["_templates"]

# Equations and figures are numbered; equation labels start with eq-.
numfig = True
math_numfig = True
math_eqref_format = "Eq. {number}"

# Badges of the release notes: write |New| or |API Change|.
BADGES = {
    "good": ["Feature", "New"],
    "info": ["Enhancement", "Fix"],
    "care": ["API Change", "Deprecated"],
    "stop": ["Breaking", "Security"],
    "calm": ["Docs", "Build", "Tests"],
}
rst_epilog = "\n".join(
    f".. role:: badge-{kind}\n   :class: wx-badge wx-badge-{kind}\n\n"
    + "\n".join(
        f".. |{name}| replace:: :badge-{kind}:`{name}`"
        for name in names
    )
    + "\n"
    for kind, names in BADGES.items()
)
# The newest SBC that is published: change it after each tag sbc-v*.
SBC = "0.29.1"
rst_epilog += f"""
.. |sbc-file| replace:: ``SBC-{SBC}-setup.exe``
.. _Download SBC for Windows: https://github.com/earthai-tech\
/watex/releases/download/sbc-v{SBC}/SBC-{SBC}-setup.exe
.. |sbc-package| replace:: ``SBC-{SBC}-amd64.deb``
.. _Package for Ubuntu, Debian and Mint: https://github.com\
/earthai-tech/watex/releases/download/sbc-v{SBC}/SBC-{SBC}-amd64.deb
.. _Single file for Linux: https://github.com/earthai-tech\
/watex/releases/download/sbc-v{SBC}/SBC-x86_64.AppImage
"""

autosummary_generate = True
autodoc_default_options = {"member-order": "bysource"}
autodoc_typehints = "none"
numpydoc_show_class_members = False
viewcode_follow_imported_members = True

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}
if os.environ.get("WATEX_DOCS_OFFLINE"):
    intersphinx_mapping = {}

# The menu beside the logo, newest first. The switcher of the theme
# reads a file from the website, so it stays empty in a copy of the
# site on a computer. This one is written in the pages.
VERSIONS = [
    {
        "name": "2.3",
        "note": "On PyPI",
        "url": "https://pypi.org/project/watex/2.3.0/",
        "release": "2.3.0",
        "date": "2027-01-01",
    },
    {
        "name": "2.2",
        "note": "On PyPI",
        "url": "https://pypi.org/project/watex/2.2.0/",
        "release": "2.2.0",
        "date": "2026-12-27",
    },
    {
        "name": "2.1",
        "note": "On PyPI",
        "url": "https://pypi.org/project/watex/2.1.0/",
        "release": "2.1.0",
        "date": "2026-12-25",
    },
    {
        "name": "2.0",
        "note": "On PyPI",
        "url": "https://pypi.org/project/watex/2.0.0/",
        "release": "2.0.0",
        "date": "2026-12-23",
    },
    {
        "name": "0.3",
        "note": "No longer developed",
        "url": "https://watex.readthedocs.io/en/0.3.3/",
    },
]

# The last release. A banner tells it at the top of each page during
# 60 days, or until the reader closes it.
LATEST = next(item for item in VERSIONS if "release" in item)

# Read the Docs gives the address of the version it builds.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_theme = "pydata_sphinx_theme"
html_title = f"WATex {version}"
html_favicon = "_static/logo/watex-symbol.svg"
html_static_path = ["_static"]
html_css_files = ["css/watex.css", "css/watex-home.css"]
html_js_files = [("js/watex.js", {"defer": "defer"})]
# The visits of the public site, without cookies. Not those of a copy
# on a computer, nor of the preview of a pull request.
if (
    os.environ.get("READTHEDOCS") == "True"
    and os.environ.get("READTHEDOCS_VERSION_TYPE") != "external"
):
    html_js_files.append(
        (
            "https://gc.zgo.at/count.js",
            {
                "async": "async",
                "data-goatcounter": "https://watex.goatcounter.com/count",
            },
        )
    )
html_sidebars = {"index": [], "story": [], "faq": []}
html_show_sourcelink = False
html_context = {
    "default_mode": "light",
    "github_user": "earthai-tech",
    "github_repo": "watex",
    "github_version": "v2",
    "doc_path": "docs/source",
    "wx_version": version,
    "wx_versions": VERSIONS,
    "wx_latest": LATEST,
    "wx_bibtex": watex.cite(format="bibtex"),
}
html_theme_options = {
    "logo": {
        "image_light": "_static/logo/watex-symbol.svg",
        "image_dark": "_static/logo/watex-symbol.svg",
        "text": "WATex",
        "alt_text": "WATex home",
    },
    "navbar_start": ["navbar-logo", "version-menu"],
    "navbar_align": "content",
    "navbar_persistent": ["search-button"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "header_links_before_dropdown": 5,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/earthai-tech/watex",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "Report a problem",
            "url": "https://github.com/earthai-tech/watex/issues",
            "icon": "fa-solid fa-bug",
        },
        # The search needs no tag "watex", and also finds one.
        {
            "name": "Questions on Stack Overflow",
            "url": "https://stackoverflow.com/search?q=watex",
            "icon": "fa-brands fa-stack-overflow",
        },
        # This page always shows the last release.
        {
            "name": "WATex on PyPI",
            "url": "https://pypi.org/project/watex/",
            "icon": "fa-solid fa-cube",
        },
    ],
    "use_edit_page_button": True,
    "secondary_sidebar_items": [
        "page-toc",
        "edit-this-page",
    ],
    "show_toc_level": 2,
    "pygments_light_style": "a11y-high-contrast-light",
    "pygments_dark_style": "a11y-high-contrast-dark",
    "footer_start": ["copyright", "visits"],
    "footer_end": ["theme-version"],
    "search_bar_text": "Search the WATex docs...",
}


def set_right_sidebar(app, pagename, templatename, context, doctree):
    """Add the support card to the first page of each section.

    The pages of the API have no right sidebar, for the whole width.
    Patterns in ``secondary_sidebar_items`` cannot do it: "all" and
    "api" both match these pages, and the theme then warns.
    """
    if pagename.startswith(("api/", "_modules/")) or doctree is None:
        meta = dict(context.get("meta") or {})
        meta["html_theme.sidebar_secondary.remove"] = ""
        context["meta"] = meta
    elif pagename.endswith("/index"):
        context["theme_secondary_sidebar_items"] = [
            *context["theme_secondary_sidebar_items"],
            "support-card",
        ]


def announce(app, pagename, templatename, context, doctree):
    """Fill the banner of the theme with the last release.

    The option of the theme is one text for all the pages, and the
    link to the changelog is not the same from each folder.
    """
    if doctree is not None or pagename in ("search", "genindex"):
        context["theme_announcement"] = app.builder.templates.render(
            "new-version.html", context
        )


def draw_landscape(app, pagename, templatename, context, doctree):
    """Load the script of the landscape on the home page only."""
    if pagename == "index":
        app.add_js_file("js/watex-hero.js", defer="defer")


def move_examples(app, pagename, templatename, context, doctree):
    """Load the script of the cards on the pages that have them."""
    if "wx-examples" in context.get("body", ""):
        app.add_js_file("js/watex-examples.js", type="module")


def search_questions(app, pagename, templatename, context, doctree):
    """Load the script of the FAQ on its page only."""
    if pagename == "faq":
        app.add_js_file("js/watex-faq.js", type="module")


def setup(app):
    app.connect("html-page-context", draw_landscape)
    app.connect("html-page-context", search_questions)
    app.connect("html-page-context", move_examples)
    app.connect("html-page-context", announce)
    # Before the theme reads the same setting, at 500.
    app.connect("html-page-context", set_right_sidebar, priority=400)
