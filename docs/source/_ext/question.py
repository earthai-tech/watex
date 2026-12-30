"""The ``question`` directive: a question of the FAQ and its answer.

    .. question:: Which RMS is good?
       :name: faq-rms
       :for: sbc
       :words: misfit erreur

       One that is close to the error of the measurements.

The answer opens on a click. ``words`` are those that a reader may
type and that the text does not hold, in English or in French.
``for`` is ``watex`` or ``sbc``, and is left out when the answer is
for both. ``name`` is the address of the question: never change it,
because people share it. ``watex-faq.js`` adds the search.
"""

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective

PROGRAMS = {"watex": "WATex", "sbc": "SBC"}


class question(nodes.General, nodes.Element):  # noqa: N801
    """The panel of one question."""


class question_title(nodes.TextElement):  # noqa: N801
    """The question, which stays in view."""


class Question(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True
    has_content = True
    option_spec = {
        "name": directives.unchanged_required,
        "for": lambda text: directives.choice(text, tuple(PROGRAMS)),
        "words": directives.unchanged_required,
    }

    def run(self):
        self.assert_has_content()
        if "name" not in self.options:
            raise self.error("Give the :name: of the question.")
        panel = question(
            program=self.options.get("for", ""),
            words=self.options.get("words", ""),
        )
        self.set_source_info(panel)
        self.add_name(panel)
        texts, messages = self.state.inline_text(
            self.arguments[0], self.lineno
        )
        panel += question_title(self.arguments[0], "", *texts)
        self.state.nested_parse(
            self.content, self.content_offset, panel
        )
        return [panel, *messages]


def visit_question(translator, node):
    program, words = node["program"], node["words"]
    translator.body.append(
        translator.starttag(
            node,
            "details",
            CLASS="wx-question",
            **{"data-for": program, "data-words": words},
        )
    )


def depart_question(translator, node):
    translator.body.append("</div></details>\n")


def visit_title(translator, node):
    translator.body.append("<summary><span>")


def depart_title(translator, node):
    program = PROGRAMS.get(node.parent["program"])
    badge = f'<b class="wx-program">{program}</b>' if program else ""
    translator.body.append(
        f'</span>{badge}</summary><div class="wx-answer">'
    )


def ignore(translator, node):
    """Other builders show the text without a panel."""


def setup(app):
    plain = (ignore, ignore)
    others = dict.fromkeys(("latex", "text", "man", "texinfo"), plain)
    app.add_node(
        question, html=(visit_question, depart_question), **others
    )
    app.add_node(
        question_title, html=(visit_title, depart_title), **others
    )
    app.add_directive("question", Question)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
