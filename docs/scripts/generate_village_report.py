"""The example report of the page "Preparing the report" of SBC.

SBC opens the files of the complete study, calculates them, and the
script puts its figures and its numbers in a Word document. It needs
SBC and python-docx::

    pip install -e . -e ./sbc python-docx
    python docs/scripts/generate_village_report.py
"""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from sbc.app import make_app, settle, wait
from sbc.contents import method_table, result_table
from sbc.window import MainWindow

from sbc import reading

DATA = Path(__file__).parents[1] / "source" / "app" / "data"
INK, BLUE = RGBColor(0x17, 0x22, 0x36), RGBColor(0x1B, 0x5A, 0xA8)


def calculate(folder):
    """Return the tables of SBC, and keep its figures."""
    window = MainWindow(remember=False)
    window.resize(1360, 860)
    window.show()

    def end(name=None):
        window.invert()
        wait(window)
        settle(500)
        if name:
            window.view.figure.savefig(folder / name, dpi=300)

    out = {}
    window.open_paths([str(DATA / "village_profile.csv")])
    end()
    out["first"] = result_table(window.item).iloc[0]
    window.item.constraints = "70 clay"
    window._show_item(window.item)
    end("profile.png")
    out["second"] = result_table(window.item).iloc[0]
    window.open_paths([str(DATA / "village_line.csv")])
    points = reading.read_ground(DATA / "village_topography.csv")
    window._move_line(ground=points)
    window.item.views = ["section", "ip"]
    end("line.png")
    out["line"] = result_table(window.item)
    out["method"] = method_table(window.item)
    window.project.changed = False
    window.close()
    return out


def zone(table, left, right, top, bottom=99):
    """Return the usual values of a part of the section."""
    part = table[
        table["in_figure"]
        & table["x"].between(left, right)
        & table["depth"].between(top, bottom)
    ]
    rho, ip = part[["resistivity", "chargeability"]].median()
    rho = round(rho, -1 if rho < 1000 else -2)
    return f"about {rho:.0f}", f"{ip:.0f}"


def shade(cell, color):
    fill = OxmlElement("w:shd")
    fill.set(qn("w:val"), "clear")
    fill.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(fill)


def write_table(document, rows, widths):
    table = document.add_table(len(rows), len(rows[0]))
    table.style = "Table Grid"
    table.autofit = False
    for column, width in zip(table.columns, widths, strict=True):
        column.width = Cm(width)
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            cell.width = Cm(widths[j])
            run = cell.paragraphs[0].add_run(str(text))
            run.font.size = Pt(9.5)
            cell.paragraphs[0].paragraph_format.space_after = Pt(2)
            if i == 0:
                run.bold = True
                shade(cell, "DCE8F7")
    # The titles come back if the table goes on the next page.
    head = OxmlElement("w:tblHeader")
    table.rows[0]._tr.get_or_add_trPr().append(head)
    document.add_paragraph().paragraph_format.space_after = Pt(2)


def write_figure(document, path, width, text):
    picture = document.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.keep_with_next = True
    picture.add_run().add_picture(str(path), width=Cm(width))
    caption = document.add_paragraph(text, style="Caption")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER


def write(found, folder, path):
    line, second = found["line"], found["second"]
    how = found["method"].set_index("what")["value"]
    clay = zone(line, 60, 85, 4, 12)
    water = zone(line, 150, 165, 14)
    rock = zone(line, 100, 135, 18)

    document = Document()
    page = document.sections[0]
    page.page_width, page.page_height = Cm(21), Cm(29.7)
    page.left_margin = page.right_margin = Cm(2.3)
    page.top_margin = page.bottom_margin = Cm(2.2)
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    for name, size in (("Title", 22), ("Heading 1", 14)):
        style = document.styles[name]
        style.font.name, style.font.size = "Calibri", Pt(size)
        style.font.color.rgb = INK if name == "Title" else BLUE
        fonts = style.element.rPr.rFonts
        for key in list(fonts.attrib):
            if "Theme" in key:
                del fonts.attrib[key]
    document.styles["Caption"].font.color.rgb = INK

    say = document.add_paragraph
    document.add_heading("Where to drill in the village", 0)
    note = say()
    note.add_run(
        "Example with simulated data, from the documentation of SBC. "
        "Replace the words in [brackets] and every number."
    ).italic = True
    say("Client: [name]\nSite: [village, district]\nDate: [date]")

    document.add_heading("1. Recommendation", 1)
    advice = say()
    advice.add_run(
        f"Drill at {second['station']:g} m on the line "
        "([easting], [northing])."
    ).bold = True
    advice.add_run(
        " It is the only place where the conductive ground goes down "
        "into the rock without looking like clay. Go deeper than "
        "25 m, which is as far as this survey sees, and decide the "
        "final depth from the cuttings. Do not drill at "
        f"{found['first']['station']:g} m: the resistivity is lower "
        "there, but it is clay."
    )
    say(
        "This survey does not measure the flow. Only a pumping test "
        "in the borehole will give it."
    )

    document.add_heading("2. What was measured", 1)
    write_table(
        document,
        [
            ("Survey", "Where", "How"),
            (
                "Resistivity profile",
                "14 stations, one every 10 m",
                "AB = 100 m, MN = 10 m",
            ),
            (
                "Resistivity and polarization line",
                f"{how['Electrodes']} electrodes, one every "
                f"{how['Electrode spacing (m)']:g} m",
                f"Dipole-dipole, {how['Measurements']} measurements "
                "used",
            ),
            (
                "Topography",
                "At each electrode",
                f"From {how['Topography (m)']} m",
            ),
        ],
        (5, 5.5, 5.9),
    )
    say("Instrument: [name]. Weather and ground: [dry, wet].")

    document.add_heading("3. How the section was calculated", 1)
    say(
        f"SBC {how['SBC']}, with watex {how['watex']}, found the "
        "resistivity and the polarization of the ground that explain "
        f"the measurements, with {how['Limits of the zones']} limits "
        f"and an error of the data of {how['Error of the data']}. "
        f"After {how['Iterations done']} iterations, the RMS is "
        f"{how['RMS (%)']}%: the section explains the "
        "measurements as well as their error allows."
    )

    document.add_heading("4. What the ground looks like", 1)
    write_figure(
        document,
        folder / "line.png",
        14.5,
        "Figure 1. Resistivity (above) and chargeability (below) of "
        "the ground. The distances are in meters along the line.",
    )
    write_table(
        document,
        [
            ("Zone", "ohm.m", "mV/V", "Interpretation"),
            ("60 to 85 m", *clay, "Clay: conductive and polarized"),
            (
                "150 to 165 m, below 14 m",
                *water,
                "Weathered or fractured rock, probably with water",
            ),
            ("100 to 135 m, below 18 m", *rock, "Solid rock"),
        ],
        (4.6, 2.4, 1.6, 7.8),
    )
    write_figure(
        document,
        folder / "profile.png",
        14,
        f"Figure 2. Profile. Without the clay at "
        f"{found['first']['station']:g} m, the best station is at "
        f"{second['station']:g} m.",
    )

    document.add_heading("5. What is sure, and what is not", 1)
    write_table(
        document,
        [
            ("Point", "Confidence", "Why"),
            (
                "Clay near 70 m",
                "Good",
                "The resistivity and the polarization agree",
            ),
            (
                "Conductive zone near 160 m",
                "Good",
                "The profile and the line show it, with smooth and "
                "with sharp limits",
            ),
            (
                "Water in this zone",
                "Probable",
                "The values fit fractured rock with water, but other "
                "grounds can have the same",
            ),
            (
                "Depth of the zone",
                "Not known",
                "It goes below 25 m, where the measurements stop",
            ),
            ("Flow", "Not known", "No electrical survey measures it"),
        ],
        (4.6, 2.6, 9.2),
    )

    document.add_heading("6. Files given with this report", 1)
    for text in (
        "The measurements: village_profile.csv, village_line.csv, "
        "village_topography.csv",
        "The project of SBC: [village.sbc]",
        "The results and the settings: [village_line.xlsx]",
    ):
        say(text, style="List Bullet")
    core = document.core_properties
    core.author, core.title = "", "Where to drill in the village"
    document.save(path)


def main():
    app = make_app()
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        found = calculate(folder)
        write(found, folder, DATA / "village_report.docx")
    app.quit()


if __name__ == "__main__":
    main()
