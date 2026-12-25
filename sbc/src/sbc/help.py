"""The texts behind each "?", and the pages of the help window."""

from __future__ import annotations

import platform

import watex as wx
from watex.api import cite, show_methods

from . import __version__
from .news import PAGE, details, read_news

#: A setting: its name, then what it does and when to change it.
SETTINGS: dict[str, tuple[str, str]] = {
    "array": (
        "Array",
        "How the four electrodes were placed. In a Schlumberger "
        "sounding, MN stays small and AB grows. In a Wenner sounding, "
        "the three distances between the electrodes are equal. A "
        "wrong array gives wrong thicknesses.",
    ),
    "line_array": (
        "Array",
        "SBC recognizes the array from the places of the electrodes: "
        "Wenner (alpha, beta or gamma), Schlumberger, gradient, "
        "dipole-dipole, pole-dipole or pole-pole. There is nothing "
        "to choose, and a line can have several arrays.",
    ),
    "position": (
        "Position on the line",
        "Distance of the sounding along the line (m). It is only used "
        "to draw a section between soundings.",
    ),
    "elevation": (
        "Elevation",
        "Height of the ground at the sounding (m). When all the "
        "soundings of a section have one, the layers are drawn at "
        "their true height.",
    ),
    "n_layers": (
        "Layers",
        "Number of layers to look for. Start with 3. Add one only if "
        "the calculated curve misses the points in the same way over "
        "several of them: with too many layers, their limits mean "
        "nothing.",
    ),
    "error": (
        "Error of the data",
        "Usual error of a resistivity, in percent of its value. With "
        "a small error, the result follows the data closely, also "
        "their noise. With a large one, it is simpler. 3 to 5% is "
        "usual in the field. If the repeats of your instrument differ "
        "by more, write that.",
    ),
    "station": (
        "Station",
        "The place that you want to study (m). Leave it empty and SBC "
        "looks for the best one.",
    ),
    "constraints": (
        "No drilling at",
        "Places where nobody can drill, with the reason, such as: "
        "120 waste site; 250 road. Separate them with a semicolon.",
    ),
    "buffer": (
        "Distance to keep",
        "Smallest distance between the drilling station and a place "
        "without drilling (m). By default, 3 times the length of the "
        "dipole.",
    ),
    "anomaly": (
        "Measure of the anomaly",
        "How the width and the magnitude of a low are measured. "
        "<i>Shoulders</i> goes from one side of the low to the other. "
        "<i>WATex 0.3</i> gives the numbers of the old version.",
    ),
    "show_ground": (
        "Column of the ground",
        "Draw what each layer can be, such as clay or fractured rock, "
        "beside the layers. The tab <i>Interpretation</i> has the "
        "same names, with their limits.",
    ),
    "show_all": (
        "All the anomalies and zones",
        "Number all the lows of the line, the most conductive first, "
        "and draw the level of each zone. Without it, the figure has "
        "only the station to drill.",
    ),
    "min_drop": (
        "Smallest drop",
        "How much the resistivity must fall from both sides to count "
        "as an anomaly. On a noisy line, ask for more than 20%.",
    ),
    "smooth": (
        "Line",
        "<i>Smooth curve</i> goes through all the stations. An "
        "average shows the trend of a noisy line, and can hide a "
        "narrow low. The points are always the measurements, and "
        "the station does not change.",
    ),
    "line_color": (
        "Color of the line",
        "The color of the line and its points.",
    ),
    "line_style": (
        "Style of the line",
        "<i>Points only</i> removes the line.",
    ),
    "method": (
        "Method",
        "What to find in the ground. <b>ERT</b>: the resistivity. "
        "<b>IP</b>: the resistivity and one polarization. "
        "<b>SIP</b>: the polarization at each frequency. "
        "<b>SSIP</b>: the same, from the recordings of a "
        "spread-spectrum current, with the coupling between the "
        "cables removed. SBC only offers what your data allow.",
    ),
    "style": (
        "Limits of the zones",
        "<i>Smooth</i> for gradual changes, such as weathering. "
        "<i>Sharp</i> for clear limits, such as a dyke or the top of "
        "the rock. The data often allow both, so compare them.",
    ),
    "phase_error": (
        "Error of the phase",
        "Smallest error of a phase (mrad). The errors found in the "
        "data are added to it. Increase it if the polarization shows "
        "small spots near the surface.",
    ),
    "flatness": (
        "Flatness",
        "1 treats both directions in the same way. More than 1 "
        "favors horizontal layers, less than 1 vertical structures, "
        "such as fractures.",
    ),
    "depth": (
        "Depth",
        "Bottom of the section (m). By default, 1.5 times the depth "
        "of the deepest measurement. A larger number does not make "
        "the data see deeper.",
    ),
    "max_iter": (
        "Iterations",
        "Largest number of steps. The calculation stops before if "
        "the section does not change any more. Increase it if a "
        "message says that it still changed.",
    ),
    "robust": (
        "Less weight to doubtful data",
        "A measurement that does not agree with the others counts "
        "less. Keep it on for field data. The column "
        "<i>Weight</i> of the table shows which ones.",
    ),
    "speed": (
        "Detail of the blocks",
        "The section is made of blocks. <i>Fast</i> has one block "
        "between two electrodes: use it to look at a line for the "
        "first time, or for a very long line. <i>Fine</i> has four: "
        "a small shallow body has a better shape, but the "
        "calculation is longer. The data do not see more with it.",
    ),
    "block_width": (
        "Width of the blocks",
        "As a part of the distance between two electrodes. 0.5 is "
        "usual, 1 is faster and 0.25 is finer.",
    ),
    "first_row": (
        "First row",
        "Thickness of the first row of blocks, as a part of the "
        "distance between two electrodes.",
    ),
    "row_growth": (
        "Growth of the rows",
        "Each row is this many times thicker than the one above, "
        "because the data see less detail with depth.",
    ),
    "rows": (
        "Depths of the rows",
        "Depths of the limits between the rows (m), such as "
        "<i>1 2.5 5 9 15</i>. Leave it empty for the usual ones. "
        "Write them to compare with an old section.",
    ),
    "cells": (
        "Cells between electrodes",
        "How finely the current is calculated. 4 is usual. 2 is about "
        "two times faster, and less exact.",
    ),
    "terrain": (
        "Rows under a hill",
        "The calculation always uses the true ground surface. This "
        "tells how the deep rows go: parallel to the surface, "
        "horizontal as the top of the rock often is, or parallel to "
        "the general slope. The difference is usually small.",
    ),
    "smoothing": (
        "Smoothing",
        "SBC finds the smoothing from the data. More than 1 gives a "
        "simpler section, less than 1 more details, but also more "
        "false zones.",
    ),
    "deep_smoothing": (
        "Smoothing with depth",
        "Each row is smoothed this many times more than the one "
        "above. Try 1.05 to 1.1 if false zones appear at the bottom.",
    ),
    "start": (
        "First resistivity",
        "The calculation starts from this uniform ground (ohm.m). Try "
        "two different values: the zones that change are not known.",
    ),
    "enough": (
        "Stop at this RMS",
        "Stop when the difference is below this value (%). Leave it "
        "empty, and SBC stops when the section does not change any "
        "more.",
    ),
    "bounds": (
        "Limits of the resistivity",
        "Lowest and highest resistivity of the section (ohm.m), such "
        "as <i>10 5000</i>. Use what you know of the rocks.",
    ),
    "ip_smoothing": (
        "Smoothing of the IP",
        "As the smoothing, for the polarization alone. Try 0.3 if "
        "an ore body looks too weak. Small spots are only noise.",
    ),
    "ip_bounds": (
        "Limits of the IP",
        "Lowest and highest polarization of the section (mV/V, or "
        "mrad without the minus sign), such as <i>0 100</i>.",
    ),
    "ip_style": (
        "Style of the IP",
        "<i>Sharp limits</i> suits an ore body or a lens of clay, "
        "also when the resistivity changes slowly.",
    ),
    "zones": (
        "Known zones",
        "Parts of the ground whose resistivity you know, for instance "
        "from a borehole. The section stays near this value, within "
        "the error, and the rest follows it. Tick <i>Sharp</i> if the "
        "zone ends at its limits. <i>IP</i> can stay empty. It is the "
        "chargeability (mV/V) or the phase (mrad, without the minus "
        "sign), for instance from core samples. A click with the "
        "right button on the section writes one at this place.",
    ),
    "rock": (
        "Rock found in boreholes",
        "Write the distance of each borehole on the line, and the "
        "depth where it entered the rock. SBC then lets the section "
        "change suddenly at this depth, up to the chosen distance on "
        "each side. Give the resistivity of the rock if you know it. "
        "The deepest measurements often can not tell if a depth is "
        "wrong: a good RMS is not a proof.",
    ),
    "borders": (
        "Borders",
        "Lines where the ground can change suddenly, such as a fault "
        "or the top of the rock. Write two points or more for each "
        "one, with the same number. Nothing is smoothed across them.",
    ),
    "fill": (
        "Colors",
        "<i>Smooth colors</i> is easier to read. <i>Blocks</i> shows "
        "the exact result of the calculation, and its true detail.",
    ),
    "dots": (
        "Small white points",
        "Mark the center of each block, and the place of each "
        "measurement in the measured and calculated sections.",
    ),
    "whole": (
        "All the blocks",
        "Also draw the sides and the bottom, that have no "
        "measurement. What they show is mostly guessed.",
    ),
    "veil": (
        "Pale where the data see little",
        "The colors become pale where the measurements hardly see "
        "the ground. Do not interpret these zones.",
    ),
    "top_only": (
        "Distances at the top only",
        "With a topography, the distances are on the ground and also "
        "under the section. This removes the axis under it, and the "
        "colors move up. It stays if the electrodes have names.",
    ),
    "small_ticks": (
        "Small ticks on the elevations",
        "Ticks without values between the elevations, or the depths. "
        "They help you to read the height of a limit.",
    ),
    "drilled": (
        "Boreholes down to the rock",
        "Draw the boreholes that you wrote in <i>Rock found in "
        "boreholes</i>, from the ground to the rock.",
    ),
    "step": (
        "Iteration to show",
        "The resistivity after each step of the calculation. A zone "
        "that only appears in the last steps can come from the noise.",
    ),
    "errors": (
        "Errors of the measurements",
        "The difference between each measurement and what the section "
        "gives. Measurements far from all the others are often bad "
        "contacts. Leave them out, then invert again, but not more "
        "than a few percent. <i>Keep neighbors that agree</i> does "
        "not touch several neighbors that are all too high, or all "
        "too low: a true body of the ground often makes them.",
    ),
    "b": (
        "Electrode B",
        "Position of the second current electrode on the line (m). "
        "Leave it empty when it is very far, as in a pole-dipole "
        "survey. The position written in the files is often a "
        "default value, so SBC does not use it.",
    ),
    "n_bands": (
        "Groups of frequencies",
        "The recordings hold many frequencies. They are averaged in "
        "this many groups before the inversion. More groups show more "
        "detail of the spectrum, with more noise.",
    ),
    "remove_coupling": (
        "Remove the coupling of the cables",
        "Long cables add a phase that grows with the frequency and "
        "looks like a polarization. SBC finds it from the change of "
        "the amplitude, and removes it. Turn it off to see its size.",
    ),
    "topography": (
        "Topography",
        "Elevation of the ground along the line. The calculation "
        "follows it: a hill or a valley that is forgotten draws false "
        "zones near the surface. You need a table with a distance "
        "and an elevation (m). It does not need one row for each "
        "electrode: SBC draws straight lines between the points.",
    ),
    "along_ground": (
        "Distances measured on the slope",
        "Tick this box if the distances come from a tape laid on the "
        "ground. SBC changes them into horizontal ones, also those "
        "of the electrodes. Leave it empty for distances of a GPS, a "
        "total station or a map.",
    ),
    "views": (
        "Sections to show",
        "<b>Measured</b> and <b>calculated</b> must look the same. "
        "If they do not, the section does not explain the data. "
        "<b>What the measurements see</b> tells which zones are only "
        "guessed: do not interpret those with a low value.",
    ),
    "frequency": (
        "Frequency",
        "The frequency of the phases that are drawn. <i>All</i> draws "
        "their middle value, which has less noise.",
    ),
    "stations": (
        "Names of the electrodes",
        "Write the number of the electrodes on the ground surface.",
    ),
    "quantity": (
        "Quantity to show",
        "The measurement that colors the map. A zone that conducts "
        "well and polarizes a little can be a fracture with water. "
        "One that conducts well and polarizes a lot is more often "
        "clay.",
    ),
    "west": (
        "Longitudes west of Greenwich",
        "Tick this box if the table gives the longitudes of a place "
        "in the west, such as Ivory Coast, without the letter W or a "
        "minus. Otherwise the map is reversed.",
    ),
    "fence_shown": (
        "Figure",
        "<b>Sections at their places</b> stand as a fence. "
        "<b>Sections on one page</b> compares them. "
        "<b>Maps at some depths</b> cut all the lines at the same "
        "depth. The colors between two lines are calculated, not "
        "measured. <b>Surface, sections and volume</b> puts the "
        "ground with its hills over the sections, and the volume "
        "under them. Give the elevation in the table of the places "
        "to see the hills. After <i>Invert in 3D</i>, it shows that "
        "inversion. <b>Block of the ground</b> shows one inversion of "
        "all the lines: press <i>Invert in 3D</i> first.",
    ),
    "fence_cut": (
        "Open corner",
        "Take out the front corner of the block, to see inside. After "
        "you turn the block, the corner in front of you is open.",
    ),
    "fence_volume": (
        "Invert in 3D",
        "Finds one ground that explains all the lines together. Use "
        "it for lines close to each other: not more than about 4 "
        "times the distance between the electrodes. It needs the true "
        "places of the lines. 13 lines of 53 electrodes take about 5 "
        "minutes. Lines that you hide are left out. If all are "
        "IP lines, the volume has the polarization too: choose it in "
        "<b>Property</b>.",
    ),
    "fence_places": (
        "Places of the lines",
        "The coordinates of points on each line (m), from the first "
        "electrode to the last one. Two are enough for a straight "
        "line. Write them in the table, or read a table with the "
        "columns <i>line</i>, <i>easting</i> and <i>northing</i>, or "
        "the points of a GPS that start with the name of the line.",
    ),
    "fence_quantity": (
        "Quantity to show",
        "The resistivity, or the polarization if all the lines have "
        "it.",
    ),
    "fence_lines": (
        "Lines to show",
        "Untick a line to hide it. <b>Up</b> and <b>Down</b>, or the "
        "mouse, change the order of the sections on one page.",
    ),
    "fence_columns": (
        "Arrangement",
        "Six lines give six rows, three rows of two or two rows of "
        "three. <i>Automatic</i> shows all the lines without a scroll "
        "bar if the window is large enough. Double-click a section to "
        "open its line.",
    ),
    "fence_legend": (
        "Legend",
        "Under each section, or only one at the bottom. With one, the "
        "sections are closer to each other and larger. <i>Colors of "
        "each line</i> always needs a legend under each one.",
    ),
    "fence_own_colors": (
        "Colors of each line",
        "Usually a color has the same meaning on all the lines. With "
        "the tick, the colors of each line come from its own values: "
        "do not compare two lines then.",
    ),
    "fence_same_scale": (
        "Same distances and heights",
        "100 m, or 10 m of depth, look the same on all the lines, and "
        "a short line stays short. Without the tick, each line takes "
        "all the width.",
    ),
    "fence_depths": (
        "Depths of the maps",
        "Depths under the ground (m), such as <i>5 10 20</i>. Leave "
        "it empty for five usual ones.",
    ),
    "fence_height": (
        "Heights",
        "How many times the heights are larger than the distances. "
        "Leave it empty, and SBC chooses and writes it on the "
        "figure.",
    ),
    "fence_apart": (
        "Distance between sections",
        "<b>True distance</b> keeps the lines where they are. "
        "<b>Automatic</b> chooses the heights and the distance, so "
        "that no section hides the next one. <b>Chosen below</b> uses "
        "your distance. If the drawn distance is not the true one, "
        "the figure says it. This is for parallel lines.",
    ),
    "fence_spacing": (
        "Distance to draw",
        "Distance between two sections in the figure (m), when you "
        "choose it above. Lines 20 m apart can be drawn 100 m apart.",
    ),
    "fence_align": (
        "Alignment",
        "Keep the lines at their places, or put their starts, middles "
        "or ends side by side to compare them.",
    ),
    "fence_bottom": (
        "Down to",
        "Draw the sections to this depth only (m). Leave it empty for "
        "all the depth.",
    ),
    "fence_frame": (
        "Ruler or box",
        "A ruler of the heights, a box with the easting, the northing "
        "and a scale bar, or nothing. If the lines are moved, the box "
        "has distances in place of coordinates.",
    ),
    "fence_hills": (
        "Topography",
        "Without the tick, all the lines start at 0 and the heights "
        "are depths.",
    ),
    "fence_distances": (
        "Distances on the lines",
        "Write the distance from the first electrode along each line.",
    ),
    "fence_boreholes": (
        "Boreholes",
        "A table with one row for each layer: <i>name</i>, "
        "<i>easting</i>, <i>northing</i>, <i>top</i>, <i>bottom</i> "
        "and <i>rock</i>. They show if the colors agree with the "
        "rocks.",
    ),
    "polarized_over": (
        "Polarized over",
        "Least polarization of a target, for the section <i>Kinds of "
        "ground, for ore</i>. Leave it empty for twice the middle "
        "value of the section. When boreholes met the ore, change it "
        "until the kinds agree with them.",
    ),
    "conductive_under": (
        "Conductive under",
        "Highest resistivity of a conductor (ohm.m), for the same "
        "section. Leave it empty for a quarter of the middle value.",
    ),
    "madf_place": (
        "Show",
        "MADF gives each place a score, from 0 (usual ground) to 1 "
        "(unusual ground), from three detectors. Show it under the "
        "resistivity to compare them, or alone. For other sections "
        "with it, use the ticks of <i>Sections to show</i>. It needs "
        "the result of <i>Invert</i>.",
    ),
    "madf_target": (
        "Look for",
        "What is unusual for you. A leak, clay or water in a fracture "
        "has a <i>low</i> resistivity, and a hollow or a dry rock a "
        "<i>high</i> one. With both, a strong low can hide a weaker "
        "high.",
    ),
    "madf_share": (
        "Unusual part",
        "Part of the section that each detector takes as unusual. 10% "
        "is a good start. Use less if the red points are everywhere, "
        "and more for a large body.",
    ),
    "madf_over": (
        "Anomaly over",
        "Score above which a place is an anomaly, between 0 and 1. "
        "Leave it empty for the score that agrees best with the three "
        "detectors. A higher score keeps the strongest places only.",
    ),
    "madf_smooth": (
        "Smoothing",
        "How smooth the colors are. 0 shows the score of each block. "
        "The anomalies do not change.",
    ),
    "madf_colors": (
        "Colors",
        "Colors of the scores. The first ones keep the usual ground "
        "gray, so only the unusual one is seen.",
    ),
    "madf_points": (
        "Red points",
        "Put a red point on each block that is an anomaly.",
    ),
    "madf_contours": (
        "Lines of equal score",
        "Draw a thin line at each 0.1, and a thick one around the "
        "anomalies.",
    ),
    "least_ip": (
        "Chargeability over",
        "Least chargeability of a body (mV/V). Begin with about three "
        "times the middle of the block. A lower limit gives a larger "
        "volume, so try several.",
    ),
    "most_ip": (
        "Chargeability under",
        "Highest chargeability of a body (mV/V), for example to find "
        "an aquifer without clay.",
    ),
    "least_resistivity": (
        "Resistivity over",
        "Least resistivity of a body (ohm.m). It leaves out graphite "
        "and clay when the ore is not conductive.",
    ),
    "most_resistivity": (
        "Resistivity under",
        "Highest resistivity of a body (ohm.m), for a massive ore, a "
        "clay or an aquifer.",
    ),
    "density": (
        "Density",
        "Tonnes in one cubic metre of the rock, 2.6 to 2.8 for most "
        "rocks and 3 to 4.5 with many sulfides. Leave it empty for "
        "volumes only.",
    ),
    "dip": (
        "Dip of the boreholes",
        "Angle between a borehole and the horizontal. 90 degrees is "
        "vertical. An inclined borehole crosses a steep vein better.",
    ),
    "fence_bodies": (
        "Find the bodies",
        "Joins the cells of the block that are inside of the limits. "
        "The tab <i>Interpretation</i> has the volume, the tonnage "
        "and one borehole for each body. A body that the measurements "
        "do not reach can be false, so it gets no borehole.",
    ),
    "layers": (
        "Table of the layers",
        "Click on a number to change it. The curve follows. The 95% "
        "intervals come from the inversion. They disappear when you "
        "change a layer by hand, because they are not true any more.",
    ),
}

#: Settings of each part of the page "Settings".
PARTS = {
    "Soundings": (
        *("array", "position", "elevation", "n_layers", "error"),
        "layers",
    ),
    "Profiles": (
        *("station", "constraints", "buffer", "anomaly"),
        *("show_all", "min_drop"),
        *("smooth", "line_color", "line_style"),
    ),
    "Maps": ("quantity", "west"),
    "Lines of electrodes": (
        *("line_array", "method", "style", "error"),
        *("phase_error", "flatness"),
        *("depth", "max_iter", "robust", "speed", "views"),
        *("frequency", "step", "stations", "fill", "dots", "whole"),
        *("veil", "top_only", "small_ticks", "drilled", "errors"),
    ),
    "MADF, unusual ground": (
        *("madf_place", "madf_target", "madf_share", "madf_over"),
        *("madf_smooth", "madf_colors", "madf_points"),
        "madf_contours",
    ),
    "Kinds of ground, for ore": (
        *("polarized_over", "conductive_under"),
    ),
    "Bodies to drill": (
        *("least_ip", "most_ip", "least_resistivity"),
        *("most_resistivity", "density", "dip", "fence_bodies"),
    ),
    "Blocks, known zones and limits": (
        *("block_width", "first_row", "row_growth", "rows", "cells"),
        *("terrain", "smoothing", "deep_smoothing", "start"),
        *(
            "enough",
            "bounds",
            "ip_smoothing",
            "ip_bounds",
            "ip_style",
            "rock",
            "zones",
            "borders",
        ),
    ),
    "Sections on one page": (
        *("fence_columns", "fence_lines", "fence_quantity"),
        *("fence_legend", "fence_same_scale", "fence_own_colors"),
    ),
    "Lines in 3D": (
        *("fence_shown", "fence_quantity", "fence_places"),
        *("fence_boreholes", "fence_depths", "fence_height"),
        *("fence_cut", "fence_lines", "fence_volume"),
        *("fence_apart", "fence_spacing", "fence_align"),
        *("fence_bottom", "fence_frame", "fence_hills"),
        "fence_distances",
    ),
    "Recordings (SSIP)": ("b", "n_bands", "remove_coupling"),
    "Topography": ("topography", "along_ground"),
}

_START = """
<h2>First steps</h2>
<ol>
<li><b>Open your data</b> with File &gt; Open data, or drop the files
on the window. File &gt; Examples has data to try.</li>
<li><b>Check the measurements</b> in the table. Untick <i>Use</i> to
leave a bad one out.</li>
<li><b>Press Invert</b> (F5). The settings are on the right, and each
<b>?</b> explains one of them. Stop works at the next step.</li>
<li><b>Follow a long calculation</b> in the tab <i>Messages</i>:
the bar, each iteration, the time, and the curve of the misfit. The
misfit is compared with the error of the data, so about 1 is as good
as the data allow.</li>
<li><b>Look at the measured and at the calculated values.</b> They
must agree before you interpret the ground.</li>
<li><b>Save</b> the project, the figure, or the results as a
table.</li>
</ol>
<p><b>More room for the figure.</b> The double arrows at the edges of
the window fold the project (Ctrl+1), the settings (Ctrl+2) and the
data (Ctrl+3). <i>Figure alone</i> (F11) folds them all. The other
symbols on a panel separate it from the window, for example to put it
on a second screen, or close it.</p>
"""

_VES = """
<h2>Soundings (VES)</h2>
<p>A sounding gives the layers under one point. The curve is on the
left and the layers are on the right.</p>
<ul>
<li>Drag a vertical side of the layers to change a resistivity, and a
horizontal one to change a depth.</li>
<li>Click with the right button to split or delete a layer. The table
does the same. Undo goes back.</li>
<li><b>Equivalent</b> shows other layers that explain the sounding
almost as well. If they are very different, the sounding alone can
not choose: use a borehole.</li>
<li><b>Section</b> puts several soundings side by side. Give them a
position, and an elevation if the ground is not flat.</li>
<li>The tab <b>Interpretation</b>, under the figure, says what each
layer can be, how deep the rock is and how well the cover protects the
water.</li>
<li><b>View > Grid of the soundings</b> changes the paper of the curve,
and <b>View > Axes of soundings and profiles</b> the
color of its axes. <b>View > Shape of the soundings</b> makes the curve
more or less steep, without a change of the results.</li>
<li>AB/2 starts at the power of ten of the first measurement, such as
1 m or 10 m. A thinner first layer is in the panel of the layers.</li>
</ul>
"""

_ERP = """
<h2>Profiles (ERP)</h2>
<p>A profile compares stations along a line, with a fixed distance
between the electrodes. SBC finds the lows of the resistivity, and
proposes a station to drill. A low can be a fracture with water, and
also clay. Check it with a sounding or a line.</p>
<p>The tab <b>Interpretation</b>, under the figure, ranks all the
anomalies and finds where the ground changes. Tick <i>All the
anomalies and zones</i> to draw them.</p>
<p><b>Look of the line</b> draws a smooth curve, with your own color
and style. The station is always found from the measurements.</p>
"""

_MAP = """
<h2>Maps</h2>
<p>A map shows all the lines of a zone together. The current
electrodes stay far away, and the others move on parallel lines
(rectangle gradient array).</p>
<ul>
<li>Choose the resistivity or the chargeability in the settings.</li>
<li>Look for a long conductive zone that crosses several lines. A
single low value is often a bad contact.</li>
<li><b>Make a profile of each line</b> to choose a station, then check
it with a sounding or a line of electrodes.</li>
</ul>
<p>The colors between the lines are only drawn: nothing was measured
there.</p>
<p>A table of boreholes gives a map of their flow, depth or water
level.</p>
"""

_ERT = """
<h2>ERT and IP</h2>
<p>A line of electrodes gives a section of the ground. IP adds the
polarization, which helps to separate clay from water: both have a low
resistivity, but clay polarizes more.</p>
<ul>
<li><b>RMS</b>: difference between the measured and the calculated
values. Below 5% is good. Above 15%, look at the view of the
misfit: a bad electrode makes a diagonal of bad points.</li>
<li><b>What the measurements see</b>: the ends and the bottom of a
section are the least known.</li>
<li>The calculation supposes that the ground does not change across
the line.</li>
</ul>
<h3>To go further</h3>
<ul>
<li><b>Line &gt; Blocks, known zones and limits</b> (F9) shows the
blocks before the calculation. Write there what a borehole found, or
the line of a fault. Save these settings to use them again.</li>
<li><b>Line &gt; Errors of the measurements</b> shows how far each one
is from the section, and leaves out the worst ones.</li>
<li><b>Line &gt; RMS after each iteration</b> tells if the calculation
had finished.</li>
<li>Under <i>Look of the sections</i>, show the blocks, small white
points, or make pale what the data hardly see.</li>
</ul>
"""

_FENCE = """
<h2>Lines in 3D</h2>
<p>Several ERT or IP lines stand together at their places. You see at
once if a zone goes on from one line to the next.</p>
<ol>
<li>Invert each line, or all of them with F6.</li>
<li>Press <b>3D</b>. The lines are side by side until you give their
places.</li>
<li>Write the coordinates in the table, or press <i>Read the places of
the lines</i>.</li>
<li><b>Drag the figure to turn it.</b> The wheel makes it larger. The
bar at the bottom reads the value under the mouse.</li>
<li>Save it with File &gt; Save the figure. As a <b>web page</b>
(.html), anyone can turn it in a browser, without SBC.</li>
</ol>
<ul>
<li>Where two lines cross, their colors must agree. If they do not,
check the coordinates and the measurements first.</li>
<li>Each line is inverted alone, in two dimensions. A body beside a
line can appear under it.</li>
</ul>
<h3>Sections on one page</h3>
<p>Press <b>Compare</b>. The sections have the same colors and the same
distances, so you can follow a layer from one line to the next. It does
not need the places of the lines. In the settings, choose the lines,
their order, and one, two or three sections in each row. Double-click a
section to open its line.</p>
<h3>Block of the ground, inverted in 3D</h3>
<p>For lines close to each other, press <b>Invert in 3D</b> (F5). One
calculation uses all the measurements, and the figure becomes a block
with an open corner. The lines must not be more than about 4 times the
distance between the electrodes apart. File &gt; Export writes the
block for ParaView (.vtk) or as a table.</p>
<h3>Bodies and boreholes</h3>
<p>After <b>Invert in 3D</b>, write in <b>Bodies to drill</b> what you
look for: a chargeability over 25 mV/V, for example. Press <b>Find the
bodies</b>. The figure shows them with a borehole through each one, and
the tab <b>Interpretation</b> has their volume and the places to drill.
File &gt; Export writes the boreholes as a table.</p>
"""

_SIP = """
<h2>SIP and SSIP</h2>
<p><b>SIP</b> measures the phase at several frequencies. Select
together the Res2dinv files of the line, one for each frequency, or
open a table with a column <i>frequency</i>.</p>
<p><b>SSIP</b> measures them all at once, with a current that has many
frequencies. Select all the <i>.SRS</i> files of the line, or drop
their folder on the window. SBC does these steps:</p>
<ol>
<li>it compares the voltage with the current at each frequency, for
each repeat of the signal. A repeat with a disturbance counts
less;</li>
<li>it separates the polarization of the ground from the coupling
between the cables. The coupling grows with the frequency, and
changes the amplitude much less;</li>
<li>it leaves out the measurements with more noise than signal;</li>
<li>it finds the resistivity, then the phase of each block.</li>
</ol>
<p>In SBC, a polarized ground has a <b>negative</b> phase, and the
sections draw <i>minus phase</i>. The files of Res2dinv have the
opposite sign, and SBC changes it.</p>
<p>Click with the right button on a section to see the spectrum at
that place. On a measured section of SSIP, the same click shows the
signal of the nearest measurement, with and without the coupling.</p>
<p><b>Take care.</b> A relaxation time needs a wide band, usually more
than two decades. When the data do not give it, SBC does not draw it.
Phases measured far from the current have the most coupling, so the
deepest polarized zones are the least sure.</p>
"""

_PROCESSING = """
<h2>Process the data</h2>
<p>The inversion is the last step. A bad reading becomes a false body
in the ground, so correct the data first.</p>
<ol>
<li>Open a sounding, a profile or a line, and press <b>Process</b>
(F7).</li>
<li>Choose a step on the left. The figure shows what it would do,
before you apply it. A cross is a rejected measurement.</li>
<li>Press <b>Apply</b>. The table under the figure has all the
steps.</li>
<li>Press <b>Statistics</b> to see the quality, before and after.</li>
<li>Close the window, and invert.</li>
</ol>
<p><b>With the mouse.</b> Press <i>Reject with the mouse</i>, then
click a point or draw a rectangle.</p>
<p><b>In the table</b> of the main window, change a value, or take the
tick away. For many rows, select them and press <i>Do not use the
selected rows</i>.</p>
<p><b>Nothing is lost.</b> Every change is a step that Undo takes
back, also after you save the project and open it another day. The
file of the field never changes.</p>
<p><b>Other lines.</b> <i>Do the same on the others</i> repeats the
steps on all the items of the same kind. <i>Save the steps</i> keeps
them for another project.</p>
<p><b>Take care.</b> Do not reject a measurement only because it looks
strange: two or three neighbours that agree are often a real body.</p>
"""

_TOPOGRAPHY = """
<h2>Topography</h2>
<p>Open a line, then press <b>Topography</b> in the toolbar or in the
settings. You can:</p>
<ul>
<li>open a table (CSV, text or Excel) and choose its columns;</li>
<li>write the points, or paste them from Excel with Ctrl+V;</li>
<li>see the ground and the electrodes before you accept.</li>
</ul>
<p>The section then follows the ground, and the inversion too. The
voltages that you measured do not change, but the apparent
resistivities do, so the line must be inverted again.</p>
<p>A Res2dinv file can hold its own topography. SBC uses it until you
give another one.</p>
<p>For soundings, write the elevation of each one. The section between
soundings uses them.</p>
"""

_FILES = """
<h2>Files</h2>
<table cellpadding="4">
<tr><td><b>Soundings</b></td><td>CSV, text or Excel with AB/2,
resistivity, and MN/2 if you have it; WinSev .ws3</td></tr>
<tr><td><b>Profiles</b></td><td>CSV, text or Excel with the station
and the resistivity</td></tr>
<tr><td><b>Maps</b></td><td>CSV, text or Excel with the line, the
station, and the resistivity or the voltage and the current</td></tr>
<tr><td><b>Geosoft</b></td><td>databases (.gdb) of Oasis montaj, and
.xyz: a map if there are three lines or more</td></tr>
<tr><td><b>Boreholes</b></td><td>CSV, text or Excel with the name and
the coordinates, also in degrees, minutes and seconds</td></tr>
<tr><td><b>ERT, IP</b></td><td>Res2dinv .dat, .WDA, or a table with
the positions A, B, M, N and a resistance or a resistivity</td></tr>
<tr><td><b>SIP</b></td><td>several Res2dinv .dat with a phase, or a
table with a column <i>frequency</i></td></tr>
<tr><td><b>SSIP</b></td><td>.SRS recordings</td></tr>
<tr><td><b>Topography</b></td><td>CSV, text or Excel with a distance
and an elevation, or the points of a Garmin GPS (.txt)</td></tr>
</table>
<p>SBC also opens the files of a <b>Syscal</b> (.bin), and the texts
that Prosys exports. The electrodes say if it is a sounding, a profile
or an ERT line. Select three gradient lines or more together, and they
make a map.</p>
<p>If SBC does not know the columns, it asks for them.</p>
<p>With <i>File &gt; Export results</i>, a map goes to <b>Geosoft</b>
(.xyz, .grd) or <b>ArcGIS</b> (.shp, .asc). Choose the coordinate
system there. The drawings of these programs (.map, .mxd) do not open:
SBC names the databases that they show.</p>
<h3>Projects</h3>
<p>A project (.sbc) keeps the data, the settings, the layers and the
sections. It does not need your field files any more. SBC never
changes a field file.</p>
<p>While you work, SBC keeps a copy of the project every two minutes.
If it closes by accident, it offers this copy at the next start.</p>
"""

PAGES = {
    "start": "First steps",
    "sounding": "Soundings (VES)",
    "profile": "Profiles (ERP)",
    "map": "Maps",
    "line": "ERT and IP",
    "spectral": "SIP and SSIP",
    "fence": "Lines in 3D",
    "processing": "Process the data",
    "topography": "Topography",
    "settings": "All the settings",
    "files": "Files and projects",
    "methods": "Methods and references",
    "news": "What is new",
    "about": "About SBC",
}
_WRITTEN = {
    "start": _START,
    "sounding": _VES,
    "profile": _ERP,
    "map": _MAP,
    "line": _ERT,
    "spectral": _SIP,
    "fence": _FENCE,
    "processing": _PROCESSING,
    "topography": _TOPOGRAPHY,
    "files": _FILES,
}
_USED = {
    "ves.inversion": "Soundings (VES)",
    "erp.anomaly": "Profiles (ERP)",
    "ert.inversion": "ERT",
    "ert.volume": "Lines in 3D",
    "ip.inversion": "IP",
    "sip.inversion": "SIP",
    "ssip.inversion": "SSIP",
}


def setting(name: str) -> str:
    """Return the text of one "?"."""
    title, text = SETTINGS[name]
    return f"<p><b>{title}</b></p><p>{text}</p>"


def page(name: str) -> str:
    """Return a page of the help window."""
    if name == "settings":
        return _settings()
    if name == "methods":
        return _methods()
    if name == "news":
        return _news()
    if name == "about":
        return _about()
    return _WRITTEN[name]


def _news() -> str:
    from PySide6.QtGui import QTextDocument

    parts = ["## What is new"]
    for version, text in read_news().items():
        link = f"[Details in the documentation]({details(version)})"
        parts.append(f"### SBC {version}\n\n{text}\n\n{link}")
    parts.append(f"[Versions before these]({PAGE})")
    document = QTextDocument()
    document.setMarkdown("\n\n".join(parts))
    return document.toHtml()


def _settings() -> str:
    parts = ["<h2>All the settings</h2>"]
    for title, names in PARTS.items():
        parts.append(f"<h3>{title}</h3>")
        parts += [
            f"<p><b>{SETTINGS[n][0]}.</b> {SETTINGS[n][1]}</p>"
            for n in names
        ]
    return "".join(parts)


def _methods() -> str:
    # A method is known once its class was asked for.
    for name in ("VerticalSounding", "ResistivityProfiling", "SSIP"):
        getattr(wx, name)
    table = show_methods().set_index("name")
    parts = [
        "<h2>Methods and references</h2>"
        "<p>SBC calculates nothing alone: each number comes from "
        "watex. <i>Experimental</i> means that the method still "
        "needs more comparisons with independent values.</p>"
    ]
    for name, title in _USED.items():
        row = table.loc[name]
        text = (
            f"<h3>{title}</h3><p>{row['summary']} ({row['status']})."
        )
        if row["assumptions"]:
            text += f" {row['assumptions']}"
        parts.append(f"{text}</p>")
        if row["doi"]:
            parts.append(f"<p><i>{_linked(cite(name))}</i></p>")
    parts.append(
        "<h3>To cite watex</h3>"
        f"<p><i>{_linked(cite())}</i></p>"
        "<p>The layout follows programs that geophysicists know: "
        "IX1D, IPI2Win and RES2DINV. SBC has no code of them.</p>"
    )
    return "".join(parts)


def _linked(text: str) -> str:
    words, _, doi = text.rpartition(" ")
    return f'{words} <a href="{doi}">{doi}</a>'


def versions() -> dict[str, str]:
    """Return the versions, to join to a question or a problem."""
    import matplotlib
    import numpy
    import pandas
    import PySide6
    import scipy

    return {
        "SBC": __version__,
        "watex": wx.__version__,
        "Python": platform.python_version(),
        "Qt (PySide6)": PySide6.__version__,
        "NumPy": numpy.__version__,
        "SciPy": scipy.__version__,
        "pandas": pandas.__version__,
        "Matplotlib": matplotlib.__version__,
        "System": platform.platform(),
    }


def _about() -> str:
    rows = "".join(
        f"<tr><td>{name}</td><td>{value}</td></tr>"
        for name, value in versions().items()
    )
    site = "https://github.com/earthai-tech/watex"
    return (
        f"<h2>SBC {__version__}</h2>"
        "<p><b>SBC, Geophysical Imaging</b></p>"
        "<p>A desktop application for resistivity and induced "
        "polarization surveys: soundings, profiles, ERT, IP, SIP and "
        "SSIP, with topography. watex does the calculations.</p>"
        "<p>Author: Laurent Kouadio (earthai-tech)<br>"
        "License: 30 days free, then a key from the author (Help > "
        "License)<br>"
        f'Code and new versions: <a href="{site}">{site}</a><br>'
        f'Questions and problems: <a href="{site}/issues">'
        f"{site}/issues</a></p>"
        "<h3>In memory of Professor Sombo Boko Célestin</h3>"
        "<p>SBC carries the initials of Professor <b>Sombo Boko "
        "Célestin</b>, an eminent professor of geophysics in Côte "
        "d'Ivoire, who died on 5 October 2026.</p>"
        "<p>At the Université Félix Houphouët-Boigny, in Abidjan, he "
        "founded and directed the Laboratory of Applied Geophysics. "
        "He trained generations of Ivorian geophysicists, and the "
        "author of SBC is one of them.</p>"
        "<p>His laboratory, part of the LGRME since 2022, and his "
        "students carry on his work. This software is dedicated to "
        "him, with respect and gratitude.</p>"
        f"<h3>Versions</h3><table cellpadding='3'>{rows}</table>"
        "<h3>What SBC can not promise</h3><p>Several grounds can "
        "explain the same measurements. Compare a result with the "
        "geology and with boreholes before you drill.</p>"
    )
