.. _app-section-kinds:

Kinds of sections, and points to read them
==========================================

The same measurements can give several sections. *Kind of section*, in the settings of a line, has four ready choices. Then
SBC can compare them on your own line, and draw rows of points that help you to read the best one.

Kinds of sections
-----------------

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - Kind of section
     - What it sets
     - Use it for
   * - Usual
     - *Smooth*, an error of 3%, flatness 1
     - Most lines
   * - Simple
     - *Smooth*, an error of 5%
     - A first view, or noisy data. A deep rock comes out too weak
   * - Clear flat layers
     - *Blocky, flat zones*, flatness 2
     - Horizontal layers. It is the nearest to the RES2DINV sections that we compared
   * - Detailed, strong rock at depth
     - *Sharp, strong contrasts*, *Find the error in the data*, flatness 2
     - Fresh rock under a weathered layer. It takes several times longer

A kind changes only these settings, and you can still change each one. The list then shows *Chosen by you*.

:ref:`guide-ert-res2dinv` shows three of them on five real lines, beside sections of RES2DINV.

**Find the error in the data** is for when you do not know the error. An error that is too large stops the calculation too early, and
the deep rock is the first thing lost. The sheet *Method* of the Excel export gives the error that SBC found.

.. _app-compare-kinds:

Compare them on your line
-------------------------

A small RMS does not prove that a section is right. ``Line > Compare kinds of sections`` does a harder test: it hides 12% of the
measurements, inverts the others, and looks how well the section predicts the hidden ones.

.. figure:: /images/app/compare_kinds_ask.png
   :alt: A small window with one box to tick for each kind of section.
   :align: center
   :width: 45%
   :figclass: wx-window

   Untick a kind to save time. Each one needs two inversions.

.. figure:: /images/app/compare_kinds.png
   :alt: A table with the absolute error and the hidden measurements of four kinds, above the section of the best one.
   :align: center
   :width: 100%
   :figclass: wx-window

   Simulated line: 8 m of laterite, a weathered layer down to 32 m, then granite. *Detailed* misses the hidden measurements by
   1.4%, and *Simple* by 3.4%.

1. The smallest number under *Hidden measurements* is the best. Its row is in bold.
2. Click the other rows. The colors have the same scale, so you see what changes from one section to the other.
3. Trust what is in all the good sections.
4. Press **Use this kind**, then **Invert**.

.. important::

   The test only says something about the ground that the measurements see. Two sections can predict the hidden measurements equally
   well, and still have a different rock at the bottom. A borehole decides: see :ref:`app-rock`.

For a line with IP, only the resistivity is compared.

.. _app-points:

Points on the section
---------------------

In *Look of the sections*, **Points on the section** draws rows of small points. Choose them by your question:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Points
     - What they tell you
   * - At round elevations
     - Is a layer flat or inclined? Each row is horizontal, at 250 or 260 m for example
   * - At round depths
     - How deep must I drill here? Each row follows the ground surface, and has its depth
   * - At the measurements
     - Did the line measure this part? Where the points are far apart, a limit is less sure
   * - As in RES2DINV
     - The deep rows are straight, but inclined as the line. Use them to compare with a RES2DINV section
   * - In each block
     - How the calculation cut the ground

.. figure:: /images/app/line_points.png
   :alt: The same section four times, with points at round elevations, at round depths, at the measurements, and as in RES2DINV.
   :align: center
   :width: 100%
   :figclass: wx-window

   Round elevations, round depths, measurements, then as in RES2DINV.

*Between rows* gives the distance between two rows, for the elevations and the depths. *Size* and *Color of the points* are
yours too. The points change the figure at once, and not the result.

Finer settings
--------------

``Line > Blocks, known zones and limits`` (F9) has three more settings, in the part *Calculation*:

- **Speed of the detail**: 2 or 3 is safer when the contrasts are very strong, and slower.
- **Strength of the sharp limits**: lower it, to 0.5 for example, if the section has steps that you do not believe.
- **Smallest sharp limit**: a change below this part stays smooth.

The last two are for *Sharp, strong contrasts* only.

.. note::

   An SBC before 0.43 does not open a project where a line uses the new kinds or points. It opens the others as before.
