.. _app-settings:

Settings panel
==============

What does each setting change, and when should you move it? The panel on the right holds the
settings of the open item. This page explains all of them, with the texts of the **?** in the
application.

.. figure:: /images/app/settings_of_a_line.png
   :alt: The settings of a line, from the topography to the sections to show.
   :align: center
   :width: 48%
   :figclass: wx-window

   The settings of a line.

From top to bottom, a line has its topography, the settings of the inversion, the button **Invert**, the
sections to show, and their look. A line with a polarization also has the limits of its
:ref:`kinds of ground <app-ip>`. A sounding has the :ref:`table of its layers
<app-layers>` at the bottom, and a profile the numbers of its station.

How it works
------------

- The usual values are good for a first inversion. Change one setting at a time, and compare.
- A setting of the inversion does nothing before you press **Invert** again. The array and
  *Sections to show* and *Look of the sections* change the figure at once.
- An empty box means the automatic value, which is written in gray.
- Write a decimal with a point or a comma. If a value is not possible, SBC says so and puts the last
  one back.
- The settings are saved in the project, separately for each item.

Which one to change
-------------------

Do not try them all. Start from what you see:

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - What you see
     - What to change
   * - The curve of a sounding misses several points in the same way
     - One more *Layer*
   * - The thickness of a layer is uncertain by more than a factor 2
     - One *Layer* less
   * - Many small spots near the surface of a line
     - A larger *Error of the data*, or the topography
   * - The section is too simple, and the RMS is far above the error of the data
     - Look at the misfit first. Then a smaller *Error of the data*
   * - The section goes to values that no rock of the place has
     - *Limits of the resistivity*, in :ref:`app-line-settings`
   * - A borehole gives the depth of the rock
     - A *Known zone*, in the same window
   * - You expect a strong rock under a weathered layer
     - *Kind of section*: *Detailed*. :ref:`app-compare-kinds` tests it on your line
   * - You expect layers, or fractures
     - *Flatness* above 1, or below 1. :ref:`app-ert` shows the difference
   * - A clay or an ore looks too weak on the section of the polarization
     - *Smoothing of the IP*, in the same window. :ref:`app-ip` shows when
   * - The kinds of ground do not agree with the boreholes
     - *Polarized over* and *Conductive under*
   * - The volume of a body seems too large or too small
     - The limits of *Bodies to drill*, and *Limits of the zones*
   * - A message says that the section still changed
     - More *Iterations*

.. figure:: /images/app/settings_of_a_sounding.png
   :alt: The settings of a sounding, with its layers at the bottom.
   :align: center
   :width: 45%
   :figclass: wx-window

   The settings of a sounding.

Soundings
---------

.. sbc-settings:: Soundings

Profiles
--------

.. sbc-settings:: Profiles

Maps
----

.. sbc-settings:: Maps

ERT, IP, SIP and SSIP lines
---------------------------

.. sbc-settings:: Lines of electrodes

MADF, unusual ground
--------------------

Of a line after **Invert**. See :ref:`app-madf`.

.. sbc-settings:: MADF, unusual ground

Leachate, for a landfill
------------------------

Of a line after **Invert**. See :ref:`app-landfill`.

.. sbc-settings:: Leachate, for a landfill

Water content, for a landfill
-----------------------------

.. sbc-settings:: Water content, for a landfill

Kinds of ground, for ore
------------------------

Only for a line with a polarization. See :ref:`app-ip`.

.. sbc-settings:: Kinds of ground, for ore

Blocks, known zones and limits
------------------------------

These are in a window of their own: see :ref:`app-line-settings`.

.. sbc-settings:: Blocks, known zones and limits

Sections on one page
--------------------

.. sbc-settings:: Sections on one page

Lines in 3D
-----------

.. sbc-settings:: Lines in 3D

Bodies to drill
---------------

After **Invert in 3D**. See :ref:`app-bodies`.

.. sbc-settings:: Bodies to drill

SSIP recordings
---------------

.. sbc-settings:: Recordings (SSIP)

Topography
----------

.. sbc-settings:: Topography
