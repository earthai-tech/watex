.. _app-ert:

ERT lines
==========

A profile gives a place, and a sounding a depth. A line of many electrodes gives both, as a section
of the ground. If the instrument also measured the chargeability, read :ref:`app-ip` after this page.

The :ref:`first inversion <app-first-line>` shows the work from the file to the result. This page
explains the choices.

Method
------

SBC looks at the file and offers only what it allows.

.. list-table::
   :header-rows: 1
   :widths: 30 36 34

   * - Method
     - What the file needs
     - What you get
   * - Resistivity (ERT)
     - Resistances or resistivities
     - The resistivity
   * - Resistivity and IP
     - A chargeability or a phase too
     - The resistivity and the polarization

Settings to try first
---------------------

Begin with the :ref:`kind of section <app-section-kinds>`, a ready choice of these three settings. Then change one if you need. :ref:`app-settings` explains all of them, and :ref:`app-line-settings` shows how to choose
the blocks and to write what a borehole found.

- **Limits of the zones**: *Smooth* for weathering, *Blocky* for flat layers with clear limits, *Sharp* for a strong rock.
- **Error of the data**: 3% on good ground, 5% or more where the contacts are poor. If the section
  shows many small spots, increase it.
- **Flatness**: more than 1 for horizontal layers, less than 1 for fractures.

What they change
----------------

The first inversion compares :ref:`smooth and blocky limits <app-first-line>`. Here is the flatness, on the
same example:

.. figure:: /images/app/line_flatness.png
   :alt: The same line with a flatness of 0.25, 1 and 4.
   :align: center
   :width: 100%
   :figclass: wx-window

   Flatness 0.25, 1 and 4. The RMS is 3.1, 3.0 and 3.0%.

The true ground has a vertical fracture on the left and a flat pocket of clay on the right. A small
flatness draws the first one better, a large one the second. The RMS does not choose for you, so
use what you know of the geology, and trust what stays in all of them.

The *Error of the data* acts in the same way as a filter. With 1% instead of 3%, this section follows
the noise and the RMS goes down to 2.0%. With 10%, it is simpler, and the two zones become less
conductive: 73 and 66 ohm.m instead of 58 and 57.

.. _app-line-look:

Look of the sections
--------------------

These settings change the figure at once, and not the result:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Setting
     - What it does
   * - Colors: *Smooth colors* or *Blocks*
     - *Blocks* shows the exact values of the calculation, and its true detail
   * - Points on the section
     - Rows of points at round elevations or depths, at the measurements, or as in RES2DINV: :ref:`app-points`
   * - All the blocks
     - Also draws the sides and the bottom, where nothing was measured
   * - Pale where the data see little
     - Makes the least known zones pale
   * - Distances at the top only
     - With a topography, removes the axis of distances under the section, and moves the colors up
   * - Small ticks on the elevations
     - Adds ticks without values between the elevations, to read the height of a limit
   * - Boreholes down to the rock
     - Draws the boreholes that you gave in :ref:`Rock found in boreholes <app-rock>`

.. figure:: /images/app/line_looks.png
   :alt: The same section with smooth colors, with blocks and white points, and with all the blocks.
   :align: center
   :width: 100%
   :figclass: wx-window

   Smooth colors, then blocks with their points, then all the blocks with the least known ones pale.

In the third figure, the yellow zones at both ends have no measurement. A reader can take them for a real change
of the ground, so do not put this figure in a report.

Sections to show
----------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Section
     - Use it to
   * - Measured apparent resistivity
     - See the data, before any calculation
   * - Calculated apparent resistivity
     - Compare with the measured one
   * - Resistivity of the ground
     - Interpret
   * - MADF, unusual ground
     - Find a leak, a fracture or a hollow that is not like the rest of the line: :ref:`app-madf`
   * - Measured and calculated polarization
     - Compare them too
   * - Polarization of the ground
     - Find clay and minerals
   * - Normalized polarization
     - Remove from the polarization the effect of the resistivity
   * - Kinds of ground, for ore
     - See where the ground is polarized, conductive, or both: :ref:`guide-ip-ore-kinds`
   * - Metal factor
     - Look for conductive ore. It is high on every conductor, and low on resistive ore
   * - Misfit of the resistivity, or of the polarization
     - Find the bad measurements
   * - What the measurements see
     - Know which zones are only guessed

Check the section
-----------------

First, the measured and the calculated sections must look the same.

.. figure:: /images/app/ert_measured_and_calculated.png
   :alt: The measured and the calculated apparent resistivity of the same line.
   :align: center
   :width: 100%
   :figclass: wx-window

   Measured above, calculated below, with the same colors. The section explains all the large shapes.

Then look at what the measurements see.

.. figure:: /images/app/ert_what_the_data_see.png
   :alt: The section of the resistivity, above the coverage of the measurements.
   :align: center
   :width: 100%
   :figclass: wx-window

   The resistivity, and what the measurements see. The best seen block has the value 1.

The surface is seen best, and the coverage falls with the depth. Under 20 m it is about 100 times
smaller than at the surface: a zone there can exist, but its size and its value are not sure. The
two conductive zones are above, where the data are good.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - RMS
     - What to think of it
   * - Below 5%
     - Good
   * - 5 to 15%
     - Usual on difficult ground. Look at the misfit
   * - Above 15%
     - Look for a bad electrode, which makes a diagonal of bad points

:ref:`app-line-checks` shows the difference of each measurement, and leaves out the worst ones.

SBC supposes that the ground does not change across the line. A structure beside the line can
appear under it. The chapters :ref:`guide-ert` and :ref:`guide-ip` explain the methods, and
:ref:`app-topography` how to add a hill.
