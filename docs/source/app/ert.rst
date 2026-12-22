.. _app-ert:

ERT and IP lines
================

A profile gives a place, and a sounding a depth. A line of many electrodes gives both, as a section
of the ground. If the instrument also measured the chargeability, IP helps to separate clay from
water.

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

Most lines need only these three. :ref:`app-settings` explains all of them.

- **Limits of the zones**: *Smooth* for weathering, *Sharp* for a dyke or the top of the rock.
- **Error of the data**: 3% on good ground, 5% or more where the contacts are poor. If the section
  shows many small spots, increase it.
- **Flatness**: more than 1 for horizontal layers, less than 1 for fractures.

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
   * - Measured and calculated polarization
     - Compare them too
   * - Polarization of the ground
     - Find clay and minerals
   * - Normalized polarization
     - Remove from the polarization the effect of the resistivity
   * - Misfit of the resistivity, or of the polarization
     - Find the bad measurements
   * - What the measurements see
     - Know which zones are only guessed

Is the section right?
---------------------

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

SBC supposes that the ground does not change across the line. A structure beside the line can
appear under it. The chapters :ref:`guide-ert` and :ref:`guide-ip` explain the methods, and
:ref:`app-topography` how to add a hill.
