.. _app-lines:

ERT, IP, SIP and SSIP lines
===========================

A line of electrodes gives a section of the ground. SBC looks at the files, and offers only the
methods that they allow. The steps are those of the :ref:`first inversion <app-first-line>`; this
page explains what changes from one method to the other.

.. list-table::
   :header-rows: 1
   :widths: 14 46 40

   * - Method
     - What to open
     - What you get
   * - ERT
     - A Res2dinv ``.dat``, a ``.WDA``, or a table of electrodes
     - The resistivity
   * - IP
     - The same files with a chargeability
     - The resistivity and one polarization
   * - SIP
     - The Res2dinv files of the line, one for each frequency, selected together
     - The phase at each frequency
   * - SSIP
     - All the ``.SRS`` recordings of the line, or their folder
     - The phase of the ground, without the coupling between the cables

Settings to try first
---------------------

Most lines need only these three. :ref:`app-settings` explains all of them.

- **Limits of the zones**: *Smooth* for weathering, *Sharp* for a dyke or the top of the rock. The
  data often allow both, so compare them.
- **Error of the data**: 3% on good ground, 5% or more where the contacts are poor. If the section
  shows many small spots, increase it.
- **Flatness**: more than 1 for horizontal layers, less than 1 for fractures.

.. _app-topography:

Topography
----------

A hill or a valley that is forgotten draws false zones near the surface. Press **Topography**, then
open a table of distances and elevations, paste it from Excel, or write it.

.. figure:: /images/app/topography_window.png
   :alt: The table of the elevations, and the ground with its electrodes.
   :align: center
   :width: 85%
   :figclass: wx-window

   The ground of the SSIP example. The blue marks are the electrodes.

The table does not need one row for each electrode: SBC draws straight lines between the points.
Tick **Distances measured on the slope** if they come from a tape laid on the ground. Leave the
box empty for distances of a GPS or of a map.

The voltages that you measured do not change with the topography, but the apparent resistivities
do. So press **Invert** again after a change.

SSIP recordings
---------------

An SSIP survey sends a current with many frequencies at the same time. Select all the ``.SRS`` files
of the line, or drop their folder on the window. SBC compares the voltage with the current,
gives less weight to disturbed repeats, removes the coupling between the cables, and inverts the
resistivity, then the phase.

.. figure:: /images/app/ssip_line_on_a_hill.png
   :alt: Sections of the resistivity and of the phase under a hill.
   :align: center
   :width: 100%
   :figclass: wx-window

   The simulated line of the examples. The true zone is between 200 and 270 m, from 15 to 60 m deep.

Both sections find the zone at the right place along the line. They draw it with soft limits and
closer to the surface than it is, which is usual with a smooth inversion.

Click with the right button on a section to see the spectrum at that place.

.. figure:: /images/app/ssip_spectrum_of_a_block.png
   :alt: The phase of one block against the frequency.
   :align: center
   :width: 70%
   :figclass: wx-window

   The phase of a block in the polarized zone, at the four groups of frequencies.

The four values are almost equal. In this ground the polarization changes very little with the
frequency, so the phase alone does not give a relaxation time, and SBC does not draw one.

.. warning::

   The coupling grows with the distance between the electrodes. SBC removes most of it, but the
   deepest polarized zones stay the least sure. The page :ref:`guide-ssip-cables` shows the size
   of this effect.

Signs of the phase
------------------

In SBC a polarized ground has a negative phase, and the sections draw *minus phase*, so that a
strong polarization has a warm color. The files of Res2dinv have the opposite sign, and SBC
changes it when it reads them.

The chapters :ref:`guide-ert`, :ref:`guide-ip`, :ref:`guide-sip` and :ref:`guide-ssip` explain the
methods, with their equations and their limits.
