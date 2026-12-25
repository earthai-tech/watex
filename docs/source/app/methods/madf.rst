.. _app-madf:

Unusual ground, with MADF
=========================

A leak, a fracture with water or a hollow is a small part of a line that is not like the rest. MADF gives each block a score,
from 0 for the usual ground to 1 for the unusual one, and draws it as a section. :ref:`guide-madf` explains the method.

.. figure:: /images/app/madf_window.png
   :alt: SBC with the resistivity of a line on a hill, its MADF below, and the list of the unusual zones.
   :align: center
   :width: 100%
   :figclass: wx-window

   The resistivity above and the MADF below, on a simulated hill. The tab *Interpretation* has the list of the zones.

Show it
-------

#. Press **Invert** and check the section: the :ref:`misfit <app-ert>` first.
#. In the settings, go to **MADF, unusual ground** and choose **Show**:

   - *Under the resistivity*, to compare the two at the same distances.
   - *Alone*, for a large figure in a report.

#. In **Look for**, choose *Low resistivity* for a leak, clay or water, and *High resistivity* for a hollow or a dry rock.

The figure changes at once, without a new inversion. MADF also works for the resistivity of an IP, SIP or SSIP line. To put it with
other sections, such as the polarization, use the ticks of **Sections to show**.

Read it
-------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - In the figure
     - What it means
   * - Gray
     - Usual ground for its depth
   * - Yellow to red
     - The three detectors find it unusual
   * - Blue
     - A little unusual, but not an anomaly. In the figure above, the fracture at 170 m is one: a leak hides the weaker zones, so try a
       larger **Unusual part** or a lower **Anomaly over**
   * - Thick black line, red points
     - The anomalies: their score is over the limit

The tab :ref:`Interpretation <app-interpretation>` lists the zones, the strongest first. ``File > Export results`` in **Excel** writes them in the
sheet *Unusual zones*.

.. warning::

   An anomaly is not yet a leak or an aquifer. Dig or drill to know. A zone with very few blocks can come from the noise, and a small body
   under 15 m can be missed: see :ref:`guide-madf-real`.

Change it
---------

.. figure:: /images/app/madf_looks.png
   :alt: The same MADF with the usual colors, with the jet colors, and without smoothing.
   :align: center
   :width: 100%
   :figclass: wx-window

   The same scores: the usual colors, then *Jet* without the points, then a smoothing of 0.

.. sbc-settings:: MADF, unusual ground

The other options of the sections work here too: *Distances at the top only*, *Small ticks on the elevations* and *Names of the electrodes*.
