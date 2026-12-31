.. _app-interpretation:

Interpretation tab
==================

A result is a list of numbers, and a report needs words. The tab ``Interpretation``, under the figure, says what the result of the open item can
mean. It changes with the item and with its settings.

.. figure:: /images/app/sounding_interpretation.png
   :alt: A sounding with its layers, the column of its ground and the tab Interpretation.
   :align: center
   :width: 100%
   :figclass: wx-window

   The tab under a sounding: the ground of each layer, then the notes.

.. list-table::
   :header-rows: 1
   :widths: 22 46 32

   * - Item
     - What the tab has
     - Settings that change it
   * - :ref:`Sounding <app-sounding>`
     - The ground of each layer, what else it can be, its prospect for water, and the depth of the rock
     - The layers
   * - :ref:`Profile <app-profile>`
     - All the anomalies with their rank, type and shape, and the zones of the line
     - *Smallest drop*
   * - :ref:`Line <app-madf>`, when its MADF is shown
     - The unusual zones with their place, depth, score and resistivity
     - *MADF, unusual ground*
   * - :ref:`Line <app-landfill>`, when its leachate or its water is shown
     - The zones of leachate with their area, what the wells say, and the water of the section with a low and a high end
     - *Leachate, for a landfill* and *Water content, for a landfill*
   * - :ref:`Map of lines <app-map-shapes>`, when it shows the shapes or the types
     - The shapes that continue from line to line, the part that chance can explain, and all the anomalies
     - *Show*
   * - :ref:`Lines in 3D <app-bodies>`, after **Find the bodies**
     - The bodies with their volume, tonnage, depth and measured part, then the boreholes to begin with
     - *Bodies to drill*
   * - :ref:`Ore <app-ore-grade>`, after **Estimate the ore**
     - The tonnes, the grade and the metal as ranges, the next boreholes, the test of each borehole, and the ore that they met
     - *Ore*
   * - :ref:`Quarry <app-quarry>`, after **Estimate the quarry**
     - The volume as a range, the ground to take away, the next boreholes with their coordinates, and those already drilled
     - *Quarry*
   * - :ref:`Monitoring <app-monitoring>`, after **Follow the changes**
     - The state of each zone, its difference and its usual range, and the alarms until now
     - *Monitoring*

Under the tables, the notes say what to check. Read them before you copy a number.

A line that shows none of these has no table here. Its interpretation is in its sections: *Kinds of ground, for ore* for the :ref:`IP <app-ip>`, and the
:ref:`median of a zone <app-report>` for a report.

Use it in a report
------------------

``File > Export results`` in **Excel** writes the same tables, each in its sheet: *Ground*, *Anomalies* and *Zones*, *Unusual zones*, *Bodies* and *Boreholes*, or *Volume* and *Boreholes to drill*. The
sheet *Notes* has the remarks.

.. note::

   The bodies are not saved in the project, but their limits are. After you open it again, press **Find the bodies**.
   If you change a limit, the tables disappear until you press the button again: they would not belong to this limit any more.
