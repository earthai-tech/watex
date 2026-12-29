.. _app-boreholes-and-parts:

Boreholes, long lines and the top of the rock
=============================================

.. _app-borehole-electrodes:

Electrodes in boreholes, or beside the line
-------------------------------------------

Open the file as any other line. SBC reads:

- the files of RES2DINV for boreholes, and for electrodes beside the line;
- a table with the depth of each electrode under the ground (m) in the columns ``a_depth``, ``b_depth``, ``m_depth`` and
  ``n_depth``. An empty depth is an electrode on the ground;
- a table with the distance of each electrode beside the line (m) in ``a_aside``, ``b_aside``, ``m_aside`` and ``n_aside``.

The settings then say how many electrodes are in boreholes, and how deep. The section uses their true places. To prepare the
measurements in the field, see :ref:`guide-ert-electrodes-in-boreholes` and :ref:`guide-ert-electrodes-beside` in WATex.

.. note::

   The inversion of several lines together in 3D does not take these electrodes. Invert each line alone.

.. _app-join-parts:

Join the parts of a line
------------------------

A long line is often measured in parts, with a few cables that move along it. One section of all the parts is better than one for
each. Open the parts, select them in the project, then use ``Line > Join the parts of a line``.

.. figure:: /images/app/join_parts.png
   :alt: A table with three parts, where each one starts, and their electrodes under it.
   :align: center
   :width: 90%
   :figclass: wx-window

   Three simulated parts. The last one was measured backwards.

1. Tick the parts. They must be on the same straight line.
2. Write where each part starts on the whole line.
3. Tick **Backwards** if a part was measured towards the start of the line.
4. Look at the electrodes, and at the text under them. Where two parts have the same measurement, it says how much they differ.
5. Press **Join**, then **Invert**. The parts stay in the project.

If the parts differ by more than a few percent, check the starts first. The ground can also have changed between two dates.

.. _app-top-of-rock:

Top of the rock
---------------

In the settings of a line, tick ``Draw it on the sections`` under **Top of the rock**. A black line shows where the resistivity
passes the limit, without a borehole.

.. figure:: /images/app/top_of_the_rock.png
   :alt: The window of SBC, with a black line on the section between the cover and the rock.
   :align: center
   :width: 100%
   :figclass: wx-window

   A simulated line, with a soil of 80 ohm.m over a rock of 1,000 ohm.m.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - What it does
   * - Limit (ohm.m)
     - Empty: the middle between the cover and the rock. Write one if you know the rocks of the place
   * - Look under (m)
     - Leaves out the ground above, such as a dry crust or a road
   * - It conducts better than its cover
     - Finds a clay or salt water under a dry sand

Choose *Detailed, strong rock at depth* as the kind of section, or sharp limits. On simulated grounds, the usual error of the depth
was then 4 to 12%, and 11 to 17% with smooth limits. On long lines over hills, it was 7 to 14%, and about 30% at the worst places. The line stops where the measurements do not reach the rock.

.. warning::

   A weathered rock changes slowly, so its top depends on the limit. Compare it with a borehole before you use the depths.

The Excel file of ``File > Export results`` has these depths in the sheet *Top of the rock*.
