.. _cli-inflows:

watex inflows: how deep to drill
================================

.. rst-class:: wx-app-lead

Plan the depth of a borehole from the depths where the older ones met water.

First run
---------

.. code-block:: console

   $ watex example inflows boreholes.csv
   Written: boreholes.csv
   $ watex inflows boreholes.csv --figure depth.png --table slices.csv
   Depth of the inflows
     depth         71 m
     median_depth  55 m
     n_boreholes   14
     n_dry         2
     n_inflows     16
     (note: Column 'borehole' was read as 'site'. 2 borehole(s) have no flow:
      dry, or not tested.)
   Written: slices.csv
   Written: depth.png

The fourteen boreholes are **invented**. Two of them are dry.

.. figure:: /images/cli/inflows_depth.png
   :alt: Inflows for each slice of 10 m, and the part of the boreholes that have met water.
   :align: center
   :width: 70%

   The bars are the inflows for 100 m drilled, and the line is the part of the boreholes with water.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Result
     - Meaning
   * - ``depth``
     - Depth at which 80 percent of the boreholes have met water. ``--share`` changes this part.
   * - ``median_depth``
     - The same for half of the boreholes
   * - ``n_dry``
     - Boreholes without any inflow
   * - ``n_inflows``
     - All the inflows. One borehole can have several.

What the command does
---------------------

1. It takes the first inflow of each borehole.
2. A dry borehole counts down to its own depth, because it could have met water below.
3. It finds the part of the boreholes with water at each depth.
4. In the table, it divides the inflows of each slice by the metres that were drilled in it.

The file
--------

One row for each borehole: its name, its ``depth`` (m) and its ``inflow``. Two inflows are written ``58 - 74``. Leave the
cell of a dry borehole empty, and its ``flow`` too. French names such as ``Forage``, ``Totale (m)`` and ``AE (m)`` are found.

Depth below the weathered zone
------------------------------

With a column ``weathered``, count from the bottom of the weathered zone:

.. code-block:: console

   $ watex inflows boreholes.csv --below weathered
   Depth of the inflows
     depth         48 m
     median_depth  19 m
     n_boreholes   14
     n_dry         2
     n_inflows     16
     (note: Column 'borehole' was read as 'site'. 2 borehole(s) have no flow:
      dry, or not tested.)

Add this depth to that of the rock under the new site, which :ref:`watex ves <cli-ves>` finds.

Options
-------

.. cli-options:: inflows

The same in Python
------------------

.. code-block:: python

   import watex as wx

   model = wx.InflowDepth(share=0.8).fit("boreholes.csv")
   print(model.summary())
   print(model.table_)
   model.plot()

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The boreholes need the columns inflow_top``
     - Give the column of the inflows: ``--columns YOURS=inflow``.
   * - ``Fewer than 10 boreholes have an inflow``
     - Add the boreholes of the next villages, in the same rock.
   * - ``less than the 80% of `share```
     - The boreholes stopped too early to know. Lower ``--share``.

.. seealso::

   :ref:`guide-inflow-depth` explains the method.
   :ref:`watex step-test <cli-step-test>` studies a borehole after it is drilled.
