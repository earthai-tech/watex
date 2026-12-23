.. _guide-inflow-depth:

Boreholes: Depth of the inflows
===============================

In hard rock, water comes from a few fractures. Each metre costs money, and a borehole that stops too
early is dry for nothing. The older boreholes of the region say how deep the inflows are.
:class:`~watex.InflowDepth` reads them and gives the depth to plan.

Table of the boreholes
----------------------

:func:`~watex.read_boreholes` needs the name and the depth of each borehole, and where the water came.
An inflow such as ``63 - 72`` is read as two. This table is invented, and looks like the one of a
drilling campaign:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> field = pd.DataFrame(
   ...     {
   ...         "Forage": [f"F{i}" for i in range(1, 15)],
   ...         "Altération (m)": [32, 41, 28, 36, 22, 45, 30, 38, 26, 34, 40, 29, 35, 31],
   ...         "Totale (m)": [66, 82, 60, 75, 70, 90, 62, 80, 85, 72, 98, 64, 78, 92],
   ...         "AE (m)": [
   ...             *("48", "58 - 74", "42", "55", None, "71", "46 - 57", "62"),
   ...             *("38", "51 - 66", "88", "49", "60 - 70", None),
   ...         ],
   ...         "Q (m3/h)": [2.4, 5, 1.1, 0.8, None, 3, 6, 1.5, 0.7, 4, 0.9, 2, 7, None],
   ...     }
   ... )
   >>> boreholes = wx.read_boreholes(field)
   >>> boreholes[["site", "weathered", "depth", "inflow_top", "inflow_bottom"]].head(3)
     site  weathered  depth  inflow_top  inflow_bottom
   0   F1         32     66        48.0           48.0
   1   F2         41     82        58.0           74.0
   2   F3         28     60        42.0           42.0

Depth to plan
-------------

.. code-block:: pycon

   >>> model = wx.InflowDepth(share=0.8).fit(boreholes)
   >>> print(model.summary())
   Depth of the inflows
     depth         71 m
     median_depth  55 m
     n_boreholes   14
     n_dry         2
     n_inflows     16
     (note: 2 borehole(s) have no flow: dry, or not tested.)

Half of the boreholes met water at ``median_depth``, and 80 percent of them at ``depth``. ``share``
sets this part: a village without any other water can justify 0.9, and a small budget 0.6.

.. code-block:: pycon

   >>> ax = model.plot()

.. figure:: /images/user_guide/inflow_depth.png
   :alt: Bars of the inflows for each slice of 10 m, and a curve of the boreholes with water.
   :align: center
   :width: 75%

   The bars are the inflows for 100 m drilled, with their number. The line is the part of the
   boreholes that have met water.

Metres that were drilled
------------------------

Few boreholes go below 80 m. If you only count the inflows, the deep ones look rare, and the reason is
that nobody looked there. WATex divides them by the metres drilled in each slice:

.. code-block:: pycon

   >>> columns = ["top", "bottom", "n_reached", "n_inflows", "inflows_per_100m", "met"]
   >>> model.table_[columns].tail(6).round(2)
       top  bottom  n_reached  n_inflows  inflows_per_100m   met
   4  40.0    50.0         14          4              2.86  0.36
   5  50.0    60.0         14          5              3.57  0.64
   6  60.0    70.0         13          3              2.68  0.71
   7  70.0    80.0          9          2              2.67  0.81
   8  80.0    90.0          5          1              2.70  0.90
   9  90.0   100.0          2          0              0.00  0.90

A dry borehole is treated in the same way. It counts down to its own depth and then leaves the
count, because it could have met water below. This is the estimator of Kaplan and Meier:

.. math::

   \text{met}(z) = 1 - \prod_{z_i \le z} \left( 1 - \frac{d_i}{n_i} \right),

where :math:`d_i` boreholes meet their first inflow at the depth :math:`z_i`, and :math:`n_i`
boreholes were drilled down to it, still without water above.

Depth below the weathered zone
------------------------------

Where a sounding gives the depth of the rock, count from there. The boreholes need a column
``weathered``:

.. code-block:: pycon

   >>> rock = wx.InflowDepth(below="weathered").fit(boreholes)
   >>> rock.depth_
   48.0

Add this number to the depth of the rock under the new site. With a
:ref:`sounding <guide-sounding>` that finds the rock at 30 m:

.. code-block:: pycon

   >>> 30 + rock.depth_
   78.0

Two rocks behave differently, so select the boreholes of one formation first, such as
``boreholes[boreholes["formation"] == "GRANITE"]``. With fewer than 10 boreholes with water, the log
warns that the depths are not stable.

.. important::

   The result belongs to boreholes that were placed in the same way, in the same rock. It says where
   water was met, not how much. For the flow, see :ref:`guide-pumping`.

.. code-dropdown:: /../scripts/generate_user_guide_inflow_depth.py
   :language: python
   :title: View the script of the figure on this page
