.. _guide-sounding:

Vertical electrical sounding (VES)
==================================

A profile tells where to drill. A vertical electrical sounding (:term:`VES`)
tells what the drill will cross. The center does not move, and the current
electrodes A and B go farther and farther away. The current then goes deeper,
and the curve shows how the resistivity changes with the depth.

The curve is not a picture of the layers, because each measurement mixes
everything that the current crosses. :class:`~watex.VerticalSounding` looks for
the layers whose calculated curve fits the measured one. The example is sounding
SE4 of Boundiali:

.. code-block:: pycon

   >>> import watex as wx
   >>> data = wx.datasets.load_boundiali(sounding="SE4")
   >>> ves = wx.VerticalSounding(n_layers=3).fit(data)
   >>> print(ves.summary())
   Vertical electrical sounding
     resistivity  123.7, 34.83, 936.2 ohm.m
     thickness    0.8327, 29.25 m
     depth        0.8327, 30.08 m
     misfit       2.331 %
     ohmic_area   571 ohm.m2
     ohmic_ratio  0.09438
     (layer 1: 95% interval 108 to 142 ohm.m, 0.746 to 0.929 m thick)
     (layer 2: 95% interval 32.4 to 37.5 ohm.m, 24.7 to 34.7 m thick)
     (layer 3: 95% interval 160 to 5490 ohm.m)

There is a thin dry soil, then 29 m of conductive ground, then a resistive
rock. The model fits the data within 2.3 percent, which is about the error of a
careful measurement.

.. figure:: /images/user_guide/sounding_boundiali_se4.png
   :alt: A measured sounding curve, its model and the three layers.
   :align: center
   :width: 85%

   Sounding SE4 of Boundiali. The points are the measurements, the blue line is
   the model, and the orange line is the resistivity of the layers.

What the data cannot tell
-------------------------

Look at the intervals before you use the numbers. The second layer is well
known: 32 to 38 ohm.m, and 25 to 35 m thick. The third one is not: any value
from 160 to 5490 ohm.m explains the curve, because the current hardly reaches
it. You can write in a report that the rock is resistive, but not that it is at
936 ohm.m. A longer AB would tell more.

Adding a layer does not help here:

.. code-block:: pycon

   >>> four = wx.VerticalSounding(n_layers=4).fit(data)
   >>> round(float(ves.misfit_), 2), round(float(four.misfit_), 2)
   (2.33, 2.32)
   >>> print(four.fit_log_[0])
   The thickness of layer 2 is uncertain by more than a factor 2.

The misfit stays the same and the thicknesses are no longer known. Keep the
smallest number of layers that fits the data. :ref:`guide-sounding-layers`
explains why, and what a borehole nearby can add.

Is the rock fractured?
----------------------

Fresh rock is almost an insulator. Over a perfect insulator, the end of the
curve would rise along the dashed line of the figure. Water in fractures makes
it rise less. The :term:`ohmic area` is the space between the line and the
curve, and ``ohmic_ratio_`` is the same area divided by the area under the line:

.. code-block:: pycon

   >>> round(float(ves.ohmic_area_)), round(float(ves.ohmic_ratio_), 3)
   (571, 0.094)

The ratio goes from 0, for fresh rock, to 1. Here it is small: under 45 m, the
ground is close to fresh rock. ``search_depth`` sets where the line starts, so
choose the AB/2 at which you expect the fractured rock, and keep the same one
for all the soundings that you compare. :ref:`theory-resistivity` explains the
line.

Several soundings in one file
-----------------------------

Field files often hold one column for each sounding. Name the one that you want,
or read all of them:

.. code-block:: pycon

   >>> from watex.io import read_soundings
   >>> table = wx.datasets.load_boundiali(sounding=None)
   >>> ves = wx.VerticalSounding().fit(table, sounding="SE1")
   >>> for name, sounding in read_soundings(table).items():
   ...     ves = wx.VerticalSounding().fit(sounding)
   ...     print(name, ves.depth_.round(1), round(float(ves.misfit_), 1))
   SE1 [ 1.5 46.5] 2.9
   SE2 [ 1.1 37. ] 4.4
   SE3 [ 0.6 42.2] 2.1
   SE4 [ 0.8 30.1] 2.3

When MN changes during a sounding, the curve jumps. WATex joins the parts with
the distances that they share, and keeps the factors in ``segments_``.
:ref:`guide-sounding-curves` shows how to read them.

.. warning::

   The model is made of flat layers. On a steep contact or beside a fault, the
   curve can still fit well with layers that do not exist. If the misfit stays
   above 10 percent, or if two crossed soundings disagree, measure a
   :ref:`section <guide-ert>`.

Go further
----------

.. toctree::
   :maxdepth: 1

   sounding_curves
   sounding_layers

.. code-dropdown:: /../scripts/generate_user_guide_sounding.py
   :language: python
   :title: View the script of the figure on this page
