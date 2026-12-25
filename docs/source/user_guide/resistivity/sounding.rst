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

Uncertainty of the layers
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

Ohmic area of the fractured rock
--------------------------------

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

From the layers to the curve
----------------------------

A sounding cannot be read like a borehole. To see why, calculate the curve of a ground that you
choose, with :class:`~watex.forward.LayeredEarth`, and change one thing at a time:

.. code-block:: pycon

   >>> import numpy as np
   >>> from watex.forward import LayeredEarth
   >>> ab2 = np.array([2, 10, 50, 200])
   >>> grounds = {
   ...     "reference": ([150, 30, 1000], [2, 20]),
   ...     "deeper rock": ([150, 30, 1000], [2, 40]),
   ...     "drier middle": ([150, 60, 1000], [2, 20]),
   ... }
   >>> for name, (rho, thickness) in grounds.items():
   ...     curve = LayeredEarth(rho, thickness).response(ab2)
   ...     print(f"{name:13}", curve.round(0))
   reference     [134.  37.  69. 233.]
   deeper rock   [134.  37.  41. 131.]
   drier middle  [139.  70. 129. 386.]

.. figure:: /images/user_guide/sounding_effects.png
   :alt: Curves of three grounds when the thickness or the resistivity changes.
   :align: center
   :width: 95%

   Left: the rock goes down from 10 to 40 m, and the end of the curve moves to the right. Right: the middle
   layer goes from 15 to 60 ohm.m, and the bottom of the curve moves up.

At AB/2 = 2 m, the three grounds are almost the same. The rock is felt much farther than its own depth: at AB/2 = 50 m
the current is still a mix of all the layers. This is why the depth of a layer is never AB/2, and never a fixed
part of it. It must be calculated.

WATex looks for the layers with the smallest

.. math::
   :label: eq-sounding-misfit

   \chi^2 = \sum_i
   \left( \frac{\ln \rho_{a,i} - \ln f_i(\rho, h)}{\varepsilon} \right)^2

where :math:`\rho_{a,i}` is the measurement at the distance :math:`i`, :math:`f_i` the calculated curve, and :math:`\varepsilon`
the option ``error``. The logarithm gives the same weight to 5 percent of 30 ohm.m and to 5 percent of 1000 ohm.m.
``misfit_`` is the same difference in percent. :ref:`theory-layers` gives :math:`f`.

Control of the residuals
------------------------

One number can hide a problem at one end of the curve. ``predicted_`` holds the calculated values, so the
difference is one line:

.. code-block:: pycon

   >>> ves = wx.VerticalSounding(n_layers=3).fit(data)
   >>> two = wx.VerticalSounding(n_layers=2).fit(data)
   >>> measured = ves.data_["resistivity"].to_numpy()
   >>> for name, model in {"3 layers": ves, "2 layers": two}.items():
   ...     away = 100 * (measured / model.predicted_ - 1)
   ...     print(f"{name}: from {away.min():.0f} to {away.max():.0f} %")
   3 layers: from -4 to 5 %
   2 layers: from -31 to 83 %

.. figure:: /images/user_guide/sounding_residuals.png
   :alt: The residuals of two and three layers against AB/2.
   :align: center
   :width: 85%

   The difference between the measurements and the model. With three layers, the points are on both sides of zero.
   With two, they follow a wave.

Residuals that jump from one side to the other are noise. A wave, as with two layers, says that the model lacks something: add a
layer. One point alone, far from the others, is a bad measurement. Remove its row and fit again.

Comparison of four soundings
----------------------------

One sounding is a point. Several of them show if a layer continues. The four soundings of Boundiali give:

.. code-block:: pycon

   >>> soundings = {}
   >>> for name in ("SE1", "SE2", "SE3", "SE4"):
   ...     one = wx.datasets.load_boundiali(sounding=name)
   ...     soundings[name] = wx.VerticalSounding(n_layers=3).fit(one)
   >>> for name, one in soundings.items():
   ...     low, high = one.layers_.loc[2, ["thickness_low", "thickness_high"]]
   ...     rho, ratio = one.resistivity_[1], one.ohmic_ratio_
   ...     print(
   ...         f"{name}: {rho:.0f} ohm.m, {low:.0f} to {high:.0f} m thick, "
   ...         f"ohmic ratio {ratio:.2f}"
   ...     )
   SE1: 34 ohm.m, 37 to 55 m thick, ohmic ratio 0.16
   SE2: 34 ohm.m, 31 to 42 m thick, ohmic ratio 0.08
   SE3: 38 ohm.m, 35 to 50 m thick, ohmic ratio 0.12
   SE4: 35 ohm.m, 25 to 35 m thick, ohmic ratio 0.09

.. figure:: /images/user_guide/sounding_boundiali_all.png
   :alt: Four soundings with their models, and the four columns of layers.
   :align: center
   :width: 95%

   Top: the four curves and their models. Bottom: the layers side by side. The thin black lines are the 95 percent
   intervals of the depth of the rock.

The middle layer is the same everywhere: 34 to 38 ohm.m. Its thickness changes more, and the intervals say
how much of the change is real. SE1 is thicker than SE4, because their intervals do not touch. SE1, SE2 and SE3 share
the values from 37 to 42 m, so the data cannot rank them. ``layers_`` holds all the intervals.

Calculation of the ohmic area
-----------------------------

The straight line of an insulating basement is straight on two logarithmic axes. These are the axes of the
default figure. It rises at 45 degrees when the decades have the same length (``shape="equal"``), and more steeply on the
default axes, but the ohmic area keeps its value: see :ref:`figures-shapes`. On a linear AB/2 axis the line is a curve. ``xscale`` changes the axis:

.. code-block:: pycon

   >>> ax = ves.plot(xscale="linear")

.. figure:: /images/user_guide/sounding_ohmic_area.png
   :alt: The ohmic area of SE4 on a logarithmic and on a linear axis.
   :align: center
   :width: 95%

   The same sounding on a logarithmic axis (left) and on a linear one (right). The ohmic area lies between
   the dashed line of the insulating basement and the curve.

The area starts at ``search_depth``. This choice matters more than any other:

.. code-block:: pycon

   >>> for start in (30, 45, 60):
   ...     model = wx.VerticalSounding(search_depth=start)
   ...     ratios = []
   ...     for name in soundings:
   ...         one = wx.datasets.load_boundiali(sounding=name)
   ...         ratios.append(float(model.fit(one).ohmic_ratio_))
   ...     print(start, "m:", np.round(ratios, 2))
   30 m: [0.36 0.24 0.33 0.22]
   45 m: [0.16 0.08 0.12 0.09]
   60 m: [0.04 0.02 0.02 0.02]

SE1 has the largest ratio for each start, so the order of the best sounding is safe. The values are not: they fall
quickly when the line starts deeper. Compare only ratios that were made with the same ``search_depth``, and write it
in the report.

Wenner sounding
---------------

In a Wenner array, the four electrodes are at equal distances and all of them move. Say so with ``array``, and give AB/2 as
usual. Here the measurements are simulated, with an error of 3 percent:

.. code-block:: pycon

   >>> import pandas as pd
   >>> ab2 = np.geomspace(1.5, 150, 16)
   >>> true = LayeredEarth([80, 300, 40], [3, 12])
   >>> noise = np.random.default_rng(1).normal(0, 0.03, ab2.size)
   >>> rho = true.response(ab2, ab2 / 3) * np.exp(noise)
   >>> field = pd.DataFrame({"ab2": ab2, "resistivity": rho})
   >>> wenner = wx.VerticalSounding(array="wenner", error=0.03).fit(field)
   >>> wenner.resistivity_.round(0), wenner.thickness_.round(1)
   (array([ 81., 340.,  41.]), array([ 3.2, 10.3]))

Compare with the true ground: 80, 300 and 40 ohm.m, with 3 and 12 m. The first and the last layers are well found. The
middle one has 340 ohm.m and 10.3 m, two errors that cancel: its product :math:`\rho h` is right within 3 percent. The reason is in
:ref:`guide-sounding-layers`.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - Option
     - Default
     - When to change it
   * - ``n_layers``
     - 3
     - The residuals make a wave, or an interval is very wide. ``"auto"`` chooses
   * - ``array``
     - ``"schlumberger"``
     - ``"wenner"`` when MN is one third of AB
   * - ``error``
     - 0.05
     - 0.03 on a quiet place, 0.1 near cables or a village
   * - ``initial_model``
     - none
     - A borehole gives resistivities and thicknesses
   * - ``fixed``
     - none
     - A borehole gives a value that must not change
   * - ``robust``
     - no
     - The curve has spikes
   * - ``search_depth``
     - 45 m
     - The fractured rock starts at another depth in your region
   * - ``area_method``
     - ``"basement"``
     - ``"watex1"`` to continue a study made with 0.3
   * - ``max_iter``
     - 100
     - WATex says that the solver did not finish

Views and grids of the figure
-----------------------------

``kind`` chooses what to draw: the ``"curve"``, the ``"model"`` against the depth, the ``"smooth"`` model, the ``"ground"`` or the
``"conductance"``. A list puts several of them side by side, and ``"all"`` draws the curve, the model and the ground:

.. code-block:: pycon

   >>> figure = ves.plot(kind="all")

``grid`` changes the grid of the curve only, and ``axis_color`` the axes of all the views, as :ref:`figures-grids` shows. :class:`~watex.plot_soundings` puts several soundings in one figure:

.. code-block:: pycon

   >>> ax = wx.plot_soundings({name: soundings[name] for name in ("SE1", "SE4")})

.. figure:: /images/user_guide/sounding_two.png
   :alt: Two soundings of Boundiali with their models in one figure.
   :align: center
   :width: 85%

   SE4 (blue) falls first and rises first: its soil is thinner and its rock is less deep. Both meet near 35 ohm.m, because the middle layer is the same.

:ref:`guide-sounding-interpretation` explains the equivalent models, the smooth model and the names of the ground.

Complete script for your data
-----------------------------

This script reads all the soundings of a file, tries two to four layers, keeps the smallest number that explains the
data, and writes a table and the figures: ``python study_ves.py my_soundings.csv``. Without a file, it uses Boundiali.

.. code-dropdown:: /../scripts/study_ves.py
   :language: python
   :title: View the script: study_ves.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   sounding_curves
   sounding_layers
   sounding_interpretation

.. code-dropdown:: /../scripts/generate_user_guide_sounding.py
   :language: python
   :title: View the script of the figures on this page
