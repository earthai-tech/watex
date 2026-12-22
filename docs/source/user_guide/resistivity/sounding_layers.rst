.. _guide-sounding-layers:

VES: Number of layers
=====================

Several models can explain the same curve. This page shows how to choose the number
of layers, and what to do when two very different grounds give the same measurements.

Choice of the number of layers
------------------------------

Start with two layers, add one at a time, and stop when the misfit no longer falls. For
sounding SE1 of Boundiali:

.. code-block:: pycon

   >>> import watex as wx
   >>> data = wx.datasets.load_boundiali(sounding="SE1")
   >>> for n in (2, 3, 4):
   ...     ves = wx.VerticalSounding(n_layers=n).fit(data)
   ...     print(f"{n} layers: misfit {ves.misfit_:.1f} %")
   ...     for line in ves.fit_log_:
   ...         print("  ", line)
   2 layers: misfit 11.9 %
      The model misses the data by 12 percent, more than the 5 percent expected. Try n_layers=3.
      The curve jumps where MN changes. Check these measurements.
   3 layers: misfit 2.9 %
   4 layers: misfit 2.1 %
      The thickness of layer 2 is uncertain by more than a factor 2.
      The thickness of layer 3 is uncertain by more than a factor 2.

Two layers miss the data by 12 percent, much more than the 5 percent expected from the
measurements. Three layers explain them. The fourth one gains less than 1 percent, and
two thicknesses are no longer known. Three is the answer here.

``error`` is what you expect from your measurements, 5 percent by default. It decides
when a misfit is good, and it sets the width of the intervals. Set it to 0.03 for a
careful sounding on a quiet place, and to 0.1 beside a village with cables.

Equivalent grounds
------------------

A thin conductive layer hides a trap. These two grounds differ by a factor of two in
the middle layer:

.. code-block:: pycon

   >>> import numpy as np
   >>> from watex.forward import LayeredEarth
   >>> thin = LayeredEarth([100, 10, 500], [10, 2])
   >>> thick = LayeredEarth([100, 20, 500], [10, 4])
   >>> ab2 = np.geomspace(1, 200, 15)
   >>> difference = thick.response(ab2) / thin.response(ab2) - 1
   >>> print(f"{abs(difference).max():.1%}")
   1.0%

No field instrument sees a difference of 1 percent. The two grounds share the same
thickness divided by resistivity, called the longitudinal conductance :math:`S`:

.. math::
   :label: eq-conductance

   S = \frac{h}{\rho}

:math:`h` is the thickness (m), :math:`\rho` the resistivity (ohm.m), and :math:`S` is in
siemens. Both layers have 0.2 S. This is the :term:`equivalence`. Now measure the first
ground, with an error of 3 percent, and look for its layers:

.. code-block:: pycon

   >>> import pandas as pd
   >>> noise = np.random.default_rng(0).normal(0, 0.03, 15)
   >>> data = pd.DataFrame(
   ...     {"ab2": ab2, "resistivity": thin.response(ab2) * np.exp(noise)}
   ... )
   >>> ves = wx.VerticalSounding(error=0.03).fit(data)
   >>> ves.layers_.loc[2].round(1)
   resistivity          32.0
   resistivity_low       2.0
   resistivity_high    523.4
   thickness             6.9
   thickness_low         0.3
   thickness_high      149.2
   Name: 2, dtype: float64
   >>> print(ves.fit_log_[0])
   The thickness of layer 2 is uncertain by more than a factor 2. The data only fix thickness / resistivity = 0.217 S.

The model says 7 m at 32 ohm.m, and the truth is 2 m at 10 ohm.m. The misfit is good, so
nothing else warns you. The intervals and the message do: the layer is unknown, but its
conductance is known, 0.217 S for a true value of 0.2.

.. figure:: /images/user_guide/sounding_equivalence.png
   :alt: Three different models of the ground, and their curves on top of each other.
   :align: center
   :width: 95%

   Left: three grounds. Right: their curves cannot be separated, and all of them pass
   through the measurements.

For a layer more resistive than its neighbors, the product :math:`h \rho` is known instead
of the ratio.

Contribution of a borehole
--------------------------

One depth from a borehole ends the doubt. If the driller crossed 2 m of clay, the
resistivity follows from :eq:`eq-conductance`:

.. code-block:: pycon

   >>> layer = ves.layers_.loc[2]
   >>> conductance = layer["thickness"] / layer["resistivity"]
   >>> print(f"{2 / conductance:.1f} ohm.m")
   9.2 ohm.m

It is 10 ohm.m in truth. You can also give all the layers of the borehole to
``initial_model``, with the resistivities and then the thicknesses:

.. code-block:: pycon

   >>> guided = wx.VerticalSounding(
   ...     error=0.03, initial_model=([100, 10, 500], [10, 2])
   ... ).fit(data)
   >>> guided.resistivity_.round(0), guided.thickness_.round(1)
   (array([101.,  10., 488.]), array([10.3,  2. ]))

The solution now starts from the borehole and stays near it, because the data allow it. It
is a guide, not a lock: the intervals stay wide, and data that disagree with the borehole
move the layers away from it. Use the same values for the next soundings of the area, as
long as the geology is the same.

.. important::

   Never write in a report the thickness of a layer that ``fit_log_`` calls uncertain.
   Write its conductance, or its interval, and say which borehole would decide.

:ref:`example-rock-depth` uses the intervals to prepare the budget of a borehole, and
:ref:`theory-layers` gives the equations.

.. code-dropdown:: /../scripts/generate_user_guide_sounding_layers.py
   :language: python
   :title: View the script of the figure on this page
