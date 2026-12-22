.. _guide-sounding-curves:

VES: Shape of a sounding curve
==============================

Look at a curve before you calculate anything. Its shape already says if the
ground becomes more or less conductive with the depth, and its jumps say if the
measurements can be trusted. This page shows the four shapes, how long AB must be,
and what to do with the jumps.

The four shapes
---------------

Three layers can only follow each other in four ways. Geophysicists call the curves
H, K, A and Q. :class:`~watex.forward.LayeredEarth` calculates the curve of any
layers, so you can see each shape with a ground that you know. Here the first layer
is always 2 m thick and the second one 15 m:

.. code-block:: pycon

   >>> import pandas as pd
   >>> from watex.forward import LayeredEarth
   >>> grounds = {
   ...     "H": [100, 20, 500],
   ...     "K": [50, 400, 80],
   ...     "A": [20, 80, 500],
   ...     "Q": [500, 100, 20],
   ... }
   >>> ab2 = [1, 5, 20, 60, 200]
   >>> curves = {
   ...     name: LayeredEarth(rho, [2, 15]).response(ab2).round()
   ...     for name, rho in grounds.items()
   ... }
   >>> pd.DataFrame(curves, index=pd.Index(ab2, name="AB/2"))
             H      K      A      Q
   AB/2
   1      98.0   51.0   20.0  491.0
   5      47.0  100.0   34.0  235.0
   20     28.0  220.0   74.0   84.0
   60     69.0  173.0  156.0   29.0
   200   179.0   85.0  320.0   20.0

.. figure:: /images/user_guide/sounding_four_shapes.png
   :alt: Four sounding curves, each with its three layers.
   :align: center
   :width: 95%

   The four shapes. The blue line is the curve, and the orange line is the
   resistivity of the layers. In H and K, the curve never reaches the middle layer.

In hard rock, the shape H is the usual one: a dry soil, a weathered and wet ground,
then the rock. The low part of the curve is the weathered ground. The end of the
curve that rises is the rock. The shape Q, where the resistivity only falls, is a
warning near the sea: the water at the bottom can be salty.

The numbers of the curve are not those of the layers. In the shape K, the middle
layer has 400 ohm.m and the curve stops far below. It mixes the three layers at each
distance (:eq:`eq-schlumberger`).

Length of AB
------------

The current must reach the layer that you look for. Take the ground H again, whose
rock starts at 17 m, and stop the sounding at different distances. The measurements
have an error of 3 percent:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> ground = LayeredEarth([100, 20, 500], [2, 15])
   >>> for longest in (30, 60, 100, 200):
   ...     ab2 = np.geomspace(1, longest, 14)
   ...     noise = np.random.default_rng(0).normal(0, 0.03, 14)
   ...     data = pd.DataFrame(
   ...         {"ab2": ab2, "resistivity": ground.response(ab2) * np.exp(noise)}
   ...     )
   ...     ves = wx.VerticalSounding(error=0.03, search_depth=20).fit(data)
   ...     low, high = ves.layers_.loc[2, ["thickness_low", "thickness_high"]]
   ...     print(f"AB/2 up to {longest} m: 2nd layer {low:.0f} to {high:.0f} m")
   AB/2 up to 30 m: 2nd layer 8 to 21 m
   AB/2 up to 60 m: 2nd layer 13 to 19 m
   AB/2 up to 100 m: 2nd layer 14 to 19 m
   AB/2 up to 200 m: 2nd layer 15 to 19 m

The true thickness is 15 m. With AB/2 up to 30 m, which is almost twice the depth of
the rock, the answer is still vague. From 60 m, between three and four times the depth, it
is useful, and a longer AB adds little for the thickness. Plan an AB/2 of at least four
times the depth that you must know. Other layers need another length, so change these lines
to your own case before you go to the field.

Jumps between two MN
--------------------

The voltage between M and N becomes too small when AB grows, so the operator opens MN
and measures some distances twice. The two values are rarely equal, because the ground
under M and N is not uniform. In sounding SE1 of Boundiali, MN changed three times:

.. code-block:: pycon

   >>> data = wx.datasets.load_boundiali(sounding="SE1")
   >>> twice = data[data["ab2"].isin([3, 4])]
   >>> print(twice.to_string(index=False))
    ab2  mn2  resistivity
      3  0.4           69
      4  0.4           56
      3  1.0           85
      4  1.0           69
   >>> ves = wx.VerticalSounding().fit(data)
   >>> {mn2: round(factor, 2) for mn2, factor in ves.segments_.items()}
   {0.4: 0.84, 1.0: 1.0, 5.0: 1.0, 10.0: 1.07}

At the same AB/2, the resistivity goes from 69 to 85 ohm.m only because MN has changed.
WATex finds one factor for each part of the curve together with the layers, and
``segments_`` keeps them. The first part has a factor of 0.84: it is 16 percent lower
than the others.

.. figure:: /images/user_guide/sounding_joined_parts.png
   :alt: The measured parts of a sounding, then the same parts joined.
   :align: center
   :width: 95%

   Sounding SE1 of Boundiali. Left: each color is one MN, as measured. Right: the
   parts divided by their factors, and the model.

When a factor is far from 1, or when the parts do not have the same shape where they
overlap, something is under M or N, or a contact is bad: measure that part again. For this
correction, the file must have MN.
Without it, WATex takes the jump for a property of the layers.

Reading your own file
---------------------

Give the path of a CSV or Excel file to ``fit``. If your columns have other names,
say which is which:

.. code-block:: pycon

   >>> field = pd.DataFrame(
   ...     {"AB": [2, 4, 6], "MN": [0.5, 0.5, 0.5], "rho": [100, 80, 60]}
   ... )
   >>> data = wx.read_ves(field, columns={"AB": "ab", "MN": "mn"})
   >>> data
      ab2   mn2  resistivity
   0  1.0  0.25        100.0
   1  2.0  0.25         80.0
   2  3.0  0.25         60.0
   >>> for line in data.attrs["log"]:
   ...     print(line)
   Column 'AB' was divided by two to get 'ab2'.
   Column 'MN' was divided by two to get 'mn2'.
   Column 'rho' was read as 'resistivity'.

Check these lines. A full AB taken for AB/2 makes every layer twice too deep, and the
model fits just as well. For a Wenner sounding with a distance ``a`` between the
electrodes, AB/2 is 1.5 times ``a``. Give this value, and use
``VerticalSounding(array="wenner")``.

When the curve is clean, go to :ref:`the choice of the layers <guide-sounding-layers>`.

.. code-dropdown:: /../scripts/generate_user_guide_sounding_curves.py
   :language: python
   :title: View the script of the figures on this page
