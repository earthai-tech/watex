.. _tutorial-pylon-measurements:

Wenner measurements
===================

In a Wenner array, the four electrodes have the same distance *a* between them. AB/2 is then 1.5 *a*, and MN/2 is *a* / 2. The file of the instrument holds the place of each electrode, so there is
nothing to convert:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> data = wx.read_ves("P1.bin")
   >>> data["a"] = 2 * data["mn2"]
   >>> data.round(2)
         ab2    mn2  resistivity     a
   0    0.75   0.25       295.30   0.5
   1    1.50   0.50       345.95   1.0
   2    2.25   0.75       456.74   1.5
   3    2.25   0.75       447.81   1.5
   4    3.00   1.00       520.55   2.0
   5    4.50   1.50       613.43   3.0
   6    7.50   2.50       620.16   5.0
   7   12.00   4.00       521.97   8.0
   8   12.00   4.00       515.33   8.0
   9   15.00   5.00       450.21  10.0
   10  18.00   6.00       333.39  12.0
   11  22.50   7.50       228.53  15.0
   12  30.00  10.00       134.27  20.0
   13  37.50  12.50        92.33  25.0

Two distances were measured twice. This is a good habit: the difference is the real error of the field.

.. code-block:: pycon

   >>> for name in ("P1", "P2"):
   ...     data = wx.read_ves(f"{name}.bin")
   ...     again = data.groupby("ab2")["resistivity"].agg(["min", "max", "size"])
   ...     again = again[again["size"] > 1]
   ...     print(name, ((again["max"] / again["min"] - 1) * 100).round(1).tolist(), "%")
   P1 [2.0, 1.3] %
   P2 [2.0, 3.6] %

A few percent is good. With more than 10 percent, wet the electrodes, check the cables and measure again.

.. figure:: /images/tutorials/pylon/curves.png
   :alt: Apparent resistivity against the distance a. P1 goes up then down, P2 goes down then up.
   :align: center
   :width: 85%

   The two places are opposite. P1 has a resistive layer in the middle, and P2 a conductive one.

.. admonition:: Before you use only one value

   A common shortcut takes the apparent resistivity at one distance as "the resistivity of the ground". Here it goes from about 90 to 620 ohm.m at P1. No single value can give the length of a rod.
