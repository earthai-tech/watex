.. _tutorial-agnibilekrou-maps:

Resistivity and chargeability maps
==================================

A low resistivity shows fractures with water, but also clay. The chargeability helps to separate them, because most clays polarize
more than water in clean fractures. The two maps are read together.

Range of the values
-------------------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> villages = ["siakakro", "nguessankro", "mossikro"]
   >>> surveys = {v: wx.read_gradient(f"{v}_map.csv", ab=3000, mn=20) for v in villages}
   >>> low, high = 0.05, 0.95
   >>> pd.DataFrame(
   ...     {
   ...         (v, q): s[q].quantile([low, 0.5, high]).round(1)
   ...         for v, s in surveys.items()
   ...         for q in ("resistivity", "chargeability")
   ...     }
   ... ).T
                                0.05     0.50     0.95
   siakakro    resistivity    7987.0  14793.3  22638.6
               chargeability     1.4      6.3     11.2
   nguessankro resistivity    2053.6   4358.7   9400.3
               chargeability     1.9      7.8     11.6
   mossikro    resistivity    2281.3   6449.2  17186.9
               chargeability     1.5      4.3      7.4

Siakakro is two to four times more resistive than the two other villages: solid rock is close, or little fractured. The
chargeability is lowest at Mossikro.

Maps
----

.. code-block:: python

   survey = surveys["nguessankro"]
   wx.plot_map(survey, color="resistivity", log=True, surface=True)
   wx.plot_map(survey, color="chargeability", surface=True)

.. figure:: /images/tutorials/agnibilekrou/maps.png
   :alt: Three resistivity maps above three chargeability maps.
   :align: center
   :width: 100%

   Resistivity (top) and chargeability (bottom) of the three villages. Each map has its own colors, because the rocks differ.

What the maps show:

- **N'guessankro** is conductive in the south-east, at the ends of lines 0 to 400, and along the cemetery on lines -500 and
  -400. A small block in the north-east is very resistive.
- **Mossikro** is conductive along its north-west border. Inside, high and low values change at almost each station.
- **Siakakro** has small spots without a clear form.

The paper of 2024 reads the chargeability in another way: its high values can also show sulfides along the faults.

The colors go from the 2nd to the 98th percentile of each map.

One value is not a zone
-----------------------

Between two neighbour stations, the resistivity often changes a lot:

.. code-block:: pycon

   >>> import numpy as np
   >>> for name, s in surveys.items():
   ...     jump = s.groupby("line")["resistivity"].transform(lambda r: np.log(r).diff().abs())
   ...     print(f"{name:12s} {np.exp(jump.median()):.2f}")
   siakakro     1.28
   nguessankro  1.32
   mossikro     1.99

Half of the time, a station differs from the one before by a factor of 1.3 or more, over only 20 m, and by a factor of 2 at Mossikro. The source is small: the
ground near M and N, or the noise. A single low station is therefore not a fracture zone. The next page smooths the
lines, then looks for lows that continue on the next lines.
