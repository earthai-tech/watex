.. _tutorial-crossing-lines:

Lows of the four lines
======================

Read each line and give its stations the coordinates of the GPS:

.. code-block:: pycon

   >>> import warnings
   >>> import numpy as np
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> lines = {}
   >>> for name in ("L1", "L2", "T1", "T2"):
   ...     line = wx.read_erp(f"{name}.bin")
   ...     points = wx.read_waypoints(f"{name}_gps.txt")
   ...     for axis in ("easting", "northing"):
   ...         line[axis] = np.interp(line["station"], points["distance"], points[axis])
   ...     lines[name] = line
   >>> lines["L1"].head(3).round(1)[["station", "resistivity", "easting", "northing"]]
      station  resistivity   easting  northing
   0      0.0        875.4  455000.0  915000.0
   1      5.0        862.6  455004.7  915001.6
   2     10.0        877.0  455009.5  915003.2

Now choose a station on each line:

.. code-block:: pycon

   >>> for name, line in lines.items():
   ...     erp = wx.ResistivityProfiling().fit(line)
   ...     print(name, erp.station_, round(erp.resistivity_), "ohm.m, magnitude", round(erp.magnitude_))
   L1 95.0 421 ohm.m, magnitude 533
   L2 75.0 419 ohm.m, magnitude 521
   T1 145.0 392 ohm.m, magnitude 463
   T2 120.0 169 ohm.m, magnitude 763

.. figure:: /images/tutorials/crossing/lines.png
   :alt: The four profiles. L1 and L2 have one low, and T1 and T2 have two.
   :align: center
   :width: 95%

   L1 and L2 have one low each. T1 and T2 have two.

If you stop here, you drill on T2 at 120 m: its low is the deepest, with the largest magnitude. But one line cannot say if a low is a fracture or a pocket of clay. The other lines can.
