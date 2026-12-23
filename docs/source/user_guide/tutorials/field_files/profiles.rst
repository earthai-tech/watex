.. _tutorial-field-files-profiles:

Profiles and GPS points
=======================

Station of each line
--------------------

:func:`~watex.read_erp` puts each reading at the middle of M and N. First, choose the station of L1 with all its readings:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> wx.ResistivityProfiling().fit(wx.read_erp("L1.bin")).station_
   130.0

This is the wrong reading of :doc:`the previous page <open_files>`. A single bad contact would have moved the borehole by 60 m. Now remove it, and do the same on the three lines:

.. code-block:: pycon

   >>> stations = {}
   >>> for name in ("L1", "L2", "L3"):
   ...     clean = wx.read_syscal(f"{name}.bin", max_deviation=5)
   ...     erp = wx.ResistivityProfiling().fit(wx.read_erp(clean))
   ...     stations[name] = erp.station_
   ...     print(name, erp.station_, round(erp.resistivity_), round(erp.magnitude_))
   L1 190.0 316 325
   L2 210.0 396 237
   L3 220.0 368 266

.. figure:: /images/tutorials/field_files/profiles.png
   :alt: Three profiles. L1 has one false low at 130 m, and the true low goes from 190 to 220 m between L1 and L3.
   :align: center
   :width: 90%

   The cross is the wrong reading. The true low moves by 10 to 20 m from line to line, as an oblique fracture does.

L1 has the lowest resistivity and the largest magnitude, so the sounding goes there. The low is found on three lines, which a small pocket of clay does not do.

Coordinates of the station
--------------------------

The GPS file has a point every 20 m, from the start of the line. :func:`~watex.read_waypoints` returns the coordinates, the elevation, and the distance along the points:

.. code-block:: pycon

   >>> points = wx.read_waypoints("L1_gps.txt")
   >>> points.head(3).round(1)
       name   easting  northing  elevation  distance
   0   L1-0  400000.0  800000.0      311.0       0.0
   1  L1-20  400016.0  800011.0      312.0      19.4
   2  L1-40  400033.0  800023.0      313.0      40.2
   >>> points.attrs["log"]
   ['UTM zone 30N.']

The station is between two points:

.. code-block:: pycon

   >>> import numpy as np
   >>> [
   ...     round(float(np.interp(stations["L1"], points["distance"], points[c])))
   ...     for c in ("easting", "northing", "elevation")
   ... ]
   [400156, 800109, 310]

Compare the length of the GPS line with the one of the tape. A difference of a few meters is normal, but a large one says that a point is missing or that the line turns:

.. code-block:: pycon

   >>> round(points["distance"].iloc[-1]), "m by GPS, 400 m by tape"
   (400, 'm by GPS, 400 m by tape')

The same file is a topography for a section: ``wx.read_ert("line.bin", topography="L1_gps.txt")``.
