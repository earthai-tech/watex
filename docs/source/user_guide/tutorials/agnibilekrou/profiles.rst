.. _tutorial-agnibilekrou-profiles:

Parallel profiles and directions
================================

In six other villages, the team measured two parallel profiles, about 40 m apart, with AB = 500 m. This is much quicker than a map. It gives the
place of a fracture on each line, and so its direction.

Anomalies
---------

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> lines = wx.read_profiles("profiles.csv")
   >>> len(lines), list(lines)[:4]
   (12, ['Kouassiandrekro L1-0+45N', 'Kouassiandrekro L1-0+00', 'Agnibilekrou L2-0+00', 'Agnibilekrou L2-0+42E'])
   >>> rows = []
   >>> for name, line in lines.items():
   ...     erp = wx.ResistivityProfiling().fit(line)
   ...     rows.append(erp.to_frame().assign(line=name))
   >>> table = pd.concat(rows).set_index("line")
   >>> table[["station", "resistivity", "power", "magnitude", "shape"]].round(0)
                             station  resistivity  power  magnitude shape
   line
   Kouassiandrekro L1-0+45N     90.0        120.0   70.0       96.0     U
   Kouassiandrekro L1-0+00      70.0         35.0   60.0       31.0     U
   Agnibilekrou L2-0+00         90.0        362.0   70.0      758.0     K
   Agnibilekrou L2-0+42E       100.0       1270.0   70.0     2384.0     V
   Ngrah L1-0+38N               80.0        275.0  100.0      246.0     W
   Ngrah L1-0+00                40.0         64.0   90.0       53.0     W
   Assikasso L3-0+15E           90.0        475.0   60.0      312.0     U
   Assikasso L3-0+00            90.0        185.0   40.0       67.0     C
   Kongodja L2-0+00             20.0        497.0   40.0      348.0     V
   Kongodja L2-0+35S            90.0        134.0   40.0      171.0     C
   Ndakouassikro L1-0+50E       50.0        856.0   50.0      534.0     K
   Ndakouassikro L1-0+00       240.0        156.0   20.0       38.0     C

At Kouassiandrekro and at Agnibilékrou, the two lines have their lowest value within 20 m of each other. This looks like one structure
that crosses both. At Kongodja, they are 70 m apart, so the two lows may have nothing in common.

.. figure:: /images/tutorials/agnibilekrou/profiles.png
   :alt: Two pairs of parallel profiles with their lowest stations.
   :align: center
   :width: 100%

   The two profiles of Kouassiandrekro and those of Agnibilékrou. The triangles are the stations that WATex proposes.

Direction of the fractures
--------------------------

The lowest station alone depends on the noise. It is safer to slide one complete profile along the other, and to keep
the shift with the best agreement:

.. code-block:: pycon

   >>> field = pd.read_csv("profiles.csv")
   >>> def agreement(site, first, second):
   ...     pair = field[field["site"] == site].pivot(index="station", columns="line", values="resistivity")
   ...     pair = np.log(pair.reindex(np.arange(0, pair.index.max() + 1, 10)).interpolate())
   ...     return pd.Series(
   ...         {10 * k: pair[first].corr(pair[second].shift(-k)) for k in range(-3, 4)}
   ...     ).round(2)
   >>> agreement("Kouassiandrekro", "L1-0+00", "L1-0+45N").to_dict()
   {-30: -0.3, -20: 0.19, -10: 0.68, 0: 0.78, 10: 0.66, 20: 0.54, 30: 0.22}
   >>> agreement("Agnibilekrou", "L2-0+00", "L2-0+42E").to_dict()
   {-30: -0.4, -20: -0.7, -10: -0.32, 0: 0.25, 10: 0.49, 20: 0.19, 30: -0.26}

At Kouassiandrekro, the best shift is 0 m, and -10 and 10 m are almost as good. At Agnibilékrou, it is 10 m. With the
direction of the lines, a shift gives an angle:

.. code-block:: pycon

   >>> def direction(shift, distance, along, across):
   ...     east = shift * np.sin(np.radians(along)) + distance * np.sin(np.radians(across))
   ...     north = shift * np.cos(np.radians(along)) + distance * np.cos(np.radians(across))
   ...     return float(np.degrees(np.arctan2(east, north)) % 180)
   >>> [round(direction(s, 45, along=80, across=350)) for s in (-10, 0, 10)]
   [157, 170, 3]
   >>> [round(direction(s, 42, along=180, across=90)) for s in (0, 10, 20)]
   [90, 103, 115]

So the structure of Kouassiandrekro goes to N170, between N157 and N3, and that of Agnibilékrou to N103, between N90 and N115. The first one belongs to a
family of fractures that the paper of 2020 sees on satellite images, between N150 and N180.

The margin comes from the method: with stations every 10 m and lines 45 m apart, one station more or less turns the fracture by 12 degrees. A third
line, or lines 100 m apart, would give a much better direction.

.. seealso::

   :ref:`guide-profiling` explains the anomaly, its power and its shape.
