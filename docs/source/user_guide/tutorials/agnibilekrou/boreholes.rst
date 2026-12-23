.. _tutorial-agnibilekrou-boreholes:

Boreholes, flow and depth of the water
======================================

The file has 47 boreholes of the department. They say what the geophysics cannot: how much water, and at which depth.

Reading of the table
--------------------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> boreholes = wx.read_boreholes("boreholes.csv", west=True)
   >>> for note in boreholes.attrs["log"][-4:]:
   ...     print("-", note)
   - Column 'Y' has degrees: latitude.
   - The longitudes were read as west of Greenwich.
   - These boreholes are very far from the others, so their places were removed: CATERPILLAR F1.
   - 7 borehole(s) have no flow: dry, or not tested.
   >>> boreholes[["site", "weathered", "depth", "inflow_top", "inflow_bottom", "flow"]].head(3)
                        site  weathered  depth  inflow_top  inflow_bottom  flow
   0                 AMEAKRO       52.0  81.59        66.0           75.0   5.0
   1  CPT KOUAKOU KOUADIO F1       84.0  84.00        70.0           70.0   0.5
   2            BAKARYKRO F1        2.0  66.00        58.0           58.0   4.0

``west=True`` is needed because the longitudes are written without their sign. One borehole has a latitude of zero degrees in the
table, so WATex removed its place and kept the rest.

Flow and rock
-------------

.. code-block:: pycon

   >>> rock = boreholes["formation"].replace({"SCHISTE ARDOISE": "schist", "GRANITE": "granite"})
   >>> flow = boreholes["flow"].fillna(0)
   >>> table = pd.DataFrame(
   ...     {
   ...         "boreholes": flow.groupby(rock).size(),
   ...         "dry": (flow == 0).groupby(rock).sum(),
   ...         "above_1": (flow > 1).groupby(rock).mean(),
   ...         "above_5": (flow >= 5).groupby(rock).mean(),
   ...     }
   ... )
   >>> table.loc[["schist", "granite"]].round(2)
              boreholes  dry  above_1  above_5
   formation
   schist            35    4     0.49     0.23
   granite            9    3     0.56     0.33

Seven boreholes have no flow in the table. This page counts them as dry. In schist, one borehole out of two gives more than 1 m³/h. Granite looks a
little better, but nine boreholes are too few to be sure.

.. figure:: /images/tutorials/agnibilekrou/flows.png
   :alt: Flow of the boreholes against the thickness of the weathered zone.
   :align: center
   :width: 85%

   Flow and weathered zone. The points do not follow any line.

A thick weathered zone does not promise a high flow:

.. code-block:: pycon

   >>> measured = boreholes.dropna(subset=["flow"])
   >>> float(round(measured["weathered"].corr(measured["flow"], method="spearman"), 2))
   -0.12

A correlation of -0.12 on 40 boreholes is the same as none.

Boreholes on the map
--------------------

SIAKAKRO F1 is inside the map of its village:

.. code-block:: pycon

   >>> import numpy as np
   >>> from pyproj import Transformer
   >>> survey = wx.read_gradient("siakakro_map.csv", ab=3000, mn=20)
   >>> place = boreholes.set_index("site").loc["SIAKAKRO F1"]
   >>> to_utm = Transformer.from_crs(4326, 32630, always_xy=True)
   >>> x, y = to_utm.transform(place["longitude"], place["latitude"])
   >>> away = np.hypot(survey["easting"] - x, survey["northing"] - y)
   >>> near = survey.loc[away.idxmin()]
   >>> print(f"line {near['line']:.0f}, station {near['station']:.0f}, at {away.min():.0f} m")
   line 100, station 110, at 22 m
   >>> print(f"{(survey['resistivity'] < near['resistivity']).mean():.0%}")
   99%

The nearest station is one of the most resistive of the map: 99% of the stations have a lower value. This borehole gives 0.46 m³/h. One
case proves nothing, but the map would have advised against this place.

Depth of the inflows
--------------------

:class:`~watex.InflowDepth` uses the depth of each inflow. The maps are in schist, so keep the boreholes in schist:

.. code-block:: pycon

   >>> schist = boreholes[boreholes["formation"].str.contains("SCHISTE")]
   >>> ground = wx.InflowDepth().fit(schist)
   >>> weathered = wx.InflowDepth(below="weathered").fit(schist)
   >>> pd.DataFrame(
   ...     {m: [d.median_depth_, d.depth_] for m, d in {"ground": ground, "weathered": weathered}.items()},
   ...     index=["half", "80%"],
   ... )
         ground  weathered
   half    63.0       22.0
   80%     79.0       38.0

.. figure:: /images/tutorials/agnibilekrou/inflows.png
   :alt: Inflows for each slice of depth, from the ground and from the bottom of the weathered zone.
   :align: center
   :width: 100%

   Inflows in schist, from the ground (left) and from the bottom of the weathered zone (right).

Half of the boreholes met water in the first 22 m under the weathered zone, and 80% in the first 38 m. This is more useful than one depth for all
the villages, because the weathered zone changes from 16 to 75 m.

WATex does not only count the inflows: it divides them by the metres that were
drilled. Few boreholes went below 90 m, so few inflows are known there. The table does not say that water stops at this depth.

.. seealso::

   :ref:`guide-inflow-depth` explains the count of the boreholes that stopped without water.
