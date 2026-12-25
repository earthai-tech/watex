.. _tutorial-chaling-votes:

Unusual points with MADF
========================

The paper on this site asks three methods of machine learning what is unusual on each line, and joins their answers. The authors call it MADF, the
multifaceted anomaly detection framework. :class:`~watex.MADF` does it in WATex, and :ref:`guide-madf` explains it. This page uses it twice: on the
measurements, to find the bad ones, and on the section, to find the leak.

On the measurements
-------------------

``source="measured"`` looks at the apparent resistivity, before any inversion. Are its unusual points the *doubtful* ones, those that the
inversion could not explain and gave less weight?

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> rows, sections = {}, {}
   >>> for file in ("1020", "2010", "3010"):
   ...     ert = wx.ERT(max_iter=20).fit(f"{file}_RES2D.dat")
   ...     madf = wx.MADF(source="measured", random_state=0).fit(ert)
   ...     unusual = madf.table_["anomaly"].to_numpy()
   ...     doubtful = ert.weight_ < 0.5
   ...     sections[file] = ert
   ...     rows[f"G{file}"] = {
   ...         "unusual (%)": round(100 * unusual.mean(), 1),
   ...         "doubtful (%)": round(100 * doubtful.mean(), 1),
   ...         "unusual and doubtful (%)": round(
   ...             100 * doubtful[unusual].mean()
   ...         ),
   ...     }
   >>> print(pd.DataFrame(rows).T.to_string())
          unusual (%)  doubtful (%)  unusual and doubtful (%)
   G1020         16.7          14.9                      48.0
   G2010         10.8           6.0                      44.0
   G3010         10.4           1.2                      10.0

The last column is the part of the unusual points that are doubtful too.

.. figure:: /images/tutorials/chaling/votes.png
   :alt: Measurements of G1020 and G3010 with the unusual ones circled.
   :align: center
   :width: 100%

   The measurements at their place and usual depth. Circles: unusual for MADF. Crosses: doubtful for the inversion.

- **On the noisy lines**, about half of the unusual points are bad measurements. MADF is a good tool to clean a file, but these points are not leaks.
- **On the clean line**, almost none is bad. They mark real contrasts: the edge of the landfill, and shallow changes in the waste.

On the section
--------------

To look for the leak, use the ground that the inversion finds. Leachate conducts the current, so only the low resistivities count:

.. code-block:: pycon

   >>> madf = wx.MADF(target="low", random_state=0).fit(sections["2010"])
   >>> zones = madf.zones_[["x_from", "x_to", "depth_from", "depth_to", "resistivity"]]
   >>> print(zones.head(3).round(1).to_string())
         x_from   x_to  depth_from  depth_to  resistivity
   zone
   1      163.8  178.8        17.7      39.9          3.0
   2      131.2  143.8         0.7      13.0          1.8
   3      113.8  121.2         2.2       4.0          3.8

.. figure:: /images/tutorials/chaling/madf_2010.png
   :alt: Resistivity section of G2010 above its MADF section, with two zones on both sides of 150 m.
   :align: center
   :width: 100%

   Line G2010. Above, the resistivity. Below, the MADF section with the usual ground in gray.

Only one zone is deeper than the waste: the first one, from 164 to 179 m and below 17 m. The second one goes down to 13 m, just before the resistive ridge
near 150 m. Between them is the place to look at. :doc:`excavation` tells what was found there.

What it does not say
--------------------

MADF does not know the geology. It says *look here*, and the section says what is there. The paper chose its own settings for each line, so its points are not
the same as ours. To compare several lines, learn what is usual on one of them: see :ref:`guide-madf-predict`.

Next: :doc:`proposal`.
