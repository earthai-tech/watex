.. _guide-profiling-interpretation:

ERP: Interpretation of a whole line
===================================

``fit`` describes one anomaly, the best one. A line often has several, and the second one can be the right choice when the owner of the first field says no.
This page ranks all the anomalies of a line, and finds where its ground changes.

All the anomalies
-----------------

.. code-block:: pycon

   >>> import watex as wx
   >>> line = wx.datasets.load_gbalo(line=3)
   >>> erp = wx.ResistivityProfiling(constraints={360: "waste site"}).fit(line)
   >>> found = erp.interpret()
   >>> print(found)
   Interpretation of a profile, 3 anomalies
     1. 360 m: 50 ohm.m, 2.8 times under the background, 40 m wide, shape V, type NC, no drilling
     2. 320 m: 93 ohm.m, 1.5 times under the background, 30 m wide, shape V, type NC
     3. 420 m: 93 ohm.m, 1.5 times under the background, 40 m wide, shape V, type NC
     - Start with a sounding at 320 m: it can be a narrow conductive zone, such as a fracture.
     - The resistivity is nearly as low at 420 m. Compare these places with soundings.
     - A low can be a wet fracture or only clay. The profile cannot tell them apart.

.. figure:: /images/user_guide/profiling_interpretation.png
   :alt: Line 3 of Gbalo with three numbered anomalies, the first one in gray.
   :align: center
   :width: 90%

   ``found.plot()``. The numbers are the ranks. The first anomaly is gray, because drilling is not possible there.

The most conductive anomaly comes first. ``anomalies`` is a table with the same five numbers as ``fit`` for each one, and three more: the ``contrast``
is the median of the line divided by the lowest value, ``free`` says if drilling is possible, and ``complete`` if the line rises again on both sides.

An anomaly must fall by 20 percent from the ground on both sides. On a noisy line, ask for more with ``min_drop``:

.. code-block:: pycon

   >>> len(erp.interpret(min_drop=0.5).anomalies)
   1

A smooth line
-------------

A noisy line is easier to read with a smooth curve. ``smooth=True`` joins the stations with a curve, and an odd number averages that many stations first.
``line_color`` and ``line_style`` change its look, here and in ``erp.plot``:

.. code-block:: pycon

   >>> ax = found.plot(smooth=True)
   >>> ax = found.plot(smooth=5, line_color="darkgreen", line_style="dashed")

.. figure:: /images/user_guide/profiling_smooth.png
   :alt: Line 3 of Gbalo with a smooth curve, and with a dashed green average of five stations.
   :align: center
   :width: 100%

   Left: the curve goes through all the points. Right: the average of five stations hides most of the low at 360 m.

The curve never goes under the two stations that it joins, so it does not create an anomaly. The points stay at their measured values, and the anomalies, the
zones and the drilling station are always calculated from them. An average makes a narrow low less deep: use it to see the trend, not to choose a place.

.. _guide-profile-log:

Logarithmic resistivity
-----------------------

When a line crosses very resistive rock, a linear axis makes the lows of the conductive part flat. ``yscale="log"`` gives them more
room, here and in ``erp.plot``. The distance stays linear. This simulated line leaves
the resistive rock at 95 m:

.. code-block:: pycon

   >>> import pandas as pd
   >>> rock = [1400, 1500, 1620, 1480, 1550, 1390, 1460, 1510, 1430, 1380]
   >>> cover = [210, 150, 140, 95, 150, 160, 145, 70, 130, 155, 165]
   >>> mixed = pd.DataFrame(
   ...     {"station": range(0, 210, 10), "resistivity": rock + cover}
   ... )
   >>> contrast = wx.ResistivityProfiling().fit(mixed)
   >>> ax = contrast.plot(yscale="log")

.. figure:: /images/user_guide/profiling_log.png
   :alt: A line with a resistive part, on a linear and on a logarithmic resistivity axis.
   :align: center
   :width: 100%

   The same line. Left: a linear axis. Right: a logarithmic axis, where the lows are easier to compare.

The anomaly, its parameters and the drilling station do not change. To draw all the profiles of a report this way, set it once:

.. code-block:: pycon

   >>> wx.set_options(profile_scale="log")
   >>> wx.set_options(profile_scale="linear")

The second line brings back the default.

Zones of the line
-----------------

A step in the level of a line can be a contact between two rocks. ``zones`` cuts the line where its level changes. Here the ground is simulated, with a contact
at 145 m and 10 percent of noise:

.. code-block:: pycon

   >>> import numpy as np
   >>> level = np.repeat([150.0, 450.0], [15, 20])
   >>> noise = np.random.default_rng(4).normal(0, 0.1, 35)
   >>> contact = pd.DataFrame(
   ...     {"station": np.arange(35) * 10, "resistivity": level * np.exp(noise)}
   ... )
   >>> study = wx.ResistivityProfiling().fit(contact).interpret()
   >>> study.zones.round(0)
         start    end  stations  resistivity
   zone
   1       0.0  145.0        15        149.0
   2     145.0  340.0        20        441.0

.. figure:: /images/user_guide/profiling_zones.png
   :alt: A simulated line with a low part, a high part and the level of each one.
   :align: center
   :width: 90%

   The orange line is the level of each zone. It changes at 145 m, where the contact was put.

All the ways to cut the line are compared, on the logarithm of the resistivity. A new zone is kept only if it explains much more than the noise, and it has at
least three stations. The line of Gbalo has one zone: its lows are narrow, and the level is the same everywhere.

.. warning::

   A profile sees one depth. Near a contact, the best place to drill is often on the side that is more weathered, not on the lowest station. Cross it with a
   :ref:`section <guide-ert>`, or measure a :ref:`sounding <guide-sounding-interpretation>` on each side.

.. code-dropdown:: /../scripts/generate_user_guide_profiling_interpretation.py
   :language: python
   :title: View the script of the figures on this page
