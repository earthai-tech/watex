.. _tutorial-mara-gaps:

Flood that the sensor lost
==========================

A sensor often fails in a flood, which is the worst moment. WATex can estimate the hours that are missing. How far can you trust it on this river? Hide values that you know, and compare.

Hide a flood
------------

From October to December 2014, the bridge has ten weeks almost without a gap. Remove the concentration of ten days, with a large flood in them. The flow stays, as when only the turbidity
sensor is broken.

.. code-block:: pycon

   >>> import watex as wx
   >>> curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
   >>> bridge = curve.transform(wx.datasets.load_mara("New Mara Bridge"))
   >>> inside = bridge["date"].between("2014-10-06 13:00", "2014-12-14 20:00")
   >>> known = bridge.loc[inside, ["date", "flow", "concentration"]].reset_index(drop=True)
   >>> lost = known.copy()
   >>> lost.loc[lost["date"].between("2014-10-12 11:00", "2014-10-22 11:00"), "concentration"] = None

Estimate it
-----------

.. code-block:: pycon

   >>> filler = wx.GapFiller().fit(lost)
   >>> filler.method_
   'season'
   >>> filler.scores_["error_factor"].round().sort_index().to_dict()
   {'rating': 2.0, 'season': 2.0, 'trees': 2.0}

WATex hid other periods of the same series and tried three methods on them. All are wrong by a factor of about 2, so the flow helps little here: the same flow is brown in one flood and clear in the next.
On a river where the flow and the matter move together, this factor is closer to 1.3.

Compare with the truth
----------------------

.. code-block:: pycon

   >>> def load(series):
   ...     return round(wx.SedimentFlux().fit(series).total_, -2)
   >>> int(load(known)), int(load(lost))
   (40500, 27600)
   >>> filled = wx.SedimentFlux().fit(filler)
   >>> int(round(filled.total_, -3))
   36000
   >>> row = filled.by("year").iloc[0]
   >>> int(round(row["low"], -3)), int(round(row["high"], -3))
   (29000, 44000)

.. figure:: /images/tutorials/mara/gap.png
   :alt: The concentration that was hidden, the estimate with its interval, and the three loads.
   :align: center
   :width: 100%

   The hidden hours, the estimate, and the load of the ten weeks.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Load of the ten weeks
     - Tonnes
   * - True
     - 40,500
   * - Without the lost days
     - 27,600, a third too low
   * - With the estimate
     - 36,000, between 29,000 and 44,000

The estimate does not draw the flood: it misses its peak. But the load is much closer to the truth than a gap left empty, and the interval holds the true value. Always give this interval with the number.

Gaps that stay empty
--------------------

In the real gaps of the Mara, the flow is missing too. Without water there is no flux, and WATex leaves these periods out:

.. code-block:: pycon

   >>> whole = wx.SedimentFlux().fit(wx.GapFiller().fit(bridge))
   >>> round(whole.covered_)
   26

.. tip::

   Record the water level with another instrument than the turbidity. If the turbidity sensor stops, the flow is still there, and the load can be estimated.
