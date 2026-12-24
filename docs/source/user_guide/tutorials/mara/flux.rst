.. _tutorial-mara-flux:

Tonnes carried by the river
===========================

The flux is the flow times the concentration. Add it over the hours, and you have the load.

.. code-block:: pycon
   :caption: Two stations, one calculation each

   >>> import watex as wx
   >>> curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
   >>> bridge = curve.transform(wx.datasets.load_mara("New Mara Bridge"))
   >>> emarti = curve.transform(wx.datasets.load_mara("Emarti"))
   >>> at_bridge = wx.SedimentFlux().fit(bridge)
   >>> at_emarti = wx.SedimentFlux().fit(emarti)
   >>> round(at_bridge.daily_), round(at_emarti.daily_)
   (733, 243)

Compare with the paper
----------------------

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Mean of a day
     - WATex
     - Paper
   * - New Mara Bridge
     - 733 t
     - 710 t (660 to 774)
   * - Emarti
     - 243 t
     - 220 t (196 to 264)

Both numbers are inside the interval of the paper. They are a little higher because the paper used its own curve and the measurements of each 15 minutes.

Look at the years
-----------------

.. code-block:: pycon

   >>> at_bridge.by("year")[["load", "covered"]].round({"load": -3, "covered": 0}).astype(int)
           load  covered
   year
   2011   54000       19
   2012   31000       25
   2013   65000       18
   2014  100000       31

.. figure:: /images/tutorials/mara/years.png
   :alt: Water and suspended matter of each year at the New Mara Bridge, with the part of the time that was measured.
   :align: center
   :width: 90%

   ``at_bridge.plot("years")``. The percentage under each year is the part of the time with data.

Do not say that the river carried 100,000 t in 2014. It carried them in 31 percent of that year. The mean of a day is safer to compare, but it has a limit too: April and May, the months of the long rains,
were never measured.

Look at the floods
------------------

.. code-block:: pycon

   >>> round(at_bridge.half_time_), round(at_emarti.half_time_)
   (8, 13)

Half of the matter passed in 8 percent of the time at the bridge, and in 13 percent upstream. One sample each week would
often miss these hours.
