.. _guide-statistics:

Statistics and data quality
===========================

:class:`~watex.DataStatistics` measures the quality of the data with tables and figures. Give it a processor to see
the data after its last step.

.. code-block:: pycon

   >>> import watex as wx
   >>> line = wx.datasets.load_gbalo(line=3)
   >>> stats = wx.DataStatistics().fit(line)
   >>> float(stats.table("summary").loc["resistivity", "count"])
   15.0
   >>> axes = stats.plot("histogram")
