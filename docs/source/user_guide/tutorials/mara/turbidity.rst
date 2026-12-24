.. _tutorial-mara-turbidity:

From the sensor to mg/L
=======================

A turbidity sensor measures how much light the water sends back, in NTU. It does not know the weight of the soil. The team therefore filtered and weighed 44 samples, and wrote the turbidity of the same
water.

Look at the files
-----------------

.. code-block:: pycon

   >>> import watex as wx
   >>> bridge = wx.datasets.load_mara("New Mara Bridge")
   >>> emarti = wx.datasets.load_mara("Emarti")
   >>> bridge.columns.tolist(), len(bridge)
   (['date', 'flow', 'turbidity'], 8207)
   >>> samples = wx.datasets.load_mara_samples()
   >>> samples.groupby("station")["concentration"].agg(["count", "median", "max"]).round()
                    count  median     max
   station
   Emarti              16   122.0  1285.0
   New Mara Bridge     28   329.0  2572.0

8,207 hours over three years and a half is about a quarter of the time. The sensors stopped often, as in most rivers. Keep this in mind for every total.

Fit the curve
-------------

.. code-block:: pycon

   >>> curve = wx.TurbidityCurve().fit(samples)
   >>> curve.method_, round(curve.factor_, 2), round(curve.error_factor_, 1)
   ('linear', 0.96, 1.3)

.. figure:: /images/tutorials/mara/curve.png
   :alt: The 44 samples and the straight line, and the error of each sample.
   :align: center
   :width: 100%

   ``curve.plot()``. One line serves both stations. The band shows how far a new sample can be from it.

1 NTU is 0.96 mg/L here. The paper found 0.95. WATex tried a power law too, on samples that the curve had not seen, and it was not better.

The usual error is a factor of 1.3 for one sample: 100 mg/L is often between 76 and 131. This error is smaller for a whole year, where the errors of many hours cancel.

Apply it
--------

.. code-block:: pycon

   >>> bridge = curve.transform(bridge)
   >>> emarti = curve.transform(emarti)
   >>> int((bridge["turbidity"] > samples["turbidity"].max()).sum())
   181

During 181 hours, the water was more turbid than the dirtiest sample. The line is only extended there, and these are the hours of the largest floods.

.. tip::

   Take samples during floods, even only a few. Ten bottles of clear water say almost nothing about the hours that carry the soil.
