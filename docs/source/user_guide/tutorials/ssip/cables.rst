.. _tutorial-ssip-cables:

Effect of the cables
====================

The current cable is several kilometers long. The changing current in it makes a voltage in the ground and in the other cables, without passing through the rock: this is the
:term:`coupling`. It also gives a phase, and at long distances this phase is much larger than that of the rock.

One near and one far measurement
--------------------------------

The two effects change with the frequency in different ways. Over the narrow band of this survey, the phase of the rock is nearly constant. The coupling is zero at zero frequency, and grows:

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.processing import SpreadSpectrumProcessor
   >>> work = SpreadSpectrumProcessor().fit(wx.read_srs("L22/*.SRS"))  # doctest: +SKIP
   >>> ax = work.plot(a=540, m=640)  # doctest: +SKIP
   >>> ax = work.plot(a=2260, m=400)  # doctest: +SKIP

.. figure:: /images/tutorials/ssip/near_and_far.png
   :alt: Phase against frequency, 120 m and 1840 m from the current.
   :align: center
   :width: 90%

   Left, 120 m from the current: the rock gives 12 mrad, and the cables add 3 mrad at 1 Hz. Right, 1840 m away: the cables give more than 400 mrad, of the opposite sign.

On the left, a careless reading at 1 Hz is wrong by a quarter. On the right, it is wrong by a factor of twenty, and the rock is lost: WATex finds a phase of 12 ± 18 mrad, which is the same as "not known".

All the measurements
--------------------

.. figure:: /images/tutorials/ssip/cables.png
   :alt: Size of the coupling against distance, for the two sides of the current electrode.
   :align: center
   :width: 95%

   Size of the coupling at 1 Hz, with its usual value for each line. Left, A is at a smaller distance along the line than the voltage. Right, A is on the other side. The band is the usual phase of the ground.

- Below 500 m, the coupling is smaller than the phase of the ground.
- With A before the voltages, it stays near 30 mrad, even at 2 km.
- With A after them, it grows to 1000 mrad, fifty times the ground.
- The three lines give the same curves, although they were measured on different days. So this is a property of the layout, and not an accident.

The difference between the two sides probably comes from the way the current cable was laid: on one side it ran along the potential electrodes, on the other side it did not. The field book can confirm it.

.. tip::

   On your own survey, lay the current cable away from the line of the potential electrodes, and measure some places from both sides. This costs a few
   hours, and no processing can replace it.

What the correction does
------------------------

WATex fits the resistance, the phase of the rock and two terms of coupling on each measurement, and gives the rest of the program only the rock. ``remove_coupling=False`` leaves the coupling in. Do it once to see what it changes:

.. code-block:: pycon

   >>> raw = wx.SSIP(remove_coupling=False).fit("L22/*.SRS", topography="L22_ground.csv")  # doctest: +SKIP

.. figure:: /images/tutorials/ssip/correction.png
   :alt: Phase section of L22 with and without the correction of the cables.
   :align: center
   :width: 90%

   The same recordings, inverted with the coupling (top) and without it (bottom). The colors are the same.

The section with the coupling has strong zones that pass 60 mrad near 1000, 1250, 1400 and 1750 m, and nothing at all below 400 m. They look like convincing targets. But they do not even explain
the measurements: the misfit of the phase is 13.7 mrad, against 2.1 mrad after the correction. The resistivity section is the same in both cases, so it gives no warning.

What the correction does not do
-------------------------------

- The correction of a very large effect leaves an error. This error is in ``phase_error``, so the far measurements count little in the sections.
- The four frequency groups of a commercial program, F1 to F4, are not four independent measurements of the rock. With a band of 0.8 decade, WATex gives one phase, and no
  relaxation time.

Next: :doc:`sections`.
