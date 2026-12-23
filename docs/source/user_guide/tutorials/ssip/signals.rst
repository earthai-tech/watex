.. _tutorial-ssip-signals:

Quality of the signals
======================

A phase of 20 mrad is a delay of three thousandths of a turn. Before such a small number is trusted, three questions need an answer: is the sign of the current right, is the error known, and does the same place give the same value on another
day?

Sign of the current
-------------------

Close to A, the ground cannot change the sign of a voltage: the potential always falls away from the current. So the nearest voltages of each recording tell if the current was recorded with the right sign.

.. figure:: /images/tutorials/ssip/polarity.png
   :alt: Sign of the nearest voltages for each position of the current, on L22 and L24.
   :align: center
   :width: 90%

   L22 is right everywhere, except for a few weak voltages at the ends. On L24, all the recordings between 740 and 1100 m and between 1260 and 1660 m are opposite.

A whole group of neighbors is wrong, and not one place here and there. This is a cable or a clamp that was reversed for one or two days, not the ground. WATex turns these recordings back and names them:

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.processing import SpreadSpectrumProcessor
   >>> work = SpreadSpectrumProcessor().fit(wx.read_srs("L24/*.SRS"))  # doctest: +SKIP
   >>> print(work.fit_log_[2][:75])  # doctest: +SKIP
   The current was recorded with the opposite sign in 28 of the 68 shots, and

L26 has 24 such recordings out of 83. Without this step, the measurements of these days are lost, or they become very strong false anomalies.

Errors from the repeats
-----------------------

The signal is a sequence of 16 seconds, repeated about 30 times at each place. The repeats give an error for each measurement:

.. code-block:: pycon

   >>> import pandas as pd
   >>> work = SpreadSpectrumProcessor().fit(wx.read_srs("L22/*.SRS"))  # doctest: +SKIP
   >>> table = work.table_  # doctest: +SKIP
   >>> away = (table[["m", "n"]].mean(axis=1) - table["a"]).abs()  # doctest: +SKIP
   >>> group = pd.cut(away, [0, 200, 500, 1000, 1500, 3500])  # doctest: +SKIP
   >>> columns = ["error", "phase", "phase_error"]  # doctest: +SKIP
   >>> table.groupby(group, observed=True)[columns].median().round(3)  # doctest: +SKIP
                 error   phase  phase_error
   (0, 200]      0.000 -13.567        0.449
   (200, 500]    0.001 -21.007        0.953
   (500, 1000]   0.002 -21.732        2.516
   (1000, 1500]  0.004 -19.790        6.899
   (1500, 3500]  0.012 -19.596       21.082

Up to 1000 m, the phase is almost ten times larger than its error. Beyond 1500 m, the error is as large as the phase: these measurements
say something about the resistivity, and very little about the polarization. The paper gave the same smallest error, 10 mV/V, to all of them. Here each one has its own.

WATex left out 74 measurements of L22 because their noise is larger than their signal, or because their sign is not possible. Thirteen have an impossible sign, and nine of these share one pair of electrodes, at 400 and 440 m.

The same place, measured twice
------------------------------

The errors above come from repeats of the same hour. The checks were recorded separately, so they also see what changes from one recording to the next:

.. figure:: /images/tutorials/ssip/repeats.png
   :alt: Difference between two recordings of the same place, against the distance.
   :align: center
   :width: 65%

   Difference between two recordings of the same place, for six places of A. The black line is the usual error of L22.

Most points are below the line, so the errors are honest. Up to 300 m, the two phases agree within about 0.3 mrad, and up to 700 m within about 1.5 mrad.

What the signals do not say
---------------------------

A small error means that the measurement repeats well. It does not mean that it comes from the ground. The cables repeat very well too, and they are the subject of the next page.

Next: :doc:`cables`.
