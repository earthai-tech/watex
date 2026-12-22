.. _guide-ssip:

Spread-spectrum induced polarization (SSIP)
===========================================

To measure many frequencies one after the other takes hours. Spread-spectrum
instruments send one signal that holds them all. :class:`~watex.SSIP` starts
from the recordings (``.SRS`` files) and does what comes before the inversion:

.. code-block:: pycon

   >>> ssip = wx.SSIP().fit("line1/*.SRS")  # doctest: +SKIP
   >>> ssip.processor_.table_  # doctest: +SKIP
   >>> ssip.plot_signal(a=540, m=860)  # doctest: +SKIP

It compares the voltage with the current at each frequency, takes the errors
from the repeats of the signal, and removes the :term:`coupling` between the
cables. The table holds one resistance and one phase for each measurement, with
their errors. ``plot_signal`` shows one of them, and how much of its phase came
from the cables. :ref:`guide-ssip-cables` follows a whole line, with and without the
correction.

For another instrument, :func:`watex.processing.shot_from_signals` makes the same
spectra from the recorded currents and voltages.

.. warning::

   The coupling between the cables grows with the frequency and with the length
   of the line. For long lines it can be larger than the signal of the ground,
   and no correction is perfect. Measure some points twice, and trust the short
   distances first.

Go further
----------

.. toctree::
   :maxdepth: 1

   ssip_cables
