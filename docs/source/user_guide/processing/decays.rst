.. _guide-processing-decays:

IP decay curves
===============

After the current stops, the voltage does not fall to zero at once. The instrument measures it in several windows of time, one after the
other: this is the decay curve. The chargeability of a file is only the mean of these windows, so it hides two problems that the
curve shows:

- **a poor contact or noise**: the curve goes up and down, and does not fall smoothly;
- **the coupling between the cables**: the first windows are too high, during a few tens of milliseconds.

.. figure:: /images/user_guide/processing_decays.png
   :alt: Decay curves with irregular ones in another color, and the chargeability before and after the two steps.
   :align: center
   :width: 100%

   Simulated line of 378 measurements, with 15 poor contacts and a coupling of the cables. Left: the curves. Right: the
   chargeability against the true value, before and after the two steps of this page.

Read the curves
---------------

:func:`~watex.read_ert` takes the windows of a Syscal from its ``.bin`` file, or from the ``.binx`` file of Prosys III. The text that Prosys exports is read without them. In
a table, name the columns with the start and the end of each window in milliseconds, such as ``decay_60_100``, in mV/V:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=20)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> m = mesh.fill(6)
   >>> m[mesh.box(x=(40, 60), depth=(3, 12))] = 50
   >>> ground = wx.Ground2D(mesh, mesh.fill(300), chargeability=m)
   >>> table = ground.simulate(plan, random_state=0).to_frame()
   >>> ends = np.arange(60, 460, 40)
   >>> random = np.random.default_rng(0)
   >>> for end in ends:
   ...     noise = random.normal(0, 0.02, len(table))
   ...     decay = table["chargeability"] * (end / 200) ** -0.4
   ...     table[f"decay_{end - 40}_{end}"] = decay * (1 + noise)
   >>> table.loc[7, "decay_140_180"] *= -3
   >>> data = wx.DataProcessor().fit(wx.read_ert(table))

They stay with the measurements in all the steps, and in the projects of SBC.

Look at them
------------

.. code-block:: pycon

   >>> stats = wx.DataStatistics().fit(data)
   >>> axes = stats.plot("decays")
   >>> windows = stats.table("decay_windows")
   >>> list(windows)
   ['start_ms', 'end_ms', 'chargeability', 'noise', 'noise_percent']

``decays`` draws one curve for each measurement, divided by its mean to compare the shapes. ``relative=False`` keeps the mV/V. The table
gives the noise of each window. The last windows are often the noisiest, because little voltage is left.

Clean them
----------

.. code-block:: pycon

   >>> data = data.apply("decay_shape").apply("decay_window", start=100)
   >>> for note in data.history_["note"]:
   ...     print(note)
   1 irregular curve(s) rejected. 0 rising or negative curve(s) rejected.
   The chargeability is the mean of 8 window(s), from 100 to 420 ms.
   >>> ip = wx.IP().fit(data.data_)

- ``decay_shape`` compares each curve with a smooth one, and rejects it when the usual distance is more than 10% of the curve. A steep
  start is smooth, so the coupling alone does not reject a curve if there are 8 windows or more. The resistivity goes too.
- ``decay_window`` calculates the chargeability again from the windows between ``start`` and ``end`` (ms).

.. _guide-processing-ip-errors:

Keep the resistivity of a poor chargeability
--------------------------------------------

The IP signal is a small part of the voltage, so it is often poor where the resistivity is still good. ``decay_shape`` rejects both. When
many curves are irregular, give each chargeability its own error instead, then join the repeats:

.. code-block:: pycon

   >>> data = wx.DataProcessor().fit(wx.read_ert(table))
   >>> data = data.apply("ip_errors").apply("average_repeats")
   >>> "chargeability_error" in data.data_.data
   True
   >>> ip = wx.IP().fit(data.data_)

- ``ip_errors`` finds the error of each value (mV/V) from the scatter of its curve. All the measurements stay.
- ``average_repeats`` then gives less weight to the poor repeats.
- :class:`~watex.IP` follows the good values, and the poor ones count little.

This was compared on 12 simulated lines of 30 electrodes, each measured three times, with a polarized body. The numbers are the usual
ratio between the chargeability found and the true one (1 is perfect):

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Noise of the IP
     - Repeats joined only
     - ``decay_shape``
     - ``ip_errors``
   * - Low
     - 1.12
     - 1.07
     - 1.08
   * - Medium
     - 1.13
     - 1.11
     - 1.08
   * - High
     - 1.45
     - 1.15
     - 1.08

With a high noise, ``decay_shape`` also rejected 40 % of the resistivities.

A noisy line can still give a few blocks with an impossible chargeability. ``ip.fit_log_`` then says so: give the highest value that you
expect with ``settings={"ip_bounds": (0, 60)}``. If the misfit hardly changes, the strong values were not in the data.

.. note::

   With IP, the deviation that a Syscal writes in its ``.bin`` file is that of the chargeability (``ip_deviation``, in mV/V). A large one
   does not say that the resistivity is poor.

How well the steps work
-----------------------

On the line of the figure, ``decay_shape`` rejected the 15 poor contacts and no other measurement. The largest error of the
chargeability fell from 10.4 to 1.4 mV/V, and to 0.2 mV/V without the windows before 80 ms.

.. important::

   A chargeability depends on its windows: later windows give a smaller value on the same ground. Use the same ones for all the lines
   that you compare, and write them in the report.

In SBC, the two steps are in the window of the :ref:`data processing <app-processing>`, and the figure is in the :ref:`statistics
<app-statistics>`. They appear when the file has the curves.

.. code-dropdown:: /../scripts/generate_user_guide_processing_decays.py
   :language: python
   :title: View the script of the figure on this page
