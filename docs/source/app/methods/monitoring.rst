.. _app-monitoring:

Monitoring: a dam in time
=========================

Measure the same line each week or each month. SBC shows where the ground changed, and raises an **alarm** when a zone leaves its
usual range. It is made for a dam, a tailings storage or a landfill.

.. figure:: /images/app/monitoring_window.png
   :alt: SBC with the change of a dam, its zones, and two zones in alarm.
   :align: center
   :width: 100%
   :figclass: wx-window

   The simulated dam of the examples. Water leaks between 48 and 57 m, and the two zones around it are in alarm.

.. warning::

   An alarm does not prove a leak, and no alarm does not prove that there is none. SBC helps the inspection of the dam and does not
   replace it.

First time
----------

#. Open the measurements of all the dates, one file for each. Put the date in the name of the file, such as ``dam 2026-12-15.dat``.
#. Press **Monitor**. Read the dates in the table below the figure, and correct them if necessary.
#. In the settings, write the **zones to watch**: the foot of the dam, a pipe, an old crack.
#. Write how many of the first dates are normal. Take 10 or more, and a complete year when you have it.
#. Press **Follow the changes** (F5).

``File > Examples > Simulated dam with a leak`` has 14 months, to try it now.

Each month after
----------------

#. Open your project and its monitoring.
#. Press **Open new dates...**, and choose the new file.
#. Press **Follow the changes** (F5). Only the new date is calculated.
#. Press **Write the report...**, print it, check it and sign it.

What the states ask you to do
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - State
     - What it means
     - What to do
   * - Learning
     - One of the first dates, that teach what is usual
     - Check that the dam has no problem at these dates
   * - Normal
     - Inside of the usual range
     - Continue
   * - To watch
     - Outside once
     - Check the electrodes, and measure again soon
   * - Alarm
     - Outside two times in a row
     - Go and see the place. Read the piezometers. Tell the engineer

The tab **Interpretation** has the usual range of each zone. A change inside of it raises no alarm, so this range is also the smallest leak that
you can see. *Measured* is the part of the zone that the line reaches: under 50%, move the zone or use a longer line.

Rain and temperature
--------------------

They change all the line at the same time. SBC takes away what the rest of the line does at the same depth, and keeps what only the zone does.

.. figure:: /images/app/monitoring_history.png
   :alt: The history of two zones without a leak, inside of their usual range.
   :align: center
   :width: 90%

   *History of all the zones*. The green band is the usual range.

In a season, the temperature alone can move the resistivity by a third near the surface. Since 0.44, **Temperature of the ground** takes this
effect away: write the mean of the year and its swing, or read the table of a probe with ``date``, ``depth`` and ``temperature``.

If all the dam can change at the same time, such as when the water behind it rises, choose *Itself only* in **Compare with**.

Polarization
------------

When all the dates have the IP, SBC follows it too. **Watch the** chooses what raises the alarms. For new leachate in a :ref:`landfill
<app-landfill>`, take the polarization and look for a rise.

Settings
--------

.. sbc-settings:: Monitoring

What SBC does not do
--------------------

- It does not measure alone. You bring the file of each date.
- It does not see a leak that is small, deep, or already there at the first dates.
- If an electrode moves, start a new monitoring.
- It was tested on two years of real measurements without a leak, and on leaks that we added in them: :ref:`guide-monitoring-alarms` has the results.
  A real leak in a dam has not been compared yet.

An SBC before 0.40 does not open a project that has a monitoring, and one before 0.44 does not open it with the polarization or the
temperature.
