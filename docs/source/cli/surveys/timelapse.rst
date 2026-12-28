.. _cli-timelapse:

watex timelapse: changes between dates
======================================

.. rst-class:: wx-app-lead

Find what changed under a line between two dates or more.

First run
---------

.. code-block:: console

   $ watex example timelapse march.csv --date March
   Written: march.csv
   $ watex example timelapse july.csv --date July
   Written: july.csv
   $ watex timelapse March=march.csv July=july.csv --figure change.png
   Time-lapse resistivity
     n_dates  2
     n_data   378
     misfit   1.004 %
   Written: change.png

The example is **simulated**. Water enters the ground between 60 and 80 m, down to 12 m in July,
and lowers the resistivity there by 40%.

.. figure:: /images/cli/timelapse_change.png
   :alt: Section of the change in July, with one zone that became more conductive.
   :align: center
   :width: 100%

   Change since March. The zone is at the right place, and its change is right near the surface. Its base is not: the change fades slowly between 9 and 20 m, because a line sees less at depth.

What the command does
---------------------

1. It keeps the measurements that all the dates have, with the same four electrodes.
2. It finds the section of the first date, as :ref:`watex ert <cli-ert>` does.
3. For each other date, it uses the ratio of each measurement to that of the first date. An error that comes back
   each time, such as a badly placed electrode, disappears in this ratio.
4. It finds what must change in the ground to explain these ratios, and leaves the rest as it was.

This is why the change is better known than each section.

The files
---------

Each file is one survey of the same line, with the same columns as for :ref:`watex ert <cli-ert>`. Write the
date before the file, with ``=`` between them. The first one is the reference. Without a date,
the name of the file is used.

The electrodes must stay at the same places. WATex compares the measurements that all the dates have.

What the errors can explain
---------------------------

``--view clear`` hides the changes that the errors of the measurements can explain. Use it before you
say that something moved. Here nothing else changed, so both figures are the same:

.. code-block:: console

   $ watex timelapse March=march.csv July=july.csv --view clear --figure clear.png --table changes.csv
   Time-lapse resistivity
     n_dates  2
     n_data   378
     misfit   1.004 %
   Written: changes.csv
   Written: clear.png

.. figure:: /images/cli/timelapse_clear.png
   :alt: The same section, where only the wet zone is coloured.
   :align: center
   :width: 100%

   Only the clear changes.

``--change-error`` is the usual error of a change. Give a larger one when the electrodes were
planted again between the dates.

Three dates or more
-------------------

Add the dates in their order. The figure has one view for each, and all of them are compared with the first one:

.. code-block:: console

   $ watex example timelapse may.csv --date May
   Written: may.csv
   $ watex timelapse March=march.csv May=may.csv July=july.csv --figure season.png
   Time-lapse resistivity
     n_dates  3
     n_data   378
     misfit   1.004 %
   Written: season.png

.. figure:: /images/cli/timelapse_season.png
   :alt: Two sections of change, May and July, with a zone that grows.
   :align: center
   :width: 100%

   The water in May, then in July, against March.

Polarization and temperature
----------------------------

``--ip`` follows the chargeability or the phase too, if the files have one. ``--view ip_change`` draws it. ``--temperatures heat.csv`` takes away the effect of the season: a table with ``date``, ``depth`` (m) and
``temperature`` (°C), where the dates are those written before the files. See :ref:`guide-monitoring-landfill`.

Error of the change
-------------------

The error of a change is smaller than that of one survey, because a part of the errors disappears. The default is 1%. If the
electrodes were planted again, 3 to 5% is safer. Only strong changes then stay clear:

.. code-block:: console

   $ watex timelapse March=march.csv July=july.csv --change-error 0.05 --view clear --figure careful.png
   Time-lapse resistivity
     n_dates  2
     n_data   378
     misfit   4.796 %
   Written: careful.png

.. figure:: /images/cli/timelapse_careful.png
   :alt: The clear change with an error of 5 percent.
   :align: center
   :width: 100%

   With an error of 5%, the change is weaker, and its base goes even deeper than before.

A misfit close to ``--change-error``, as in both examples, means that the changes are explained as well as this error
allows.

What a change means
-------------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Change
     - Possible reason
   * - The resistivity falls
     - More water, saltier water, or a warmer ground
   * - The resistivity rises
     - A drier ground, fresher water, or frost
   * - A fall with a rise around it
     - Often an effect of the calculation. Look at ``--view clear`` before you explain the rise.

A percentage of the resistivity is not a percentage of water. :ref:`guide-petrophysics` goes from one to the other.

The table of changes
--------------------

``--table`` has one row for each block, with ``x``, ``depth``, ``elevation`` and one column for each date after the
first. The values are changes in %: -40 means 40% lower than at the first date.

Options
-------

.. cli-options:: timelapse

The same in Python
------------------

.. code-block:: python

   import watex as wx

   lapse = wx.TimeLapse(change_error=0.01)
   lapse.fit({"March": "march.csv", "July": "july.csv"})
   print(lapse.summary())
   lapse.plot("July")
   lapse.changes_        # the table of changes

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``give two files or more, with different dates``
     - Two files have the same date, or there is only one file.
   * - A change everywhere near the surface
     - Rain or a dry season changes the whole surface. Compare the same season.

.. seealso::

   :ref:`guide-monitoring` explains the method, and :ref:`guide-monitoring-plan` how to plan the dates.
