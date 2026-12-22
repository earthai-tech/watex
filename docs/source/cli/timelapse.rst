.. _cli-timelapse:

watex timelapse
===============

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
     misfit   1.012 %
   Written: change.png

The example is **simulated**. Water enters the ground between 60 and 80 m, down to 12 m in July,
and lowers the resistivity there by 40%.

.. figure:: /images/cli/timelapse_change.png
   :alt: Section of the change in July, with one zone that became more conductive.
   :align: center
   :width: 100%

   Change since March. The zone is at the right place, and its change is right near the surface. Its base is not: the change fades slowly between 9 and 20 m, because a line sees less at depth.

The files
---------

Each file is one survey of the same line, with the same columns as for :ref:`cli-ert`. Write the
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
     misfit   1.012 %
   Written: changes.csv
   Written: clear.png

.. figure:: /images/cli/timelapse_clear.png
   :alt: The same section, where only the wet zone is coloured.
   :align: center
   :width: 100%

   Only the clear changes.

``--change-error`` is the usual error of a change. Give a larger one when the electrodes were
planted again between the dates.

Options
-------

.. cli-options:: timelapse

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
