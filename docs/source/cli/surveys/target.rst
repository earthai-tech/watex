.. _cli-target:

watex target: leachate from two properties
==========================================

.. rst-class:: wx-app-lead

Find leachate, or another target, from the resistivity and the polarization together. It leaves out the clay that conducts as well but is less polarized.

First run
---------

.. code-block:: console

   $ watex example target line.csv
   Written: line.csv
   $ watex target line.csv --view all --figure leachate.png --table zones.csv
   Target on a section
     n_points  602
     n_found   46
     n_zones   1
     share     7.641 %
     (note: The section was found with the usual settings of IP, with a misfit of
      3.0 %. Give a fitted IP to choose them. Usual limits of leachate:
      resistivity below 10 ohm.m and chargeability above 10 mV/V. Change them for
      your site.)
   line  x_from  x_to  depth_from  depth_to  points  score  resistivity  chargeability
   line   41.25 73.75        6.38     17.66      46   0.85         5.28          32.32
   Written: zones.csv
   Written: leachate.png

The example is **simulated**: leachate between 40 and 75 m, clay between 110 and 145 m and metal between 175 and 200 m, in 18 m of waste.

.. figure:: /images/cli/target_leachate.png
   :alt: Resistivity, polarization, and the score with one zone.
   :align: center
   :width: 100%

   The clay is only in the first section, and the metal only in the second one. The leachate is in both.

What the command does
---------------------

1. It finds the section of the resistivity and of the polarization, as :ref:`watex ip <cli-ip>` does.
2. It gives each block a score from 0 to 1, from the limits of the target.
3. It joins the blocks above ``--threshold``, and prints the zones, the strongest first.

Your own limits
---------------

The usual limits are below 10 ohm.m and above 10 mV/V. Write the lowest and the highest value with a comma. An empty one is no limit:

.. code-block:: console

   $ watex target line.csv --resistivity ,8 --polarization 15,
   Target on a section
     n_points  602
     n_found   34
     n_zones   1
     share     5.648 %
     (note: The section was found with the usual settings of IP, with a misfit of
      3.0 %. Give a fitted IP to choose them.)
   line  x_from  x_to  depth_from  depth_to  points  score  resistivity  chargeability
   line   41.25 71.25        9.33     17.66      34   0.86         4.37          36.69

With wells
----------

A table of wells replaces the limits. It has one row for each part of a well, with ``x``, ``top``, ``bottom`` and ``target``: 1 where the leachate is, 0 where it is not.

.. code-block:: console

   $ watex example target wells.csv --part wells
   Written: wells.csv
   $ watex target line.csv --wells wells.csv
   Target on a section
     n_points  602
     n_found   47
     n_zones   1
     share     7.807 %
     (note: The section was found with the usual settings of IP, with a misfit of
      3.0 %. Give a fitted IP to choose them. 11 % of the blocks look like
      nothing that a well met, so they are not decided. See `known`.)
   line  x_from  x_to  depth_from  depth_to  points  score  resistivity  chargeability
   line   36.25 76.25        6.38     13.03      47   0.87          6.1          24.89
   Each well, predicted by the others:
         points  real  found  false_alarms  not_decided  right  right_resistivity
   well
   P1        14     6      6             1            1   93.0               86.0
   P2        14     6      6             2            0   86.0               86.0
   P3         7     0      0             0            3  100.0               43.0
   P4        14     0      0             0            0  100.0              100.0

The last table hides each well in turn, and the others predict it. ``found`` counts the blocks with leachate that they find, and ``false_alarms`` those where they are wrong.

Options
-------

.. cli-options:: target

The same in Python
------------------

.. code-block:: python

   import watex as wx

   ip = wx.IP().fit("line.csv")
   found = wx.TargetSection().fit(ip, wells="wells.csv")
   print(found.summary())
   found.zones_          # the zones
   found.check_wells()   # each well, predicted by the others
   found.plot("all")

Several lines at once need Python: see :ref:`guide-target`.

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``... need a chargeability, and these data have only a resistivity``
     - Measure the IP, or give ``--resistivity`` alone. Clay then looks like leachate.
   * - ``No block belongs to the target``
     - Look at the two sections with ``--view all``, and change the limits.
   * - ``... of the blocks look like nothing that a well met``
     - The wells do not cover all the kinds of ground. Look at the crosses on the figure.

.. seealso::

   :ref:`guide-target` explains the method, its test on 48 landfills and its limits.
