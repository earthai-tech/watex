.. _app-landfill:

Landfill: leachate and water
============================

Leachate, clay and wet ground all have a low resistivity. SBC reads the **polarization** too, to tell them apart, then estimates how much water
the waste holds. :ref:`guide-target` and :ref:`guide-water-content` explain the methods.

.. figure:: /images/app/landfill_window.png
   :alt: SBC with the resistivity, the polarization and the leachate of a landfill, and the zone in a table.
   :align: center
   :width: 100%
   :figclass: wx-window

   The simulated landfill of the examples. The resistivity is low at two places. Only the left one is also polarized: it is the leachate. The
   right one is a clay.

.. note::

   Measure the **IP** with the resistivity. Without it, SBC can not tell leachate from clay, and says so.

Find the leachate
-----------------

#. Open the line and press **Invert**. Check the :ref:`misfits <app-ert>` first.
#. In the settings, go to **Leachate, for a landfill** and press **Show the leachate**.
#. Read the zones in the tab **Interpretation**.

The black line is the border of the leachate. Usual leachate is under 10 ohm.m and over 10 mV/V. These limits change from one site to another:
write yours, and the figure changes at once.

``File > Examples > Simulated landfill`` is ready to try.

With wells
----------

Wells decide better than limits. Press **Read the wells...** and choose a table such as this one:

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 20 20

   * - site
     - x
     - top
     - bottom
     - target
   * - W1
     - 58
     - 0
     - 5
     - 0
   * - W1
     - 58
     - 5
     - 13
     - 1
   * - W2
     - 118
     - 0
     - 12
     - 0

``x`` is the distance along the line, ``top`` and ``bottom`` are depths (m), and ``target`` is 1 with leachate and 0 without. For a table with
several lines, add a column ``line`` with their names. Drill in the clay too: the wells must show both.

.. figure:: /images/app/landfill_wells.png
   :alt: The leachate learned from four wells, and its chance.
   :align: center
   :width: 95%

   Four wells, red where they met leachate, then the chance of the leachate. SBC does not decide at the small crosses, because no well met
   a ground like that.

With two wells or more, SBC hides each one in turn, and says in **Interpretation** if the others find what it met.

How sure is it
--------------

Many sections explain the same measurements. **Find the ranges** looks for 60 of them, in about one minute. Then you have:

- the **chance** of the leachate: the part of these sections that have it at each place;
- the **area** of the leachate, from low to high;
- a range of the water content that also holds the error of the section.

Press it again after each **Invert**.

Water in the waste
------------------

#. Measure the conductivity of the leachate with a meter. Its resistivity (ohm.m) is 10 000 divided by the µS/cm.
#. Write it in **Water content, for a landfill**, with the temperature of the ground.
#. Press **Show the water**.

.. figure:: /images/app/landfill_water.png
   :alt: The low end, the middle and the high end of the water content of the simulated landfill.
   :align: center
   :width: 95%

   The low end, the middle and the high end. The clay at the right looks full of water, because it conducts and is not polarized here: look at
   the leachate and at the wells before you read the water.

The range is wide, because the law of a waste is never well known. **Read the samples...** makes it smaller: a table with ``x``, ``depth`` (m) and
``water_content``, in percent of the **volume** and not of the weight.

In time
-------

Measure the same line again, and press **Monitor**. For a landfill, :ref:`app-monitoring` also has:

- **Follow**: the polarization with the resistivity;
- **Watch the**: what raises the alarms. New leachate often makes the polarization rise;
- **Temperature of the ground**: warm ground conducts better, and this looks like a leak.

.. figure:: /images/app/landfill_time.png
   :alt: The change of the polarization of a landfill in one year, with the zones in alarm.
   :align: center
   :width: 100%
   :figclass: wx-window

   ``File > Examples > Simulated landfill in time``: the leachate comes out at 78 m from November.

.. warning::

   - A clay that is as polarized as the leachate looks the same. Only a well can tell.
   - In some landfills all the waste is over 10 mV/V. Then this limit removes nothing: raise it, or read wells.
   - The leachate and the changes in time were tested on simulated landfills only. The water was compared with a published study of one real
     landfill: see :ref:`guide-water-content-real`. Take samples before any design.

Settings
--------

Leachate
^^^^^^^^

.. sbc-settings:: Leachate, for a landfill

Water content
^^^^^^^^^^^^^

.. sbc-settings:: Water content, for a landfill

An SBC before 0.44 does not open a project that uses these settings.
