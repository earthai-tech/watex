.. _cli-station-power:

watex station-power: battery and panel
======================================

.. rst-class:: wx-app-lead

Find if the battery and the solar panel of a station are large enough.

First run
---------

The table has one line for each part: its voltage, its current in mA, how many seconds it works, and when:

.. code-block:: console

   $ watex example station st
   Written: 7 files in st
   $ watex station-power st/parts.csv --battery 22 --panel 6 --figure power.png
   Energy of a station
     daily           1.008 Wh
     lasts           17.46 days
     battery_needed  6.299 Wh
     panel_needed    0.36 W
     enough          True
     (note: The part 'probes' takes 48 % of the energy.)
           name  volts  current  seconds     per  daily  share
   board asleep    3.7      0.5           always 0.0444   4.41
    board awake    3.7       60       40 measure  0.237   23.5
         probes      5      120       30 measure   0.48   47.6
        network    3.7      250       40 message  0.247   24.5
   Written: power.png

.. figure:: /images/cli/station_power_power.png
   :alt: Share of each part in the energy of a day.
   :align: center
   :width: 85%

   The part to improve first is the longest bar.

With a smaller battery, or a measurement every minute:

.. code-block:: console

   $ watex station-power st/parts.csv --battery 10 --panel 6 --every 1min
   Energy of a station
     daily           11.04 Wh
     lasts           0.7244 days
     battery_needed  69.02 Wh
     panel_needed    3.944 W
     enough          False
     (note: The battery lasts 0.7 days without sun, and you asked for 5. The part
      'probes' takes 65 % of the energy.)
           name  volts  current  seconds     per  daily  share
   board asleep    3.7      0.5           always 0.0444  0.402
    board awake    3.7       60       40 measure   3.55   32.2
         probes      5      120       30 measure    7.2   65.2
        network    3.7      250       40 message  0.247   2.23

Options
-------

.. cli-options:: station-power

The same in Python
------------------

.. code-block:: python

   import watex as wx

   power = wx.StationPower(battery=22, panel=6).fit("st/parts.csv")
   power.lasts_

.. seealso::

   :ref:`guide-station-power` also gives the cost of a station.
