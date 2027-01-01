.. _cli-service-cost:

watex service-cost: price of a cubic metre
==========================================

.. rst-class:: wx-app-lead

Find the flow that covers the costs of a water service, and the chance of a loss.

First run
---------

The table has one line for each income and cost, with its range. ``--load`` is the part of the capacity that is used, in a bad, a usual and a good year:

.. code-block:: console

   $ watex example mine-water mine
   Written: 4 files in mine
   $ watex service-cost mine/costs.csv --capacity 700 --load 0.5,0.8,1 --figure cost.png
   Cost of a water service
     result       1.36e+07 per year
     low          -9.931e+06 per year
     high         1.783e+07 per year
     loss_chance  0.3463
     cost         433.5 per m3
     break_even   411 m3/day
         name       kind basis     amount        low        high  share  life      yearly
   water sold     income    m3        500        450         520      1       102,000,000
    chemicals       cost    m3        190        150         260      1       -38,800,000
       energy       cost    m3         60         45          90      1       -12,300,000
        staff       cost  year 24,000,000 22,000,000  30,000,000      1       -24,000,000
     analyses       cost  year  6,000,000  5,000,000   9,000,000      1        -6,000,000
        plant investment  year 90,000,000 80,000,000 130,000,000      1    12  -7,500,000
   Result of the year at the two ends of each range:
                name        low       high
   load of the plant -5,560,000 26,400,000
           chemicals 21,800,000   -708,000
          water sold  3,380,000 17,700,000
              energy 16,700,000  7,470,000
               staff 15,600,000  7,600,000
               plant 14,400,000 10,300,000
            analyses 14,600,000 10,600,000
   Written: cost.png

.. figure:: /images/cli/service_cost_cost.png
   :alt: Result of the year for each flow, with its range.
   :align: center
   :width: 85%

   The flow that covers the costs, and the flow that is expected.

Without any range, WATex cannot give a chance, and it says so.

Options
-------

.. cli-options:: service-cost

The same in Python
------------------

.. code-block:: python

   import watex as wx

   cost = wx.ServiceCost(700, load=(0.5, 0.8, 1)).fit("mine/costs.csv")
   cost.price("water sold")

.. seealso::

   :ref:`guide-service-cost` explains the ranges and the loan.
