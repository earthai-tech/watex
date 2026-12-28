.. _tutorial-chaling-proposal:

Proposal for the repair team
============================

The client asked one question: where is the leak? This page gives the answer that the data allow, with its place on the ground
and what remains unknown.

Place of the trough
-------------------

Find the lowest resistivity between 16 and 27 m on each of the 2000 lines, and its station:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> sections = pd.read_csv("sections.csv")
   >>> deep = sections[sections["depth"].between(16, 27)]
   >>> rows = {}
   >>> for name in [f"G20{n}0" for n in range(7)]:
   ...     one = deep[(deep["line"] == name) & deep["x"].between(80, 240)]
   ...     log = np.log(one["resistivity"]).groupby(one["x"]).mean()
   ...     log = log.rolling(5, center=True).mean()
   ...     x = log.idxmin()
   ...     rows[name] = {
   ...         "station (m)": round(x),
   ...         "resistivity": round(np.exp(log.min()), 1),
   ...     }
   >>> trough = pd.DataFrame(rows).T
   >>> print(trough.round(1).to_string())
          station (m)  resistivity
   G2000        179.0          2.1
   G2010        171.0          1.0
   G2020        176.0          0.7
   G2030        201.0         16.7
   G2040        199.0          3.8
   G2050        189.0          2.6
   G2060        186.0          1.5

The team can find these stations with a tape along the lines. For a GPS, take the place between the two ends of the line, then change it to CGCS2000 and to degrees, as in
:doc:`survey_files`.

.. figure:: /images/tutorials/chaling/decision.png
   :alt: Map of the trough with the point to check first.
   :align: center
   :width: 85%

   The trough of the 2000 lines, the two zones of the report, and the first point to check, on a satellite image.

Ranking
-------

.. list-table::
   :header-rows: 1
   :widths: 8 26 38 28

   * - Rank
     - Place
     - Evidence
     - What is not known
   * - 1
     - G2010, station 175 (and G2000 beside it)
     - Very conductive down to about 25 m, needed by the data, most clearly on G2000, and continued on the next lines
     - Leak, or an old valley full of waste
   * - 2
     - Zone 1 of the report, G3000 to G3030, 115 to 145 m
     - Seen by Res2dinv and by the electromagnetic lines; our test can't confirm it
     - If the rock is really conductive
   * - 3
     - G3000, 100 to 120 m
     - The limit goes down to 38 m, on one line
     - If it is only thicker waste

What to do, in this order
-------------------------

1. **Compare with the plans.** If the bottom of the landfill has a valley along the trough, the first target loses most of its interest.
2. **Look at the water.** The brown water came from the drain under the dam. Test the drain and the monitoring wells for ammonia and for conductivity, upstream and downstream.
3. **Measure again on G2010 and G3010**, with a dipole-dipole array and chargeability. Dipole-dipole sees
   narrow vertical bodies better than Wenner, and with the chargeability, :ref:`TargetSection <guide-target>` can separate the leachate
   from a clay that is less polarized.
4. **Dig at the first point**, down to the drainage layer, and look at the membrane.
5. **Repeat a few lines after the repair**, with the same electrodes, and compare them with :class:`~watex.TimeLapse`.

.. warning::

   Do not drill through the waste to check a leak. A borehole that crosses the membrane makes a new one. The survey report gives the same advice: dig with light
   machines, and stop at the drainage layer.

What this study does not say
----------------------------

- The report puts the leaks at 10 to 17 m. A resistivity section can't show a hole in a membrane, only the ground that became
  conductive around it.
- The relief was not used. The lines are almost flat on the waste, but their ends climb the hills, so these parts of the sections are less exact.
- The places are good to about 10 m, because of the change from Xi'an 1980 to CGCS2000. A GPS brings the team near the point. Then find it with a tape
  along G2010.
- The ranking is a proposal and not a result. It was written before the comparison with the excavation, on the next page.

Complete script
---------------

:download:`study_chaling.py </../scripts/study_chaling.py>` does the whole study, in about 5 minutes on four processors. For your own lines, write a ``positions.csv`` with the same
columns, and change the tests at the top of the script.

Next: :doc:`excavation`.
