.. _guide-probe-correction:

Water stations: Correct the probes
==================================

After two weeks in a river, mud and algae cover a probe. It still gives a value, and the value is wrong. At each visit, write four numbers:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Column
     - What to write
   * - ``before``
     - The probe in the river, when you arrive
   * - ``after``
     - The probe in the river, once it is clean
   * - ``standard``
     - The true value of a standard solution, such as pH 7.00
   * - ``reading``
     - What the clean probe shows in this solution

The first two give the dirt, and the last two the drift of the probe:

.. code-block:: pycon

   >>> import watex as wx
   >>> station = wx.simulate_station()
   >>> print(station.visits.head(3).to_string())
                    date      quantity  before   after  standard  reading
   0 2026-06-15 23:45:00     turbidity   36.50   27.90     100.0    96.30
   1 2026-06-15 23:45:00            ph    6.86    6.86       7.0     6.88
   2 2026-06-15 23:45:00  conductivity  171.00  195.00    1413.0  1413.00
   >>> probe = wx.ProbeCorrection().fit(station.records, station.visits)
   >>> columns = ["date", "quantity", "fouling", "drift", "total", "rating"]
   >>> print(probe.errors_[columns].iloc[[0, 6, 12]].round(3).to_string())
                     date      quantity  fouling  drift  total     rating
   0  2026-06-15 23:45:00     turbidity   -0.236  0.038 -0.197       poor
   6  2026-06-15 23:45:00            ph    0.000  0.120  0.120  excellent
   12 2026-06-15 23:45:00  conductivity    0.140  0.000  0.140       fair

At the first visit, the turbidity was 20 percent too high: 24 percent of dirt, less 4 percent of drift. ``total`` is what must be added to the probe, as a part of its value, or in its unit for
the pH, the temperature and the oxygen.

.. figure:: /images/user_guide/probe_correction.png
   :alt: Conductivity of the probe and after the correction, with the visits.
   :align: center
   :width: 95%

   ``probe.plot("conductivity")``. Between two visits, the error grows, then it returns to zero.

Is it better?
-------------

The true water of this station is known, so the error can be measured, in percent for the turbidity and the conductivity:

.. code-block:: pycon

   >>> true = station.truth.set_index("date")
   >>> for name in ("turbidity", "conductivity", "ph"):
   ...     errors = []
   ...     for table in (probe.data_, probe.corrected_):
   ...         error = (table.set_index("date")[name] - true[name]).abs()
   ...         if name != "ph":
   ...             error = 100 * error / true[name]
   ...         errors.append(round(float(error.median()), 2))
   ...     print(name, errors)
   turbidity [11.78, 2.17]
   conductivity [5.03, 0.39]
   ph [0.11, 0.02]

The usual error is five times smaller or more. The simulation has an error that grows at a constant rate, which is also what the correction supposes: a real probe will win less.

How good is the record
----------------------

``ratings_`` gives the percent of the values of each class, from the error before the correction:

.. code-block:: pycon

   >>> print(probe.ratings_.round(0).to_string())
                 excellent  good  fair  poor  removed  open
   quantity
   turbidity          22.0  22.0  21.0  35.0      0.0   0.0
   ph                 77.0  23.0   0.0   0.0      0.0   0.0
   conductivity       27.0  59.0  14.0   0.0      0.0   0.0

A third of the turbidity is ``"poor"``, more than 15 percent wrong, and only the correction makes it useful. Visit more often, or put a wiper on the probe.

.. list-table:: Classes of the :abbr:`USGS (United States Geological Survey)`, from the size of the error
   :header-rows: 1
   :widths: 25 15 15 15 15 15

   * - Probe
     - Corrected above
     - Excellent
     - Good
     - Fair
     - Removed above
   * - Turbidity
     - 2 NTU or 5 %
     - 5 %
     - 10 %
     - 15 %
     - 30 %
   * - Conductivity
     - 5 µS/cm or 3 %
     - 3 %
     - 10 %
     - 15 %
     - 30 %
   * - pH
     - 0.2
     - 0.2
     - 0.5
     - 0.8
     - 2
   * - Oxygen (mg/L)
     - 0.3
     - 0.3
     - 0.5
     - 0.8
     - 2
   * - Temperature (°C)
     - 0.2
     - 0.2
     - 0.5
     - 0.8
     - not used

Above "fair", the value is "poor". A smaller error than the first column is left as it is, unless ``always=True``.

:ref:`theory-probe-correction` gives the equations.

Limits of the method
--------------------

- Dirt does not always grow slowly. If a flood buried the probe in one hour, the correction is wrong before and after this hour.
- The values after the last visit are ``"open"``: nobody knows their error yet.
- If the river changes while you clean, compare with another probe, in ``field_before`` and ``field_after``.

In a terminal, use :ref:`watex probe-correction <cli-probe-correction>`.

.. code-dropdown:: /../scripts/generate_user_guide_water_stations.py
   :language: python
   :title: View the script of the figures on this page
