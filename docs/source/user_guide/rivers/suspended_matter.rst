.. _guide-suspended-matter:

Suspended matter: Turbidity and flux
====================================

How much soil does a river carry in a year? The answer fills dams, moves deltas, and carries the metals and pesticides
that stay on the particles. A sensor in the water gives only a :term:`turbidity`, so three steps lead to the answer: turn
the turbidity into a concentration, multiply it by the flow, and add the result over the year.

For a complete study with real data, see :ref:`tutorial-mara`. To do the same without code, see :ref:`app-river`.

The examples use two stations of the Mara River in Kenya, with one value each hour from 2011 to 2014. The New Mara
Bridge is downstream, and Emarti is about a day of water before it. The data are public:

.. paper:: Dutton et al. (2018)
   :doi: 10.1371/journal.pone.0192828

   Dutton, C. L., Subalusky, A. L., Anisfeld, S. C., Njoroge, L., Rosi, E. J., Post, D. M. (2018). The influence of a
   semi-arid sub-catchment on suspended sediments in the Mara River, Kenya. *PLOS ONE*, **13**, e0192828.

.. code-block:: pycon

   >>> import watex as wx
   >>> river = wx.datasets.load_mara()
   >>> river.head(3)
                    date   flow  turbidity
   0 2011-06-04 11:00:00  5.147      367.7
   1 2011-06-04 12:00:00  5.143      368.4
   2 2011-06-04 13:00:00  5.135      378.9

For your own river, :func:`~watex.read_river` reads a CSV or Excel file. It knows the usual names in English and French,
such as ``Débit`` or ``MES``, finds the order of the day and the month, and takes other units with ``flow_unit`` and
``concentration_unit``.

Concentration from the turbidity
--------------------------------

The turbidity says how much light the particles stop. The same turbidity can be 100 mg/L of fine clay or 300 mg/L of
sand, so each station needs its own curve, from samples weighed in a laboratory. Here there are 44:

.. code-block:: pycon

   >>> samples = wx.datasets.load_mara_samples()
   >>> curve = wx.TurbidityCurve().fit(samples)
   >>> curve.method_, round(curve.factor_, 2), round(curve.r2_, 2)
   ('linear', 0.96, 0.96)
   >>> river = curve.transform(river)

The concentration in mg/L is 0.96 times the turbidity. The authors of the data found 0.95. WATex also tried a power,
``C = a * T**b``, and kept the straight line, because the power did not predict the samples better when they were hidden.
``transform`` adds the column ``concentration`` to the table.

.. figure:: /images/user_guide/river_turbidity.png
   :alt: Samples of the Mara River with the turbidity curve, and the samples divided by the curve.
   :align: center
   :width: 72%

   ``curve.plot()``. Below, each sample divided by the curve: 1 is a perfect sample.

The usual error is proportional to the concentration, so the curve is fitted on logarithms, and its factor is corrected
to give the mean of the concentration [#duan]_:

.. code-block:: pycon

   >>> round(curve.error_factor_, 1)
   1.3
   >>> middle, low, high = curve.predict([200], return_interval=True)
   >>> middle.round(-1), low.round(-1), high.round(-1)
   (array([190.]), array([110.]), array([260.]))

.. warning::

   A curve holds for one sensor, one river and one kind of particles. Take samples during the floods, because they carry
   most of the matter. If your samples have dates, WATex says when the curve seems to move with time.

Flux of suspended matter
------------------------

The flux is what passes in one second, the flow times the concentration:

.. math::
   :label: eq-sediment-flux

   F = \frac{Q\,C}{1000}

with :math:`F` in kg/s, the flow :math:`Q` in m³/s and the concentration :math:`C` in mg/L. The load is the sum of the
flux over a period, in tonnes:

.. code-block:: pycon

   >>> flux = wx.SedimentFlux().fit(river)
   >>> round(flux.daily_), round(flux.covered_)
   (733, 26)

The river carries 733 t/day on average, close to the 710 t/day of the paper. This mean covers only 26 percent of the
time, because the sensors were often absent.

.. figure:: /images/user_guide/river_flux.png
   :alt: Flow, suspended matter and flux of the New Mara Bridge from October to December 2014.
   :align: center
   :width: 95%

   ``flux.plot("series", start="2014-10", end="2014-12-14")``. The largest floods have their value and their date. The
   scales of the matter and of the flux are logarithmic.

The two floods of the figure teach something. The one of December has twice the flow of the one of October, but it
carried less matter: the October flood had already washed the loose soil. A calculation from the flow alone would give
the opposite.

Upstream, the load is three times smaller. Most of the matter therefore enters between the two stations, where the dry
part of the basin is:

.. code-block:: pycon

   >>> upstream = curve.transform(wx.datasets.load_mara("Emarti"))
   >>> round(wx.SedimentFlux().fit(upstream).daily_)
   243

Load of each year
-----------------

``by`` gives the load of each year, month or day, and of each month of the year with all the years together:

.. code-block:: pycon

   >>> flux.by("year")[["load", "low", "high"]].round(-3).astype(int)
           load    low    high
   year
   2011   54000  45000   65000
   2012   31000  26000   38000
   2013   65000  54000   79000
   2014  100000  83000  120000

.. figure:: /images/user_guide/river_totals.png
   :alt: Water and load of each year, with the interval of the load.
   :align: center
   :width: 80%

   ``flux.plot("years")``: the water above, the suspended matter below. Under each year, the part of the time that was
   measured.

.. figure:: /images/user_guide/river_since.png
   :alt: Suspended matter carried since the start, with the load of each year.
   :align: center
   :width: 90%

   ``flux.plot("total")``. A flat dotted line is a period without data. The number at the top is the load of the year.

.. important::

   A period without data is not in the load. The bars above are what passed in front of a working sensor, not what the
   river carried in the year. Complete the series first, as in :ref:`the next page <guide-missing-river-data>`, or compare
   only the mean flux.

The interval comes from the error of the flow, 5 percent by default, and of the concentration, 10 percent. These errors
are those of a rating curve or of a sensor. They push all the values the same way, so a longer series does not
make them smaller. Change them with ``flow_error`` and ``concentration_error``.

Time that carries the matter
----------------------------

.. code-block:: pycon

   >>> round(flux.half_time_, 1)
   7.9

.. figure:: /images/user_guide/river_time.png
   :alt: Part of the time that carries the suspended matter and the water.
   :align: center
   :width: 70%

   ``flux.plot("time")``. The matter passes in less time than the water.

Half of the matter passed in 8 percent of the time. One sample each month would miss most of it. In a small
river of the mountains, half can pass in less than 1 percent of the time, and then only a sensor or an automatic sampler
gives a load that means something.

Matter against water
--------------------

Hydrologists draw the matter against the water, both since the start. The line is straight if the river always carries the
same soil. It turns up when the water becomes dirtier, and down when it becomes cleaner:

.. figure:: /images/user_guide/river_double.png
   :alt: Suspended matter since the start against the water since the start, with the start of each year.
   :align: center
   :width: 70%

   ``flux.plot("double")``. The water of 2013 and 2014 carried more soil than the water of 2012.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Option
     - Default
     - When to change it
   * - ``TurbidityCurve(method=)``
     - ``"auto"``
     - ``"linear"`` or ``"power"`` to impose the curve
   * - ``SedimentFlux(year_start=)``
     - 1
     - 9 or 10 for a hydrological year that starts in September or October
   * - ``flow_error``, ``concentration_error``
     - 0.05 and 0.10
     - The errors of your station, as parts of the value
   * - ``max_step``
     - 3 usual steps
     - Longer, such as ``"3D"``, to join values that are far apart
   * - ``read_river(flow_unit=)``
     - ``"m3/s"``
     - Your flow is in another unit
   * - ``read_river(day_first=)``
     - found alone
     - The day and the month are exchanged

Complete script for your data
-----------------------------

This script reads your station and your samples, completes the series, and writes the tables and the figures:
``python study_river.py station.csv --samples samples.csv``. Without a file, it uses the Mara River.

.. code-dropdown:: /../scripts/study_river.py
   :language: python
   :title: View the script: study_river.py

.. rubric:: References

.. [#duan] The correction of the factor:

.. paper:: Duan (1983)
   :doi: 10.1080/01621459.1983.10478017

   Duan, N. (1983). Smearing estimate: a nonparametric retransformation method. *Journal of the American Statistical
   Association*, **78**, 605–610.

.. code-dropdown:: /../scripts/generate_user_guide_rivers.py
   :language: python
   :title: View the script of the figures on this page
