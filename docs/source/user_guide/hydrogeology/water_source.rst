.. _guide-water-source:

Water of a mine: Which value to plan for
========================================

A treatment works on the worst days, not on the mean ones. A few samples rarely contain one of these days. :class:`~watex.WaterSource` calculates the
value that the water stays under 95 percent of the time, with the doubt that comes from a small number of samples:

.. code-block:: pycon

   >>> import watex as wx
   >>> mine = wx.simulate_mine_water()
   >>> source = wx.WaterSource(wet_months=[5, 6, 7, 10, 11]).fit(mine.samples)
   >>> columns = ["substance", "samples", "median", "highest", "design", "limit", "status"]
   >>> table = source.table_[columns].set_index("substance")
   >>> print(table.loc[["arsenic", "lead", "nitrate", "sulfate"]].round(3).to_string())
              samples   median  highest   design   limit           status
   substance
   arsenic         13    0.027    0.046    0.063    0.01  above the limit
   lead            13    0.002    0.006    0.011    0.01       not proved
   nitrate         13   29.900   41.900   58.733   50.00       not proved
   sulfate         13  112.000  151.000  180.669  250.00  under the limit

``design`` is the value to plan for. The lead was never above its limit, and it is still ``"not proved"``: with 13 samples and values this variable, a
worse day is likely.

.. figure:: /images/user_guide/water_source.png
   :alt: The median, the highest value and the value to plan for of each substance, divided by its limit.
   :align: center
   :width: 95%

   Each substance divided by its limit. The value to plan for is always higher than the highest sample, and by more when the samples differ.

Why the highest sample is not enough
------------------------------------

Take the real waters that leave old mines near Silverton, in Colorado, measured for years by the :abbr:`USGS (United States Geological Survey)` (`open data
<https://www.sciencebase.gov/catalog/item/656ea8c9d34ecaabeadac744>`__). For 65 series of at least 25 analyses, draw some samples 13 times, and compare with all its samples. How often is the real 95 percent
level covered?

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Samples
     - Highest sample
     - Value of WATex
   * - 4
     - 27 %
     - 87 %
   * - 8
     - 40 %
     - 89 %
   * - 12
     - 60 %
     - 92 %

The price of this safety: the value of WATex is usually 1.5 to 1.9 times the real level, and the treatment is a little larger than needed.

Theory
------

The concentrations of a water are never negative and have some high days, so their logarithm is close to a normal law. With :math:`\bar{y}` and :math:`s`
the mean and the standard deviation of the :math:`n` logarithms, the value to plan for is

.. math::
   :label: eq-water-source

   x = \exp \left( \bar{y} + k\, s \right), \qquad
   k = \frac{t'_{\gamma,\, n-1} \left( z_p \sqrt{n} \right)}{\sqrt{n}}

:math:`k` is the factor of a one-sided tolerance limit (Owen, 1958), from the noncentral Student law :math:`t'`. :math:`p` is the ``level``, 0.95, and
:math:`\gamma` the ``confidence``, 0.9. So in 9 studies of 10, the water really stays under :math:`x` during 95 percent of the days.

- **Not detected.** ``"<0.001"`` means that the value is below 0.001, not that it is half of it. The law is fitted with this information (a censored
  likelihood).
- **Seasons.** With at least four samples in each season, and a real difference between them, each season has its own law and the worst one counts.
- **pH.** It is a logarithm already, and both ends matter. The end that is nearest to its limit is kept.
- **Germs.** No law is used. The highest count is kept.

Two seasons
-----------

Give the months of the rain with ``wet_months``. ``seasons_`` compares them:

.. code-block:: pycon

   >>> seasons = source.seasons_.set_index("substance")
   >>> print(seasons.loc[["arsenic", "manganese", "sulfate"]].round(3).to_string())
                  dry     wet  ratio  differ
   substance
   arsenic      0.011   0.032  2.972    True
   manganese    0.080   0.129  1.612    True
   sulfate    116.000  98.000  0.845    True

The arsenic is higher in the rain. All the samples of this mine taken in February would have missed it.

.. figure:: /images/user_guide/water_source_arsenic.png
   :alt: The arsenic of each sample, with its limit and the value to plan for.
   :align: center
   :width: 90%

   One substance with ``source.plot("arsenic")``.

How many samples
----------------

``samples_needed`` estimates how many samples would bring the value under the limit, if the water does not change:

.. code-block:: pycon

   >>> needed = source.table_.set_index("substance")["samples_needed"].dropna()
   >>> print(needed.astype(int).to_string())
   substance
   cadmium    17
   nitrate    59
   lead       17

Some more samples cost less than a treatment that is not needed. When the number is very large, the water is too close to its limit: plan the treatment.

What was never measured
-----------------------

``missing_`` is the list to give to the laboratory. A value that nobody measured is not zero:

.. code-block:: pycon

   >>> print(source.missing_[:8])
   ['aluminium', 'ammonium', 'hardness', 'tds', 'zinc', 'antimony', 'barium', 'boron']

Cyanide is read too, because gold mines use it. WATex has no limit for it: the free and the total cyanide have different ones, and your authority
decides. Give it with ``limits={"cyanide": 0.07}``, in mg/L, with the value that applies to you.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - When to change it
   * - ``level``
     - 0.95
     - ``0.99`` for a substance that harms in one day
   * - ``confidence``
     - 0.9
     - ``0.95`` if your authority asks for it
   * - ``use``
     - ``"drinking"``
     - ``"irrigation"`` or ``"livestock"``, with the limits of the FAO
   * - ``limits``
     - WHO or FAO
     - Those of your country, in mg/L

Limits of the method
--------------------

- It knows only the water of your samples. When the mine reaches another rock, start again.
- With fewer than 4 samples, there is no law, and ``design`` stays empty.
- A cyclone, a broken basin or an accident is not in any law.

In a terminal, use :ref:`watex water-source <cli-water-source>`.
