.. _guide-river-contaminants:

Contaminants of the suspended matter
====================================

Metals, PAHs and PCBs stick to the particles of a river, so the suspended matter carries them to the lakes and to the
sea. A particle trap or a sample gives their content in milligrams for each kilogram of dry matter. This page answers
two questions: is this content dangerous for the animals of the river bed, and how many kilograms pass in a year?

The example is a simulated river, because its true loads are known. The command ``watex example`` writes its two files:
three years of flow and suspended matter with three gaps, and the analyses of 31 traps left four weeks each in the water.

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.cli import main
   >>> done = main(["example", "river", "river.csv"])
   Written: river.csv
   >>> done = main(["example", "contaminants", "trap.csv"])
   Written: trap.csv

File of the laboratory
----------------------

:func:`~watex.read_contaminants` reads one row for each sample and one column for each substance:

.. code-block:: pycon

   >>> samples = wx.read_contaminants("trap.csv")
   >>> samples[["date", "end", "lead", "cadmium", "total PCB"]].head(3)
           date        end  lead  cadmium  total PCB
   0 2021-01-04 2021-02-01  19.6     0.45     0.0171
   1 2021-02-08 2021-03-08  29.7     0.40     0.0192
   2 2021-03-15 2021-04-12  30.0     0.40     0.0139

- **Dates:** one date for a sample, or two for a trap, such as ``start`` and ``end``, or ``Date début`` and ``Date fin``.
- **Substances:** symbols and French names are found, so ``Pb`` and ``plomb`` become ``lead``. Other columns with
  numbers keep their name.
- **Units:** mg/kg, or the unit in the name of the column. Here ``total PCB (µg/kg)`` was divided by 1000.
- **Detection limit:** ``<0.5`` becomes 0.25, half of the limit. WATex says how many values are in this case.

Limits of toxicity
------------------

:class:`~watex.SedimentQuality` compares each substance with two limits [#macdonald]_. Below the first one, the TEC,
harmful effects on the animals of the sediment are not expected. Above the second one, the PEC, they are frequent.

.. code-block:: pycon

   >>> quality = wx.SedimentQuality().fit(samples)
   >>> quality.table_[["median", "tec", "pec", "status"]].round(3)
               median     tec      pec                 status
   substance
   arsenic     13.300    9.79   33.000     between the limits
   cadmium      0.410    0.99    4.980  below the first limit
   chromium    77.000   43.40  111.000     between the limits
   copper      40.800   31.60  149.000     between the limits
   lead        30.000   35.80  128.000  below the first limit
   nickel      41.200   22.70   48.600     between the limits
   zinc       124.000  121.00  459.000     between the limits
   total PCB    0.022    0.06    0.676  below the first limit

.. figure:: /images/user_guide/river_limits.png
   :alt: Content of eight substances divided by their first limit, with the part of the samples above it.
   :align: center
   :width: 85%

   ``quality.plot()``. Each point is a sample. The substance nearest to its second limit is at the top: here, nickel. The
   numbers at the right are the parts of the samples above the first limit.

``"boxes"`` keeps the unit of each substance, and separates the seasons:

.. figure:: /images/user_guide/river_boxes.png
   :alt: Boxes of eight substances for all the samples and for each season, beside the two limits.
   :align: center
   :width: 100%

   ``quality.plot("boxes")``. A box holds half of the samples, and its line is the median.

Your country may have other limits. Give them in mg/kg, and WATex uses them instead:

.. code-block:: pycon

   >>> own = wx.SedimentQuality(limits={"lead": (25, 100)}).fit(samples)
   >>> own.table_.loc["lead", "status"]
   'between the limits'

.. note::

   Nickel, chromium and arsenic also come from the rocks. A basin of basic rocks can pass the first limit without any
   pollution. Compare with samples from upstream, or with old layers of sediment, before you look for a factory.

Season and trend
----------------

.. code-block:: pycon

   >>> quality.trends_.loc[["lead", "total PCB"], ["season", "season_ratio"]].round(1)
               season  season_ratio
   substance
   lead       Jun-Aug           1.5
   total PCB  Jun-Aug           2.2

The content of PCBs is 2.2 times higher in summer than in the cleanest season. In summer, little clean soil arrives to
dilute the particles of the towns. So a year with more summer samples looks more polluted, and WATex compares
only samples of the same season to find a trend [#hirsch]_:

.. code-block:: pycon

   >>> quality.trends_.loc["lead", ["trend", "low", "high"]].astype(float).round().tolist()
   [-3.0, -5.0, 2.0]

Lead seems to fall by 3 percent each year, but the interval goes from a fall of 5 to a rise of 2 percent, so the change
is not sure. The simulation used a fall of 4 percent: three years are not enough to prove it.

.. figure:: /images/user_guide/river_trends.png
   :alt: Lead, cadmium and total PCB of each sample, in color by season, with their trend.
   :align: center
   :width: 100%

   ``quality.plot("trend", substances=["lead", "cadmium", "total PCB"])``.

.. tip::

   Two samples of the same month look like each other, and can make a false trend look sure. WATex takes one median for each
   season of each year and corrects what remains. On simulated rivers without any change, it then announced a trend in 3 to 7
   percent of the cases. The price is patience: count on about six years to see a change of 5 percent each year.

Flux of each contaminant
------------------------

The flux of a contaminant is the flux of the suspended matter times its content:

.. math::
   :label: eq-contaminant-flux

   F_x = 10^{-6}\, F\, c_x = 10^{-9}\, Q\, C\, c_x

with :math:`F_x` and the :ref:`flux of suspended matter <guide-suspended-matter>` :math:`F` in kg/s, the content
:math:`c_x` in mg/kg, the flow :math:`Q` in m³/s and the concentration :math:`C` in mg/L. The river has gaps, so
complete it first:

.. code-block:: pycon

   >>> filler = wx.GapFiller().fit("river.csv")
   >>> flux = wx.ContaminantFlux().fit(filler, samples)
   >>> lead = flux.table_.loc["lead"]
   >>> lead[["load", "yearly"]].round(-2).tolist()
   [3600.0, 1200.0]
   >>> bool(lead["low"] < 3510 < lead["high"])
   True

The river carried about 3600 kg of lead in three years, or 1200 kg each year. The true value of the simulation is 3510 kg.
It is inside the 90% interval, which goes from about 2800 to 5000 kg.

.. figure:: /images/user_guide/river_contaminants.png
   :alt: Load of lead, zinc and PCB in each year.
   :align: center
   :width: 100%

   ``flux.plot("years", substances=["lead", "zinc", "total PCB"])``.

.. figure:: /images/user_guide/river_contents.png
   :alt: Content of lead, zinc and PCB used at each date.
   :align: center
   :width: 100%

   ``flux.plot("series", substances=["lead", "zinc", "total PCB"])``: the content used at each date.

``"regime"`` shows the months that matter. Everything is in percent of a year, so the water, the soil and the contaminants
share one axis:

.. figure:: /images/user_guide/river_regime.png
   :alt: Part of the year that passes in each month for the water, the suspended matter and three contaminants.
   :align: center
   :width: 90%

   ``flux.plot("regime", substances=["lead", "zinc", "total PCB"])``. The contaminants follow the suspended matter, not the
   water.

Weeks without a sample
~~~~~~~~~~~~~~~~~~~~~~

A trap stands for the weeks it was in the water. Elsewhere, WATex uses the median of the samples of the same state of the
river, low water or flood, as the observatory of the Rhône does [#lepage]_:

.. code-block:: pycon

   >>> flux.states_.loc[["lead", "zinc"], ["low water", "flood"]]
              low water  flood
   substance
   lead            30.4  23.55
   zinc           128.0  88.50
   >>> round(flux.flood_flow_, 1), round(flux.sampled_)
   (38.5, 79)

The floods bring soil that is less polluted, but they carry far more of it. By default, a flood is a flow above half of the
usual highest flow of a year, here 38.5 m³/s. Set ``flood_flow`` if you know the river. The traps saw 79 percent of the
suspended matter, and the medians cover the rest.

Years and months
~~~~~~~~~~~~~~~~

.. code-block:: pycon

   >>> flux.by("year", substance="lead")[["load", "low", "high"]].round(-2)
           load    low    high
   year
   2021  1300.0  900.0  1800.0
   2022  1200.0  900.0  1600.0
   2023  1100.0  800.0  1500.0

Without ``substance``, the table has the load of all of them. ``by("month of the year")`` shows in which months they
pass.

.. important::

   The result holds only what the particles carry. Some substances also travel dissolved in the water: arsenic, nickel and
   the light PAHs, above all when the water is clear. Their total flux is higher.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Option
     - Default
     - When to change it
   * - ``SedimentQuality(limits=)``
     - those of MacDonald et al.
     - Your country has its own limits
   * - ``ContaminantFlux(flood_flow=)``
     - found alone
     - You know from which flow the river is in flood
   * - ``analysis_error``
     - 0.15
     - Your laboratory gives its error, as a part of the value
   * - ``flux``
     - ``SedimentFlux()``
     - ``SedimentFlux(year_start=9)`` for a hydrological year
   * - ``read_contaminants(unit=)``
     - ``"mg/kg"``
     - Your columns are in another unit and do not say it

In a terminal, use :ref:`watex sediment-quality <cli-sediment-quality>` and :ref:`watex contaminants <cli-contaminants>`.

.. rubric:: References

.. [#macdonald] The limits:

.. paper:: MacDonald et al. (2000)
   :doi: 10.1007/s002440010075

   MacDonald, D. D., Ingersoll, C. G., Berger, T. A. (2000). Development and evaluation of consensus-based sediment
   quality guidelines for freshwater ecosystems. *Archives of Environmental Contamination and Toxicology*, **39**, 20–31.

.. [#hirsch] The trend between the same seasons:

.. paper:: Hirsch et al. (1982)
   :doi: 10.1029/WR018i001p00107

   Hirsch, R. M., Slack, J. R., Smith, R. A. (1982). Techniques of trend analysis for monthly water quality data. *Water
   Resources Research*, **18**, 107–121.

.. [#lepage] The median of low water or of flood:

.. paper:: Lepage et al. (2022)
   :doi: 10.5194/essd-14-2369-2022

   Lepage, H., Gruat, A., Thollet, F., Le Coz, J., Coquery, M., Masson, M., Dabrin, A., Radakovitch, O., Labille, J.,
   Ambrosi, J.-P., Delanghe, D., Raimbault, P. (2022). Concentrations and fluxes of suspended particulate matter and
   associated contaminants in the Rhône River from Lake Geneva to the Mediterranean Sea. *Earth System Science Data*,
   **14**, 2369–2384.

.. code-dropdown:: /../scripts/generate_user_guide_rivers.py
   :language: python
   :title: View the script of the figures on this page
