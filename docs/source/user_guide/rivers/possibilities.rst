.. _guide-river-possibilities:

Possibilities of the hydrology package
======================================

A station on a river measures the flow, and how brown the water is. From these two series, WATex calculates the tonnes of soil that pass, completes the weeks without data, and follows the metals and the
organic pollutants that travel on the particles. With several stations, it finds which tributary brings them. The methods work for a large river as for a stream, in any country.

Two products
------------

Everything in this section comes from two products. The flow times the concentration of suspended matter is the flux of suspended matter. This flux times the content of a contaminant is the flux of the
contaminant.

.. figure:: /images/user_guide/river_products.png
   :alt: Flow times concentration gives the flux of suspended matter, and this flux times the content of lead gives the flux of lead.
   :align: center
   :width: 100%

   The two products on a simulated river, during four months. One day of flood, at the end of March, carries a third of the matter.

First result
------------

The command ``watex example`` writes the file of a simulated river: three years, one row for each day, and three gaps. Four lines give its load:

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.cli import main
   >>> done = main(["example", "river", "river.csv"])
   Written: river.csv
   >>> filler = wx.GapFiller().fit("river.csv")
   >>> flux = wx.SedimentFlux().fit(filler)
   >>> int(round(flux.total_, -4))
   130000

The river carried about 130,000 t in three years. ``flux.estimated_`` says that 16 percent of it passed while the sensor was stopped. ``flux.plot()`` draws the result, and ``flux.by("year")`` gives the table.

Methods with their figures
--------------------------

.. grid:: 1 2 2 2
   :gutter: 4
   :class-container: wx-gallery wx-methods

   .. grid-item-card:: Turbidity into concentration
      :img-top: /images/user_guide/river_turbidity.png
      :img-alt: Samples and their curve, from turbidity to concentration.
      :link: /user_guide/rivers/suspended_matter
      :link-type: doc

      ``TurbidityCurve`` turns the signal of the sensor into mg/L, with a few samples weighed in a laboratory.

   .. grid-item-card:: Concentration from the flow
      :img-top: /images/user_guide/river_rating.png
      :img-alt: Concentration against flow, with the rating curve.
      :link: /user_guide/rivers/missing_data
      :link-type: doc

      ``RatingCurve`` gives the concentration when only the flow was measured.

   .. grid-item-card:: Missing data
      :img-top: /images/user_guide/river_gap.png
      :img-alt: A gap completed, with its interval.
      :link: /user_guide/rivers/missing_data
      :link-type: doc

      ``GapFiller`` learns from the past of the station, tests several methods on hidden periods, and keeps the best one.

   .. grid-item-card:: Load of suspended matter
      :img-top: /images/user_guide/river_flux.png
      :img-alt: Flow, concentration and flux of a river.
      :link: /user_guide/rivers/suspended_matter
      :link-type: doc

      ``SedimentFlux`` gives the tonnes of each day, month and year, with an interval.

   .. grid-item-card:: Limits of toxicity
      :img-top: /images/user_guide/river_limits.png
      :img-alt: Contaminants beside two limits.
      :link: /user_guide/rivers/contaminants
      :link-type: doc

      ``SedimentQuality`` compares metals, PAHs and PCBs with two limits, and looks for a season and a trend.

   .. grid-item-card:: Load of a contaminant
      :img-top: /images/user_guide/river_contaminants.png
      :img-alt: Load of three contaminants in each year.
      :link: /user_guide/rivers/contaminants
      :link-type: doc

      ``ContaminantFlux`` gives the kilograms of each substance, also between two samples.

   .. grid-item-card:: Tributaries and storage
      :img-top: /images/user_guide/river_budget.png
      :img-alt: Load of three tributaries and of the outlet.
      :link: /user_guide/rivers/budget
      :link-type: doc

      ``FluxBudget`` gives the part of each tributary, and says if matter stays on the way.

   .. grid-item-card:: Figures for a report
      :img-top: /images/user_guide/river_look.png
      :img-alt: A figure in French with its own colors.
      :link: /user_guide/rivers/look
      :link-type: doc

      The same options change the language, the colors, the size and the frame of every figure.

Data that each method needs
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - You have
     - You can get
   * - Flow and suspended matter
     - Load of each year, and the gaps completed
   * - Flow and turbidity, with samples weighed in a laboratory
     - The same, after the turbidity curve
   * - Flow each day, and a few samples of suspended matter
     - A load from the rating curve, with a wide interval
   * - Rain, or a second station
     - Better estimates in the gaps
   * - Analyses of the particles only
     - Limits, season and trend, but no load
   * - Analyses, flow and suspended matter
     - Load of each contaminant
   * - An outlet and its tributaries
     - Part of each tributary, and storage

Order of the pages
------------------

1. Read your file: :ref:`guide-river-files`.
2. Calculate the load: :ref:`guide-suspended-matter`.
3. Complete the gaps: :ref:`guide-missing-river-data`.
4. Add the contaminants: :ref:`guide-river-contaminants`.
5. Compare the stations: :ref:`guide-river-budget`.
6. Put it all in one report: :ref:`guide-river-report`.

.. admonition:: Limits
   :class: warning

   - The matter that rolls on the bed, sand and gravel, is not measured by a turbidity sensor, so it is not in the load.
   - Only the contaminants on the particles are counted, not those dissolved in the water.
   - The turbidity, the missing data and the load were tested on a real river, the Mara. The contaminants and the budgets were tested on simulated rivers.

The same calculations exist in a terminal, with :ref:`the commands for rivers <cli-rivers>`, and in a window, with :ref:`SBC <app-river>`. For a complete study with real data, see :ref:`tutorial-mara`.
