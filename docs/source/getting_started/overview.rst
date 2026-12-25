.. _overview:

Overview of the package
=======================

WATex helps to find groundwater and to use it well. It reads the measurements of the
field, computes what they say about the ground, and gives each result with its
uncertainty.

One pattern for all methods
---------------------------

Every method is an object. Create it with its options, call ``fit`` with your data, then
read the results, whose names end with an underscore:

.. code-block:: pycon

   >>> import watex as wx
   >>> ves = wx.VerticalSounding(n_layers=3)
   >>> ves = ves.fit(wx.datasets.load_semien())
   >>> ves.resistivity_.shape
   (3,)

``summary()`` explains the result in words, ``plot()`` draws it, and ``fit_log_`` says
what WATex decided for you.

Objects for each kind of data
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 38 34 28

   * - Your data
     - Object
     - Chapter
   * - Resistivity along a line
     - :class:`~watex.ResistivityProfiling`
     - :ref:`guide-profiling`
   * - A sounding at one point
     - :class:`~watex.VerticalSounding`
     - :ref:`guide-sounding`
   * - A line with many electrodes
     - :class:`~watex.ERT`
     - :ref:`guide-ert`
   * - Chargeability or phase
     - :class:`~watex.IP`, :class:`~watex.SIP`, :class:`~watex.SSIP`
     - :ref:`guide-polarization-methods`
   * - Natural voltages
     - :class:`~watex.SelfPotential`
     - :ref:`guide-self-potential`
   * - Water levels during a pumping
     - :class:`~watex.PumpingTest`
     - :ref:`guide-pumping`
   * - A water analysis
     - :class:`~watex.WaterQuality`
     - :ref:`guide-water`
   * - A list of water points
     - :class:`~watex.WaterPoints`
     - :ref:`guide-water-points`
   * - Population and flow of villages
     - :class:`~watex.SupplyForecast`
     - :ref:`guide-supply`
   * - Boreholes with a known flow
     - Models of ``watex.learning``
     - :ref:`guide-learning`
   * - Files of many sites
     - :class:`~watex.SurveyPipeline`, :class:`~watex.SurveyFeatures`
     - :ref:`guide-pipeline`

Place of each kind of page
--------------------------

- The :ref:`user guide <user-guide>` teaches one method in each chapter.
- The :ref:`examples` join several methods in a complete study.
- The :ref:`scientific background <theory>` gives the equations and their assumptions.
- The :ref:`API reference <api>` lists every option and every result.
- The :ref:`glossary` explains the words of the field.
