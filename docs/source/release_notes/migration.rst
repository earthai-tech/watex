.. _migration:

Migration from 0.3
==================

You have a script of WATex 0.3 that works, and you want what 2.0 adds. Most scripts become
shorter, but none runs without a change. This page says what to replace, and how to check
that the new numbers are the ones that you expect.

.. tip::

   There is no hurry. Version 0.3.3 stays on PyPI, so an old study can keep its own
   environment: ``pip install "watex==0.3.3"``, with Python 3.9 to 3.11.

First steps
-----------

#. Make a new environment and install 2.0 in it, as :ref:`installation` explains. The two
   versions have the same name, so they cannot share an environment.
#. Run your script. At the first old name it stops, and the message gives the new one.
#. Replace the name, and run it again.
#. Compare the results with the old ones, with the options of
   :ref:`the last section <migration-numbers>`.

This is what a script of 0.3 shows:

.. code-block:: pycon

   >>> from watex.methods import DCProfiling
   Traceback (most recent call last):
   ...
   watex.exceptions.RemovedNameError: `DCProfiling` is a name of WATex 0.3. Use `watex.SurveyFeatures` for the parameters of many sites. To keep a script of 0.3 as it is, install `watex==0.3.3` in another environment.

An import from a deeper module, such as ``watex.utils.exmath`` or ``watex.view``, gives the usual
``ModuleNotFoundError``. Look for the function in :ref:`the table <migration-names>` below.

Drilling station of a profile
-----------------------------

In 0.3, the class was in ``watex.methods``, and ``auto=True`` asked for the best station:

.. code-block:: python

   # WATex 0.3
   from watex.datasets import load_gbalo
   from watex.methods import ResistivityProfiling

   erp = ResistivityProfiling(auto=True).fit(load_gbalo())
   erp.sves_, erp.power_, erp.sfi_

In 2.0, it comes from ``watex``, and looks for the best station unless you give one with
``station``:

.. code-block:: pycon

   >>> import watex as wx
   >>> profile = wx.datasets.load_gbalo(line=3)
   >>> erp = wx.ResistivityProfiling().fit(profile)
   >>> erp.station_, erp.power_, round(erp.sfi_, 2)
   (360.0, 40.0, 1.21)

``station_`` is a distance along the line, 360 m, and no longer a name such as ``S006``. The other
results of a profile:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - 0.3
     - 2.0
   * - ``sves_``
     - ``station_``
   * - ``sves_resistivity_``
     - ``resistivity_``
   * - ``conductive_zone_``, ``position_zone_``
     - ``zone_``, a table
   * - ``sves_east_``, ``sves_north_``
     - ``coordinates_``
   * - ``power_``, ``magnitude_``, ``shape_``, ``type_``, ``sfi_``
     - The same names

Sounding and ohmic area
-----------------------

``search`` is now ``search_depth``. The columns ``AB``, ``MN`` and ``resistivity`` of the
data are ``ab2``, ``mn2`` and ``resistivity``, because a column named ``AB`` can mean AB or
AB/2:

.. code-block:: python

   # WATex 0.3
   from watex.datasets import load_boundiali
   from watex.methods import VerticalSounding

   ves = VerticalSounding(search=30).fit(load_boundiali())
   ves.ohmic_area_

.. code-block:: pycon

   >>> sounding = wx.datasets.load_boundiali()
   >>> ves = wx.VerticalSounding(search_depth=30).fit(sounding)
   >>> len(ves.resistivity_), ves.ohmic_ratio_ < 1
   (3, True)

``fit`` also inverts the sounding: ``resistivity_`` and ``thickness_`` describe the layers, which
0.3 did not give. :ref:`guide-sounding` explains them.

Prediction of the flow
----------------------

``watex.cases`` and ``watex.models`` prepared the data and chose a model in several steps. One object now
does it, and accepts the table as it is:

.. code-block:: pycon

   >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
   >>> X = X[["power", "magnitude", "shape", "type", "geology"]]
   >>> model = wx.GroundwaterClassifier(random_state=0)
   >>> model = model.fit(X, wx.flow_classes(flow))
   >>> model.predict(X.head(3)).shape
   (3,)

A model saved with 0.3, in a ``.pkl`` or ``.joblib`` file, cannot be opened with 2.0. Train it
again from its table. If the table was made with 0.3, compute the new sites with
``method="watex1"``, so that the model receives the parameters that it knows.

.. _migration-names:

Old and new names
-----------------

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - 0.3
     - 2.0
   * - ``erpSmartDetector``, ``defineConductiveZone``
     - :class:`~watex.ResistivityProfiling`, with ``constraints``
   * - ``ohmicArea``, ``invertVES``
     - :class:`~watex.VerticalSounding`
   * - ``DCProfiling``, ``DCSounding``, ``DCMagic``, ``ERPCollection``, ``GeoFeatures``
     - :class:`~watex.SurveyFeatures`
   * - ``erpSelector``, ``vesSelector``, ``read_data``
     - :func:`~watex.read_erp`, :func:`~watex.read_ves`
   * - ``plotAnomaly``, ``plot_sfi``, ``plotOhmicArea``, ``plot_sounding``
     - ``plot()`` of the fitted method
   * - ``methods.MXS``, ``make_MXS_labels``, ``predict_NGA_labels``, ``AqGroup``, ``AqSection``
     - :class:`~watex.MXS`
   * - ``classify_k``
     - :func:`~watex.permeability_classes`
   * - ``smart_label_classifier``
     - :func:`~watex.flow_classes`
   * - ``fetch_data("bagoue")``
     - ``watex.datasets.load_bagoue()``
   * - ``load_hlogs``, ``load_mxs``
     - ``watex.datasets.load_hongliu()``
   * - ``make_erp``, ``make_ves``
     - :func:`~watex.make_survey` and :class:`~watex.Ground2D`, or
       :class:`~watex.forward.LayeredEarth`
   * - ``naive_imputer``, ``selectfeatures``, ``GridSearch``, ``watex.analysis``
     - `scikit-learn <https://scikit-learn.org>`__ directly
   * - ``watex.view``
     - ``plot()`` of each method, or matplotlib
   * - ``watex.geology``
     - Nothing yet
   * - ``EM``, ``EMAP``, ``MT``, ``TPlot``, ``watex.edi`` and the functions on tensors
     - `pyCSAMT <https://github.com/earthai-tech/pycsamt>`__

Functions that still work
-------------------------

``power``, ``magnitude``, ``shape``, ``type_`` and ``sfi`` keep their numbers until version 3.0. They
give a ``WatexDeprecationWarning``, which names the new method:

.. code-block:: pycon

   >>> import warnings
   >>> with warnings.catch_warnings():
   ...     warnings.simplefilter("ignore")
   ...     wx.power([300, 310, 320, 330])
   30.0

.. _migration-numbers:

Comparison of the results
-------------------------

Two results are computed in a new way, so their numbers change:

- The anomaly of a profile goes up to its shoulders. Version 0.3 took three stations on each side,
  whatever the curve. This changes ``power_``, ``shape_``, ``type_`` and ``sfi_``.
- The ohmic area is measured against a perfectly resistive basement, drawn on logarithmic
  axes.

To check a script, ask first for the old numbers. They are the ones that 0.3.3 gives for the same data:

.. code-block:: pycon

   >>> old = wx.ResistivityProfiling(method="watex1").fit(profile)
   >>> old.power_, old.type_, round(old.sfi_, 4)
   (60.0, 'CB2P', 0.0764)
   >>> old = wx.VerticalSounding(area_method="watex1", search_depth=30)
   >>> round(old.fit(sounding).ohmic_area_, 2)
   431.94

One spelling is different: where 0.3 writes the type ``PC``, 2.0 writes ``CP``, as in the paper.
When these numbers agree, remove the option to use the new method.
:ref:`guide-profiling-shapes` explains what the new parameters mean.
