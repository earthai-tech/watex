.. _guide-pipeline:

Survey pipelines
================

A line of the field is rarely ready: a bad electrode gives a peak, two files must
be joined, a column has the wrong unit. The corrections are often made by hand in
a spreadsheet, and nobody remembers them a year later. A pipeline writes them
down, applies them in the same way to every line, and ends with the method.

One survey
----------

:class:`~watex.SurveyPipeline` takes a list of steps. A step is a function that
receives the data and returns it. The last one is the method, by its name or as
an object:

.. code-block:: pycon

   >>> import watex as wx
   >>> def cut_peaks(profile):
   ...     rho = profile["resistivity"]
   ...     profile["resistivity"] = rho.clip(upper=1500)
   ...     return profile
   >>> line = wx.datasets.load_gbalo(line=3)
   >>> pipeline = wx.SurveyPipeline([cut_peaks, "erp"]).fit(line)
   >>> print(pipeline.summary())
   Electrical resistivity profiling
     station      360 m
     resistivity  500 ohm.m
     power        40 m
     magnitude    1000 ohm.m
     shape        V
     type         NC
     sfi          1.335
     (note: Step 'cut_peaks' was applied.)

The pipeline has the results and the functions of its method, so
``pipeline.station_`` and ``pipeline.plot()`` work as before. The summary now also
says what was done to the data. The step got a copy: ``line`` did not change.

``"erp"`` means the default options. Change them with the name of the step and
two underscores:

.. code-block:: pycon

   >>> pipeline = pipeline.set_params(erp__constraints=[360])
   >>> pipeline.fit(line).station_
   320.0

With a path instead of ``line``, the file is read as the method reads it, so your
function always gets the names of WATex, ``station`` and ``resistivity``, whatever
the names in the file.

Many sites
----------

:class:`~watex.SurveyFeatures` measures the surveys of many sites and returns a
table, one row for each site. The columns ``erp`` and ``ves`` hold the surveys,
and the other columns stay as they are:

.. code-block:: pycon

   >>> import pandas as pd
   >>> data = wx.datasets
   >>> sites = pd.DataFrame(
   ...     {
   ...         "erp": [data.load_gbalo(line=i) for i in (2, 3)],
   ...         "ves": [data.load_gbalo("ves", sounding=s) for s in ("SE1", "SE2")],
   ...         "rock": ["granite", "schist"],
   ...     },
   ...     index=["S1", "S2"],
   ... )
   >>> table = wx.SurveyFeatures().fit_transform(sites)
   >>> table[["rock", "power", "shape", "ohmic_ratio"]].round(2)
          rock  power shape  ohmic_ratio
   S1  granite   40.0     V         0.07
   S2   schist   40.0     V         0.29

In your study, the cells are paths, or a dict gives them:
``{"S1": {"erp": "s1_erp.csv", "ves": "s1_ves.csv"}}``. Set
``on_error="skip"`` to go on when a file cannot be read, and ``n_jobs=-1`` to use
all the processors.

It is a step of scikit-learn, so a model can start from the files:

.. code-block:: pycon

   >>> from sklearn.pipeline import make_pipeline
   >>> model = make_pipeline(
   ...     wx.SurveyFeatures(), wx.GroundwaterRegressor()
   ... )
   >>> model.fit(sites, flow)  # doctest: +SKIP

Each site is measured alone, so nothing passes from the known sites to the tested
ones in a cross-validation.

A pipeline can also be the method of a column. Here each profile is cleaned
before it is measured:

.. code-block:: pycon

   >>> features = wx.SurveyFeatures(
   ...     {"erp": wx.SurveyPipeline([cut_peaks, "erp"])}
   ... )
   >>> features.fit_transform(sites[["erp"]])[["magnitude"]]
       magnitude
   S1      700.0
   S2     1000.0

.. note::

   ERT, IP, SIP and SSIP work in a ``SurveyPipeline`` but give no feature to
   ``SurveyFeatures``. Their result is a section, not a number for a site.

The names that you can use are those of :func:`~watex.show_plugins`. The next
chapter adds your own.

Go further
----------

.. toctree::
   :maxdepth: 1

   pipeline_campaign
