.. _guide-pipeline:

Survey pipelines
================

A line of the field is rarely ready: a bad electrode gives a peak, two files must
be joined, a column has the wrong unit. The corrections are often made by hand in
a spreadsheet, and nobody remembers them a year later. A pipeline writes them
down, applies them in the same way to every line, and ends with the method.

Pipeline of one survey
----------------------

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

Features of many sites
----------------------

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

Effect of each step
-------------------

Two corrections in a row, with a name for each. The first cuts the values above a limit, and the second replaces a value by the mean of its neighbours when
it is more than twice this mean:

.. code-block:: pycon

   >>> def remove_spikes(profile, times=2):
   ...     rho = profile["resistivity"]
   ...     near = (rho.shift(1) + rho.shift(-1)) / 2
   ...     profile["resistivity"] = rho.where(~(rho > times * near), near)
   ...     return profile
   >>> field = data.load_gbalo(line=3)
   >>> field.loc[5, "resistivity"] = 4000
   >>> both = wx.SurveyPipeline([("spikes", remove_spikes), ("limit", cut_peaks), "erp"])
   >>> both = both.fit(field)
   >>> list(both.steps_), both.magnitude_
   (['spikes', 'limit'], 1000.0)
   >>> wx.ResistivityProfiling().fit(field).magnitude_
   3500.0

.. figure:: /images/user_guide/pipeline_steps.png
   :alt: A profile with a spike, and the profile that the method receives.
   :align: center
   :width: 95%

   The profile with a bad value at 350 m, and what the method receives after the two steps. The orange line marks the station
   that is found.

The bad electrode would give a false magnitude of 3,500 ohm.m to this site, and a model would learn from it. After the steps it is gone. ``fit_log_`` keeps the
name of each step, so a reader of your report knows what was done:

.. code-block:: pycon

   >>> both.fit_log_
   ["Step 'spikes' was applied.", "Step 'limit' was applied."]

Control of the corrections
--------------------------

A correction must repair the bad lines and leave the good ones as they are. Check it on all the lines at once:

.. code-block:: pycon

   >>> lines = pd.DataFrame({"erp": [data.load_gbalo(line=i) for i in (1, 2, 3)] + [field]})
   >>> lines.index = ["L1", "L2", "L3", "L3 bad"]
   >>> raw = wx.SurveyFeatures().fit_transform(lines)
   >>> clean = wx.SurveyFeatures({"erp": both}).fit_transform(lines)
   >>> pd.DataFrame({"raw": raw["magnitude"], "clean": clean["magnitude"]})
              raw   clean
   L1       442.0   399.0
   L2      1130.0   700.0
   L3      1130.0  1000.0
   L3 bad  3500.0  1000.0

The lines without a bad electrode change too, and some of them a lot, because the limit of 1500 ohm.m cuts real rock.
Take away this step, and look again:

.. code-block:: pycon

   >>> gentle = wx.SurveyPipeline([remove_spikes, "erp"])
   >>> clean = wx.SurveyFeatures({"erp": gentle}).fit_transform(lines)
   >>> pd.DataFrame({"raw": raw["magnitude"], "clean": clean["magnitude"]})
              raw   clean
   L1       442.0   442.0
   L2      1130.0  1130.0
   L3      1130.0  1130.0
   L3 bad  3500.0  1130.0

Now only the bad line changes, and it gets back the magnitude of the line without the bad value. This is the pipeline to keep.

Several columns with one method
-------------------------------

Sometimes two profiles cross at a site. Name the columns as you like, give the method of each, and ask for a prefix:

.. code-block:: pycon

   >>> crossed = pd.DataFrame(
   ...     {"north": [data.load_gbalo(line=1)], "east": [data.load_gbalo(line=2)]}, index=["S1"]
   ... )
   >>> two = wx.SurveyFeatures({"north": "erp", "east": "erp"}, prefix=True)
   >>> two.fit_transform(crossed)[["north_power", "east_power"]]
       north_power  east_power
   S1         50.0        40.0

Reuse of the measured features
------------------------------

An inversion takes longer than a model, and a cross-validation repeats it for each part. ``measure`` does it once, and its result goes to all the
models:

.. code-block:: pycon

   >>> features = wx.SurveyFeatures()
   >>> measured = features.measure(sites)
   >>> features.fit_transform(measured)[["power", "ohmic_ratio"]].round(2)
       power  ohmic_ratio
   S1   40.0         0.07
   S2   40.0         0.29

Saving a pipeline
-----------------

A pipeline that is saved with its data can be opened by somebody else next year. The steps must be functions in a file, not
typed in a session:

.. code-block:: pycon

   >>> import joblib
   >>> joblib.dump(both, "line3.joblib")  # doctest: +SKIP
   >>> both = joblib.load("line3.joblib")  # doctest: +SKIP

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 36 18 46

   * - Class and option
     - Default
     - When to change it
   * - ``SurveyPipeline(steps)``
     - needed
     - Functions, objects, names, or pairs ``("name", step)``. The last one is the method
   * - ``SurveyPipeline(reader=)``
     - ``"auto"``
     - Your own function, for a format that WATex does not read
   * - ``SurveyFeatures(methods)``
     - by column name
     - The columns have other names, or need a pipeline
   * - ``prefix``
     - ``False``
     - Two columns have the same method
   * - ``on_error``
     - ``"raise"``
     - ``"skip"`` to go on without the files that fail
   * - ``n_jobs``
     - 1
     - -1 to use all the processors

Complete script for your data
-----------------------------

This script reads a folder whose files are named ``site_method.csv``, removes the spikes of the profiles, and writes the table before and after:
``python study_campaign.py my_folder``. Without a folder, it writes and reads three sites of Gbalo.

.. code-dropdown:: /../scripts/study_campaign.py
   :language: python
   :title: View the script: study_campaign.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   pipeline_campaign

.. code-dropdown:: /../scripts/generate_user_guide_pipeline.py
   :language: python
   :title: View the script of the figure on this page
