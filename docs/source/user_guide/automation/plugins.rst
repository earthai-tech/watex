.. _guide-plugins:

Plug-ins
========

Your laboratory has a method that WATex does not have, or a correction that every
line needs. A :term:`plug-in` gives it a name. It then works like the methods of
WATex: in a pipeline, in the table of features and in the ranking of sites, and
WATex itself does not change.

.. code-block:: pycon

   >>> import watex as wx
   >>> wx.show_plugins().index.tolist()
   ['erp', 'erp_map', 'ves', 'ert', 'madf', 'ip', 'target', 'water_content', 'sip', 'ssip', 'sp', 'sp_section', 'inflows', 'pumping', 'step_test', 'hydraulic_section', 'water', 'turbidity', 'rating', 'gaps', 'flux', 'sediment_quality', 'contaminants', 'budget']

Step of a pipeline
------------------

For one session, :func:`~watex.register_plugin` is enough. This step replaces each
value by the median of three neighbours, which removes single peaks:

.. code-block:: pycon

   >>> @wx.register_plugin("smooth")
   ... def smooth(profile):
   ...     rho = profile["resistivity"]
   ...     profile["resistivity"] = rho.rolling(3, 1, True).median()
   ...     return profile
   >>> line = wx.datasets.load_gbalo(line=3)
   >>> pipeline = wx.SurveyPipeline(["smooth", "erp"]).fit(line)
   >>> pipeline.station_, pipeline.magnitude_
   (350.0, 68.0)

The filter moved the station by 10 m, from 360 to 350 m, and took away 40 percent of
the magnitude. A filter is never neutral: compare with and
without it.

New method
----------

A method is a class made from :class:`watex.base.BaseSurveyModel`. It names its
kind, lists its results, and has a ``fit``. This one measures how much a profile
changes from one station to the next:

.. code-block:: pycon

   >>> import numpy as np
   >>> from watex.base import BaseSurveyModel
   >>> from watex.io import read_erp
   >>> class Roughness(BaseSurveyModel):
   ...     """Measure how much a profile changes along the line."""
   ...
   ...     _kind = "Roughness of a profile"
   ...     _results = {"roughness": ""}
   ...     _reader = staticmethod(read_erp)
   ...
   ...     def fit(self, data):
   ...         self.data_ = read_erp(data)
   ...         steps = np.diff(np.log(self.data_["resistivity"]))
   ...         self.roughness_ = float(np.sqrt(np.mean(steps**2)))
   ...         return self._finish(self.data_.attrs["log"])
   >>> print(Roughness().fit(line).summary())
   Roughness of a profile
     roughness  0.4079

``summary``, ``to_frame`` and ``set_params`` come with the base class. ``_results``
gives the unit of each result: ``roughness`` there is ``roughness_`` on the object.
``_finish`` ends every ``fit``. It keeps the log and checks that no result is
missing.

:func:`~watex.check_plugin` tests that the class follows the rules, such as options
that ``fit`` does not change. It says nothing when all is right, so put it in the
tests of your package. The class must be in a file, not typed in a session,
because the test also saves it:

.. code-block:: pycon

   >>> wx.check_plugin(Roughness, line)  # doctest: +SKIP

Distribution in a package
-------------------------

To share a plug-in, put it in a package and declare it in its ``pyproject.toml``:

.. code-block:: toml

   [project.entry-points."watex.methods"]
   roughness = "my_package:Roughness"

   [project.entry-points."watex.steps"]
   smooth = "my_package:smooth"

After ``pip install my_package``, the names appear in ``show_plugins()`` for
everyone who has the package, and nothing has to be imported:

.. code-block:: pycon

   >>> wx.SurveyFeatures({"erp": "roughness"})  # doctest: +SKIP

The names of WATex always win. If a later version takes the name of your plug-in,
the column ``problem`` of ``show_plugins()`` says so.


Method in the table of features
-------------------------------

After a name is given, the method works wherever ``"erp"`` does. ``_results`` becomes the columns:

.. code-block:: pycon

   >>> import pandas as pd
   >>> _ = wx.register_plugin("roughness", Roughness)
   >>> lines = pd.DataFrame(
   ...     {"erp": [wx.datasets.load_gbalo(line=i) for i in (1, 2, 3)]},
   ...     index=["L1", "L2", "L3"],
   ... )
   >>> lines["rough"] = lines["erp"]
   >>> table = wx.SurveyFeatures({"erp": "erp", "rough": "roughness"})
   >>> table.fit_transform(lines)[["magnitude", "roughness"]].round(2)
       magnitude  roughness
   L1      442.0       0.09
   L2      113.0       0.32
   L3      113.0       0.41

.. figure:: /images/user_guide/plugin_roughness.png
   :alt: Three profiles with their roughness.
   :align: center
   :width: 95%

   The three lines of Gbalo on a logarithmic axis, with the number that the new method gives to each.

A ranking or a model can now use ``roughness`` beside the features of WATex. Test it as any other feature: leave it out, and see if the
score in new areas falls (:ref:`guide-learning`).

Step with options
-----------------

A function has no option that ``set_params`` can change. A class with ``transform`` has:

.. code-block:: pycon

   >>> from sklearn.base import BaseEstimator
   >>> @wx.register_plugin("limit")
   ... class Limit(BaseEstimator):
   ...     """Cut the values above a limit."""
   ...
   ...     def __init__(self, highest=150):
   ...         self.highest = highest
   ...
   ...     def fit(self, profile, y=None):
   ...         return self
   ...
   ...     def transform(self, profile):
   ...         rho = profile["resistivity"].clip(upper=self.highest)
   ...         return profile.assign(resistivity=rho)
   >>> pipeline = wx.SurveyPipeline(["limit", "erp"])
   >>> for highest in (80, 150, 300):
   ...     pipeline = pipeline.set_params(limit__highest=highest).fit(line)
   ...     print(highest, pipeline.magnitude_)
   80 30.0
   150 100.0
   300 113.0

Check of a plug-in
------------------

:func:`~watex.check_plugin` lists all the mistakes at once. This step changes the data of the user, and has no
documentation:

.. code-block:: pycon

   >>> from watex.exceptions import ValidationError
   >>> def careless(profile):
   ...     profile["resistivity"] *= 2
   ...     return profile
   >>> try:
   ...     wx.check_plugin(careless, line)
   ... except ValidationError as error:
   ...     print(str(error).split("\n", 1)[1])
   - It has no docstring.
   - It changes the data of the user.

Parts of a method
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 18 56

   * - Name in the class
     - Needed
     - What WATex does with it
   * - ``_kind``
     - yes
     - The title of ``summary()``
   * - ``_results``
     - yes
     - The results and their units: ``summary()``, ``to_frame()`` and the table of features
   * - ``_reader``
     - for files
     - The function that reads a file before the first step of a pipeline
   * - ``__init__``
     - with options
     - Only keeps the options. Check them in ``fit``
   * - ``fit(data, ...)``
     - yes
     - Calculates, sets the names that end with an underscore, and returns ``self._finish(log)``
   * - ``plot(ax=None)``
     - no
     - Draws on ``ax`` and returns it

Complete script for a package
-----------------------------

This file holds the method and the step of this page, with a test. Copy it in a folder ``my_package``, beside the ``pyproject.toml`` above, and
replace the calculation by yours. ``python study_plugin.py`` runs the test.

.. code-dropdown:: /../scripts/study_plugin.py
   :language: python
   :title: View the script: study_plugin.py

.. code-dropdown:: /../scripts/generate_user_guide_plugins.py
   :language: python
   :title: View the script of the figure on this page
