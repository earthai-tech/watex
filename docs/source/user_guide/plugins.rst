.. _guide-plugins:

Plug-ins: add your own method
=============================

Your laboratory has a method that WATex does not have, or a correction that every
line needs. A :term:`plug-in` gives it a name. It then works like the methods of
WATex: in a pipeline, in the table of features and in the ranking of sites, and
WATex itself does not change.

.. code-block:: pycon

   >>> import watex as wx
   >>> wx.show_plugins().index.tolist()
   ['erp', 'ves', 'ert', 'ip', 'sip', 'ssip', 'sp', 'sp_section', 'pumping', 'step_test', 'hydraulic_section', 'water']

A step
------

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
   (350.0, 680.0)

The filter moved the station by 10 m, from 360 to 350 m, and took away 40 percent of
the magnitude. A filter is never neutral: compare with and
without it.

A method
--------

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

A name for everybody
--------------------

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
