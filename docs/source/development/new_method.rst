.. _new-method:

A new method
============

A method of WATex follows the rules that make :ref:`the pattern <quickstart>` the same
everywhere:

- the options go in ``__init__`` and ``fit`` does not change them;
- the results end with an underscore and are listed in ``_results`` with their units;
- what the code decides for the user goes to ``fit_log_``;
- the publication is registered beside the code, with its assumptions, so that
  :func:`~watex.cite` and :ref:`the table of the methods <theory-methods>` find it.

:func:`~watex.check_plugin` tests these rules. Write the method as a
:ref:`plug-in <guide-plugins>` first: it works at once, and joins WATex later without
a change.

.. _new-method-progress:

Progress of the method
----------------------

A method that inherits from :class:`~watex.base.BaseSurveyModel` is followed as soon as it has the option ``verbose``, the last one of its ``__init__``. The bar, the time, the errors and ``fit_history_`` come with it. The code only says what it does, through :func:`~watex.api.current_tracker`:

.. code-block:: pycon

   >>> from watex.api import current_tracker
   >>> from watex.base import BaseSurveyModel
   >>> class Halving(BaseSurveyModel):
   ...     """Divide a number by two until it is small."""
   ...
   ...     _kind = "Example"
   ...     _results = {"value": ""}
   ...
   ...     def __init__(self, *, max_iter=10, verbose=None):
   ...         self.max_iter = max_iter
   ...         self.verbose = verbose
   ...
   ...     def fit(self, start):
   ...         value = start
   ...         tracker = current_tracker()
   ...         with tracker.stage("search", self.max_iter) as stage:
   ...             for _ in range(self.max_iter):
   ...                 value = value / 2
   ...                 stage.step(misfit=value)
   ...                 if value < 1:
   ...                     stage.end("converged")
   ...                     break
   ...         self.value_ = value
   ...         return self._finish([])
   >>> model = Halving().fit(6.0)
   >>> model.fit_history_[["stage", "step", "misfit"]]
       stage  step  misfit
   0  search     1    3.00
   1  search     2    1.50
   2  search     3    0.75

A function that ``fit`` calls can use ``current_tracker()`` too, so ``verbose`` does not go through every function. Outside of a ``fit``, it does nothing.

- ``stage(name, total)`` opens a part of the work, with a bar if there is a ``total``. Use ``lines=False`` for hundreds of short steps.
- ``loop(items, name)`` is a ``for`` loop with a bar.
- ``info`` writes a decision from level 2, and ``debug`` a detail at level 3.

For a long method other than ``fit``, add the decorator :func:`~watex.api.tracked`. Do not use ``print``: it cannot be silenced, and it breaks the bar.
