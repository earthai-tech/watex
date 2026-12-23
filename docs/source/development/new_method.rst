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

.. _new-method-rules:

Rules of the options
--------------------

The options are not checked in the code of ``fit``. The class lists the rules, and WATex applies them before ``fit`` starts, with the same messages :ref:`as everywhere <parameters>`:

.. code-block:: pycon

   >>> from watex.base import BaseSurveyModel
   >>> from watex.compat.sklearn import COUNT, POSITIVE, StrOptions
   >>> class Mean(BaseSurveyModel):
   ...     """Average of the values above a limit."""
   ...
   ...     _kind = "Example"
   ...     _results = {"mean": ""}
   ...     _parameter_constraints = {
   ...         "least": [*POSITIVE, None],
   ...         "scale": [StrOptions(["linear", "log"])],
   ...     }
   ...
   ...     def __init__(self, least=None, scale="linear"):
   ...         self.least = least
   ...         self.scale = scale
   ...
   ...     def fit(self, values):
   ...         kept = [v for v in values if v > (self.least or 0)]
   ...         self.mean_ = sum(kept) / len(kept)
   ...         return self._finish([])
   >>> Mean(least=2).fit([1, 3, 5]).mean_
   4.0
   >>> Mean(scale="logs").fit([1, 3, 5])
   Traceback (most recent call last):
   ...
   watex.exceptions.ValidationError: `scale` must be one of 'linear', 'log', got 'logs'. Did you mean 'log'?

The rules are those of scikit-learn: a value is right when it follows one rule of its list. ``watex.compat.sklearn`` has short names for the usual ones: ``NUMBER``, ``POSITIVE``, ``NOT_NEGATIVE``, ``FRACTION``, ``SHARE``, ``COUNT``, ``YES_NO``, ``SEED`` and ``JOBS``. ``whole_from(2, 10)`` gives a whole number with two limits. An option that needs the data to be checked gets the word ``"no_validation"``, and ``fit`` checks it.

A function, or an argument of ``fit``, uses the same rules with a decorator:

.. code-block:: pycon

   >>> from watex.compat.sklearn import validate_params
   >>> @validate_params({"depth": POSITIVE, "n_pipes": COUNT})
   ... def pipe_length(depth, n_pipes=1):
   ...     return depth / n_pipes
   >>> pipe_length(60, n_pipes=2.5)
   Traceback (most recent call last):
   ...
   watex.exceptions.ValidationError: `n_pipes` must be a whole number from 1, got 2.5.

In WATex itself, a test fails when an option of an estimator has no rule.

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
