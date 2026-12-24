.. _guide-processing-points:

Soundings and profiles
======================

A sounding often has two values at the same AB/2, because the operator changed MN or measured twice.

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> field = pd.DataFrame(
   ...     {
   ...         "ab2": [1, 2, 3, 3, 5, 8],
   ...         "mn2": [0.4] * 6,
   ...         "resistivity": [90, 80, 70, 72, 60, 58],
   ...     }
   ... )
   >>> work = wx.DataProcessor(["repeats"]).fit(field)
   >>> work.n_data_
   5
