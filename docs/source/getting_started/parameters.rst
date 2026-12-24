.. _parameters:

Checks of the parameters
========================

A wrong option can give a wrong section without any warning. So WATex checks every option before it reads the data and before the calculation starts. The message gives the name of the option, what it accepts, and the value that you wrote.

First example
-------------

An error of 5 percent is written 0.05:

.. code-block:: pycon
   :class: wx-wrap

   >>> import watex as wx
   >>> line = wx.datasets.load_gbalo(line=1)
   >>> sounding = wx.datasets.load_boundiali()
   >>> wx.VerticalSounding(error=5).fit(sounding)
   Traceback (most recent call last):
   ...
   watex.exceptions.ValidationError: `error` must be a number between 0 and 1, got 5. It is a part of 1, so 5 percent is 0.05.

The check is in ``fit``, as in scikit-learn, and not when you create the object. This lets ``set_params``, pipelines and searches change the options first.

Usual mistakes
--------------

Three mistakes come back often, and the message helps with each one. The first is a number between quotes, for example from a file or a form:

.. code-block:: pycon
   :class: wx-wrap

   >>> wx.VerticalSounding(n_layers="4").fit(sounding)
   Traceback (most recent call last):
   ...
   watex.exceptions.ValidationError: `n_layers` must be a whole number from 1 or 'auto', got '4'. Write it without quotes.

The second is a small error in a name:

.. code-block:: pycon
   :class: wx-wrap

   >>> wx.VerticalSounding(array="schlumberge").fit(sounding)
   Traceback (most recent call last):
   ...
   watex.exceptions.ValidationError: `array` must be one of 'schlumberger', 'wenner', got 'schlumberge'. Did you mean 'schlumberger'?

The third is ``"no"`` in place of ``False``. For Python, a text that is not empty is true, so ``robust="no"`` would do the opposite of what it says:

.. code-block:: pycon
   :class: wx-wrap

   >>> wx.ERT(robust="no").fit(line)
   Traceback (most recent call last):
   ...
   watex.exceptions.ValidationError: `robust` must be True or False, got 'no'.

Words of the messages
---------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The message says
     - Values that are accepted
   * - a number above 0
     - 0.5 or 20, but not 0
   * - a number, 0 or more
     - The same, and 0
   * - a number between 0 and 1
     - A part of 1, such as 0.03. The limits 0 and 1 are refused
   * - a number from 0 to 1
     - The same, with 0 and 1
   * - a whole number from 1
     - 1, 2, 3... but not 2.0 or ``True``
   * - ... or None
     - ``None`` too: WATex then chooses the value itself, or leaves the option out

Missing and infinite numbers are always refused.

Values that depend on the data
------------------------------

Some values can be judged only with the measurements. A station must exist on the profile, for example. These checks come after the file is read:

.. code-block:: pycon
   :class: wx-wrap

   >>> wx.ResistivityProfiling(station=83).fit(line)
   Traceback (most recent call last):
   ...
   watex.exceptions.ValidationError: No station at 83 m. The nearest one is at 80 m.

A value that is accepted is not always a good one. ``n_layers=8`` is a whole number, but few soundings can show eight layers. The chapters of the :ref:`user guide <user-guide>` explain how to choose.

Errors in a script
------------------

:class:`~watex.exceptions.ValidationError` is also a ``ValueError``, so a script that treats many files can catch it:

.. code-block:: pycon
   :class: wx-wrap

   >>> for error in (0.05, 5):
   ...     try:
   ...         ves = wx.VerticalSounding(error=error).fit(sounding)
   ...     except ValueError as problem:
   ...         print("refused:", problem)
   ...     else:
   ...         print("layers:", ves.n_layers)
   layers: 3
   refused: `error` must be a number between 0 and 1, got 5. It is a part of 1, so 5 percent is 0.05.

To give rules to the options of your own method, see :ref:`new-method-rules`.
