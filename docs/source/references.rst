.. _references:

References
==========

Cite WATex
----------

If WATex is part of your work, cite the software, and the method that you used:

.. code-block:: pycon

   >>> import watex as wx
   >>> print(wx.cite(format="bibtex"))
   @article{kouadio2023,
     author = {Kouadio, Kouao Laurent and Liu, Jianxin and Liu, Rong},
     title = {{watex: machine learning research in water exploration}},
     journal = {SoftwareX},
     year = {2023},
     volume = {22},
     pages = {101367},
     doi = {10.1016/j.softx.2023.101367}
   }

``wx.cite("erp.anomaly")`` gives the reference of a method. The names are in
:ref:`the table of the methods <theory-methods>`.

Publications behind the methods
-------------------------------

.. method-references::

The straight line of :ref:`theory-pumping` comes from Cooper, H. H.; Jacob, C. E.
(1946). A generalized graphical method for evaluating formation constants and
summarizing well-field history. Transactions, American Geophysical Union, 27,
526-534. https://doi.org/10.1029/TR027i004p00526
