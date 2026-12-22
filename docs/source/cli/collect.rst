.. _cli-collect:

watex collect
=============

.. rst-class:: wx-app-lead

Join the surveys of many sites in one table, with one row for each site. It is the table that
:ref:`cli-rank` needs.

First run
---------

.. code-block:: console

   $ watex example campaign bagoue
   Written: 10 files in bagoue
   $ watex collect sites.csv --erp "bagoue/profiles/*.csv" --ves "bagoue/soundings/*.csv"
   4 sites, 13 columns
        site  resistivity  power  magnitude shape type   sfi  resistivity_1
   Village_A          321    100        282     V   EC 1.365          251.3
   Village_B          552     40         56     U   NC 1.333            253
   Village_C          185    110        387     U   EC 1.235          251.8
   Village_D          496     60        103     U   CP  1.35          246.7
   Written: sites.csv

The example writes a folder with the profiles and the soundings of four villages, which are
**simulated**. The command reads the eight files, measures each one as :ref:`cli-erp` and :ref:`cli-ves` do,
and writes the table.

The screen shows the first columns only. ``sites.csv`` has them all: the parameters of the profile, then
the layers of the sounding, from ``resistivity_1`` at the top.

Names of the files
------------------

The name of a file is that of its site, so ``profiles/Village_A.csv`` and ``soundings/Village_A.csv`` go in
the same row. A site with only one of them has empty cells for the other.

What you know about the sites
-----------------------------

``--sites`` adds the columns of another table, such as the rock or the coordinates. It needs a column
``site``:

.. code-block:: console

   $ watex collect sites.csv --erp "bagoue/profiles/*.csv" --sites bagoue/places.csv
   4 sites, 7 columns
        site  resistivity  power  magnitude shape type   sfi
   Village_A          321    100        282     V   EC 1.365
   Village_B          552     40         56     U   NC 1.333
   Village_C          185    110        387     U   EC 1.235
   Village_D          496     60        103     U   CP  1.35
   Written: sites.csv

Names of the columns
--------------------

``--erp-columns`` and ``--ves-columns`` are the ``--columns`` of the profiles and of the soundings. All
the files of one kind must have the same names:

.. code-block:: bash

   watex collect sites.csv --erp "profiles/*.csv" --erp-columns Point=station

Files that cannot be used
-------------------------

One bad file stops the command, and the message names it. ``--skip-errors`` leaves it out instead, and
says so. Here the soundings are given as profiles by mistake:

.. code-block:: console

   $ watex collect sites.csv --erp bagoue/profiles/Village_A.csv bagoue/soundings/Village_B.csv --skip-errors
   watex: warning: bagoue/soundings/Village_B.csv is left out: Column 'station' not found, and there are no coordinates to compute it. Columns are: AB/2, resistivity. Name it with --erp-columns "your column=station".
   1 site, 6 columns
        site  resistivity  power  magnitude shape type   sfi
   Village_A          321    100        282     V   EC 1.365
   Written: sites.csv

Options
-------

.. cli-options:: collect

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``No file matches``
     - Check the folder. Keep the quotes around a name with a star.
   * - ``places.csv does not have Village_E``
     - The name of the file and the name in the table differ, perhaps by a space or a capital.

.. seealso::

   :ref:`cli-campaign` uses this table to choose where to drill. In Python, :ref:`guide-learning-surveys`
   explains the features.
