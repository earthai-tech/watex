.. _cli:

Command line
============

.. rst-class:: wx-app-lead

Run the methods of WATex in a terminal, without writing any Python. One line reads the file of
the field, does the calculation, and writes the table and the figure.

The command ``watex`` comes with the package, so :ref:`installation` is enough. Here it finds
where to drill on a line:

.. code-block:: console

   $ watex example gbalo line.csv --line 3
   Written: line.csv
   $ watex erp line.csv --constraints 360=road --figure line.png
   Electrical resistivity profiling
     station      320 m
     resistivity  930 ohm.m
     power        30 m
     magnitude    750 ohm.m
     shape        V
     type         NC
     sfi          1.073
     (note: Station 360 is more conductive, but it is within 30 m of a
      constraint.)
   Written: line.png

The first command writes a line of the field, Gbalo in Côte d'Ivoire, in a file. The second one
proposes to drill at 320 m, because the road at 360 m leaves no room at the best station.

Surveys
-------

.. list-table::
   :header-rows: 1
   :widths: 6 26 68
   :class: wx-components

   * - No.
     - Command
     - What it finds
   * - 1
     - :ref:`cli-erp`
     - The best place to drill on a :ref:`resistivity profile <guide-profiling>`
   * - 2
     - :ref:`cli-ves`
     - The layers under a :ref:`vertical electrical sounding <guide-sounding>`
   * - 3
     - :ref:`cli-ert`
     - The :ref:`section of the resistivity <guide-ert>` under a line
   * - 4
     - :ref:`cli-timelapse`
     - What :ref:`changed under a line <guide-monitoring>` between two dates or more
   * - 5
     - :ref:`cli-ip`
     - The :ref:`section of the polarization <guide-ip>`, to separate clay from water
   * - 6
     - :ref:`cli-sip`
     - The :ref:`phase at several frequencies <guide-sip>`
   * - 7
     - :ref:`cli-ssip`
     - The same, from :ref:`raw .SRS recordings <guide-ssip>`
   * - 8
     - :ref:`cli-sp`
     - The sources of a :ref:`self-potential profile <guide-self-potential>`

Boreholes and water
-------------------

.. list-table::
   :header-rows: 1
   :widths: 6 26 68
   :class: wx-components

   * - No.
     - Command
     - What it finds
   * - 9
     - :ref:`cli-pumping`
     - The properties of an aquifer, from a :ref:`pumping test <guide-pumping>`, and the flow
       that the borehole can keep for years
   * - 10
     - :ref:`cli-step-test`
     - The losses and the efficiency of a borehole, from a :ref:`step test
       <guide-pumping-steps>`
   * - 11
     - :ref:`cli-water`
     - The :ref:`quality of water samples <guide-water>`, and the treatments that they need
   * - 12
     - :ref:`cli-rank`
     - The :ref:`order in which to drill <guide-exploration>` the sites of a campaign

Tools
-----

.. list-table::
   :header-rows: 1
   :widths: 6 26 68
   :class: wx-components

   * - No.
     - Command
     - What it does
   * - 13
     - :ref:`cli-check`
     - Shows how WATex reads a file, before any calculation
   * - 14
     - :ref:`cli-example`
     - Writes a field dataset of WATex in a file, to try the commands
   * - 15
     - :ref:`cli-methods`
     - Lists the methods, also those of :ref:`other packages <guide-plugins>`

Each command has its page, with an example that you can run and all its options.

Parts of a command
------------------

A command has the name of a method, then the file, then the options. The options have the names,
the defaults and the explanations of the arguments in Python, with ``-`` in place of ``_``:
``n_layers=4`` becomes ``--n-layers 4``. ``watex ves --help`` lists those of a sounding.

These options are the same for all the methods that read a survey, a test or a sample:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Option
     - Use
   * - ``--table FILE``
     - Write the results in a ``.csv`` or ``.xlsx`` file. A section gives one row for each block.
   * - ``--figure FILE``
     - Draw the results in a ``.png``, ``.pdf`` or ``.svg`` file.
   * - ``--view NAME``
     - Choose what the figure of a section shows. ``--view measured,section`` draws both.
   * - ``--columns YOURS=WATEX``
     - Say which column is which, when WATex does not know its name.
   * - ``--sheet NAME``
     - Choose the sheet of an Excel file.
   * - ``-v``, ``-vv``
     - Show the progress, or each step.

``check`` is the first command to run on a new file, because a wrong column gives a wrong
result without any error:

.. code-block:: console

   $ watex example boundiali sounding.csv --sounding SE4
   Written: sounding.csv
   $ watex check ves sounding.csv
   33 rows, read as ves
    ab2  mn2  resistivity
    1.0  0.4        104.0
    2.0  0.4         70.0
    3.0  0.4         50.0
    4.0  0.4         39.0
    3.0  1.0         53.0

Several files
-------------

``sip`` and ``ssip`` take the files of one line together, by their names or with a pattern.
``timelapse`` takes a date before each file. In Git Bash, in PowerShell and on Linux:

.. code-block:: bash

   watex sip "L1_F*.dat" --topography elevation.csv --figure phase.png
   watex timelapse March=march.dat June=june.dat --figure changes.png

To treat each file of a folder on its own, repeat the command. In Git Bash and on Linux:

.. code-block:: bash

   for file in profiles/*.csv; do
     watex erp "$file" --table "${file%.csv}_result.csv"
   done

End of a command
----------------

Results go to the standard output. Warnings and errors go to the standard error, after ``watex:``.
A script can read the exit code:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Code
     - Meaning
   * - 0
     - The calculation is done.
   * - 1
     - The file or a value is not correct. The message says what to change.
   * - 2
     - The command is not correct, such as an option that does not exist.

Terminal, window or Python
--------------------------

All three do the same calculations, so you can start in one and continue in another.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Use
     - When
   * - The command ``watex``
     - The same calculation on many files, or a line in a script
   * - :ref:`SBC <app>`
     - You want to see the curves, correct the data and move the layers with the mouse
   * - :ref:`Python <user-guide>`
     - You need the results in another calculation, such as the :ref:`interval of a zone
       <guide-ert-explore>` or a :ref:`pipeline <guide-pipeline>`

.. toctree::
   :hidden:
   :caption: Surveys

   erp
   ves
   ert
   timelapse
   ip
   sip
   ssip
   sp

.. toctree::
   :hidden:
   :caption: Boreholes and water

   pumping
   step_test
   water
   rank

.. toctree::
   :hidden:
   :caption: Tools

   check
   example
   methods
