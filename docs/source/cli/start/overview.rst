.. _cli-overview:

Overview of the commands
========================

.. rst-class:: wx-app-lead

What all the commands have in common: how to write them, what they answer, and how to find help.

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

What a command does
-------------------

Every method follows the same four steps, so a new command feels like the others:

1. **It reads the file**, finds the columns by their names, and says when it took a column under another
   name.
2. **It calculates**, with the settings that you give or their defaults.
3. **It prints a short result**, then the notes. Read the notes: they say what makes the result doubtful.
4. **It writes** the table and the figure that you ask for, and nothing else.

Your file is never changed. An old result with the same name is replaced without a question, so give each
trial its own name when you want to compare them.

Results, warnings and errors
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - On the screen
     - Meaning
   * - A title, then names and values
     - The result, the same as ``summary()`` in Python
   * - ``(note: ...)``
     - Something to know about this result, such as a station chosen beside a constraint
   * - ``watex: warning:``
     - The calculation continues, but a value is unusual. Check it before you use the result.
   * - ``watex: error:``
     - The calculation stopped. The message says what to change, with the name of the option.
   * - ``Written:``
     - A file is on the disk.

An error looks like this:

.. code-block:: console

   $ watex erp nothing.csv
   watex: error: [Errno 2] No such file or directory: 'nothing.csv'

Help in the terminal
--------------------

.. code-block:: bash

   watex --help             # the commands
   watex ves --help         # all the options of one command
   watex methods            # the methods, with those of other packages
   watex --version

The help gives the default of each option, and always belongs to the version that you have. These pages belong
to the version in the corner of the site.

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

If ``watex`` is not found
-------------------------

- The environment is not active. With conda: ``conda activate`` and its name.
- The package was installed before the command existed. Install it again, as in :ref:`installation`.
- ``python -m watex`` does the same as ``watex``, with the Python that you choose.

.. seealso::

   :ref:`cli-files` for what a file must look like, and :ref:`cli-campaign` for five commands in a row.
