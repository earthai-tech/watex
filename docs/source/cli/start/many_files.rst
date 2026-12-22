.. _cli-many-files:

Many files and scripts
======================

.. rst-class:: wx-app-lead

Run the same command on all the files of a folder, and keep the commands of a study in a script.

One result for each file
------------------------

``watex collect`` is enough when you want one table: see :ref:`watex collect <cli-collect>`. To have a figure and a
result for each file, repeat the command. In Git Bash, on Linux and on macOS:

.. code-block:: bash

   mkdir -p results
   for file in profiles/*.csv; do
     name=$(basename "$file" .csv)
     watex erp "$file" --figure "results/$name.png" --table "results/$name.csv"
   done

In PowerShell:

.. code-block:: powershell

   New-Item -ItemType Directory -Force results
   Get-ChildItem profiles/*.csv | ForEach-Object {
     $name = $_.BaseName
     watex erp $_.FullName --figure "results/$name.png" --table "results/$name.csv"
   }

The quotes matter when a name has a space.

Files that belong together
--------------------------

``sip``, ``ssip`` and ``collect`` take several files at once. They understand a star themselves, so it
works in every terminal, also where Windows does not replace it. Keep it between quotes:

.. code-block:: bash

   watex sip "L1_F*.dat" --figure phase.png

A script that stops at the first error
--------------------------------------

A command that fails returns a code that is not 0. In Bash, ``set -e`` stops the script there, so a later
step never uses an old file:

.. code-block:: bash

   #!/usr/bin/env bash
   set -e
   watex collect sites.csv --erp "profiles/*.csv" --sites places.csv
   watex rank known.csv --candidates sites.csv --random-state 0 --table order.csv --figure order.png

Keep this file with the data. A year later, it says how the results were made.

A record of what was done
-------------------------

The results go to the standard output, and the warnings to the standard error. These lines keep both in
one file, with the version of WATex:

.. code-block:: bash

   watex --version > study.log
   watex erp line.csv >> study.log 2>&1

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
   * - 130
     - You stopped the command with Ctrl+C.

Long calculations
-----------------

``-v`` shows the progress of an inversion. Several commands can also run at the same time, one for each
processor. In Bash, four at a time:

.. code-block:: bash

   ls lines/*.dat | xargs -P 4 -I {} watex ert {} --figure {}.png

.. seealso::

   A study that needs a condition or a correction of the data is easier with a
   :ref:`pipeline <guide-pipeline>` in Python.
