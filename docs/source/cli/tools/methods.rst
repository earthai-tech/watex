.. _cli-methods:

watex methods: list of the methods
==================================

.. rst-class:: wx-app-lead

List the methods that you can use in a terminal.

First run
---------

.. code-block:: console

   $ watex methods
   erp                best place to drill on a resistivity profile
   erp-map            axes and places to check on many lines
   ves                layers under a vertical electrical sounding
   ert                section of the resistivity under a line
   madf               unusual parts of a line, such as a leak
   ip                 section of the polarization, clay or water
   target             leachate, from the resistivity and the IP
   water-content      how much water a waste or a soil holds, with a range
   sip                sections of the phase at several frequencies
   ssip               the same, from raw .SRS recordings
   timelapse          what changed under a line between two dates
   sp                 sources of a self-potential profile
   sp-section         where water leaves and arrives
   inflows            how deep to drill, from old boreholes
   pumping            properties of an aquifer
   step-test          losses and efficiency of a borehole
   hydraulic-section  hydraulic conductivity between boreholes
   water              quality of water samples
   turbidity          suspended matter from the turbidity
   rating             suspended matter from the flow of a river
   gaps               missing values of a river station
   flux               suspended matter that a river carries
   sediment-quality   metals, PAHs and PCBs against limits of toxicity
   contaminants       metals, PAHs and PCBs that a river carries
   budget             part of each tributary, and what is stored
   jar-tests          best dose of coagulant in each jar test
   plant-sensors      wrong values of the sensors of a plant
   dose               dose of coagulant for a new water, with a range
   flood-forecast     turbidity some hours ahead, from the rain
   pit-inflow         water that a mine must pump out of its pit
   water-source       values to plan for, from some samples
   treatment-train    water after several treatments, or the ones to choose
   batches            treated water to release, to hold or to reject
   irrigation         area, salt and metals of an irrigation
   service-cost       price of a cubic metre, and its risk
   water-watch        state of a water, and the alerts to send
   probe-correction   probes corrected from the cleanings
   station-network    where on a river a pollution came in
   station-power      solar panel and battery of a station

Each name is a command: ``watex erp --help`` explains the first one.

Choose a method
---------------

.. list-table::
   :header-rows: 1
   :widths: 52 48

   * - You have
     - Use
   * - One resistivity value at each station of a line
     - ``erp``
   * - The same on several parallel lines
     - ``erp-map``
   * - Readings at one point with AB longer and longer
     - ``ves``
   * - A line of 16 electrodes or more
     - ``ert``, then ``ip`` when it has a chargeability
   * - The same line at two dates
     - ``timelapse``
   * - A phase at several frequencies
     - ``sip``, or ``ssip`` for the ``.SRS`` files
   * - A potential without any current
     - ``sp``, then ``sp-section``
   * - The depths where older boreholes met water
     - ``inflows``
   * - Levels during a pumping
     - ``pumping``, or ``step-test`` with several flows
   * - Pumping tests between boreholes, with a line
     - ``hydraulic-section``
   * - An analysis of a laboratory
     - ``water``
   * - The turbidity or the concentration of a river
     - ``turbidity``, ``gaps``, then ``flux``
   * - The flow of a river and some samples
     - ``rating``
   * - Analyses of the suspended matter or of the sediment
     - ``sediment-quality``, then ``contaminants``
   * - Some samples of a difficult water
     - ``water-source``, then ``treatment-train``
   * - Several stations of one river
     - ``budget``
   * - Probes that measure every hour or less
     - ``probe-correction``, then ``water-watch``

``collect``, ``rank``, ``check`` and ``example`` are not in the list, because they are not methods: they work with the files and the results
of the others.

Methods of other packages
-------------------------

A package can add its own method to WATex. After its installation, the method is in this list, and it
is a command too, with the options of its Python class. Nothing else is needed. :ref:`guide-plugins`
explains how to write one.

A method that is installed but not in the list has a problem. Python lists those that have one, and
``table["problem"]`` says what it is:

.. code-block:: pycon

   >>> import watex as wx
   >>> table = wx.show_plugins("method")
   >>> list(table.index[table["problem"] != ""])
   []

.. seealso::

   :ref:`cli` groups the commands by what they do.
