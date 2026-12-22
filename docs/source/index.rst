:html_theme.sidebar_secondary.remove: true

WATex documentation
===================

.. raw:: html

   <div class="wx-home">
   <section class="wx-hero">
     <div class="wx-wrap wx-hero-grid">
       <div>
         <p class="wx-hero-title">Find <em>groundwater</em>
           before you drill</p>
         <p class="wx-hero-text">WATex reads your electrical surveys and
           pumping tests, shows what is under the ground, and ranks the
           places to drill. It says how sure it is of each answer.</p>
         <p class="wx-actions">
           <a class="wx-btn" href="getting_started/quickstart.html">Run a
             first study</a>
           <a class="wx-btn wx-btn--plain"
              href="getting_started/installation.html">Install</a>
           <a class="wx-btn wx-btn--plain"
              href="user_guide/index.html">User guide</a>
         </p>
       </div>
       <div>

.. raw:: html
   :file: _static/home/ground.svg

.. raw:: html

         <p class="wx-ground-note">The curve is measured. The ground under
           it is a drawing of what the low resistivity may mean.</p>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>What do you want to know?</h2>
       <p class="wx-lead">Start from your question. Each one leads to a
         method, with an example that runs as it is.</p>
       <div class="wx-questions">
         <a class="wx-question" href="user_guide/profiling.html">
           <b>Where should I drill on this line?</b>
           <span>Resistivity profile (ERP)</span></a>
         <a class="wx-question" href="user_guide/sounding.html">
           <b>How deep is the rock?</b>
           <span>Vertical sounding (VES)</span></a>
         <a class="wx-question" href="user_guide/ert.html">
           <b>What does the ground look like in section?</b>
           <span>Tomography (ERT)</span></a>
         <a class="wx-question" href="user_guide/ip.html">
           <b>Is it clay or water?</b>
           <span>Induced polarization (IP, SIP)</span></a>
         <a class="wx-question" href="user_guide/self_potential.html">
           <b>Where does the water move?</b>
           <span>Self-potential (SP)</span></a>
         <a class="wx-question" href="user_guide/survey_design.html">
           <b>Will my survey see the target?</b>
           <span>Simulation</span></a>
         <a class="wx-question" href="user_guide/pumping.html">
           <b>How much can this borehole give for years?</b>
           <span>Pumping tests</span></a>
         <a class="wx-question" href="user_guide/water_quality.html">
           <b>Can people drink this water?</b>
           <span>Water quality</span></a>
         <a class="wx-question" href="user_guide/exploration.html">
           <b>Which village should we drill first?</b>
           <span>Prediction and ranking</span></a>
       </div>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>From the field to the borehole</h2>
       <p class="wx-lead">All these figures come from one call to
         <code>plot</code>, on example data or on a simulated ground.</p>
       <div class="wx-cards">
         <a class="wx-card" href="user_guide/profiling.html">
           <img src="_static/home/card-profile.png" loading="lazy"
                alt="A profile with its drilling station">
           <div><h3>Profiles</h3>
             <p>The best station, and the next one when a road or a house
               is in the way.</p></div></a>
         <a class="wx-card" href="user_guide/sounding.html">
           <img src="_static/home/card-sounding.png" loading="lazy"
                alt="A sounding curve with its layers">
           <div><h3>Soundings</h3>
             <p>The layers under a point, with the interval of each
               thickness and resistivity.</p></div></a>
         <a class="wx-card" href="user_guide/ert.html">
           <img src="_static/home/card-section.png" loading="lazy"
                alt="A resistivity section with two conductive bodies">
           <div><h3>Sections</h3>
             <p>ERT from Res2dinv files, WDA files or tables, with the
               hills and the names of the stations.</p></div></a>
         <a class="wx-card" href="user_guide/ip.html">
           <img src="_static/home/card-polarization.png" loading="lazy"
                alt="The same section, where only one body is polarized">
           <div><h3>Polarization</h3>
             <p>The same section with IP: of two conductive bodies, only
               the clay remains.</p></div></a>
         <a class="wx-card" href="user_guide/pumping.html">
           <img src="_static/home/card-pumping.png" loading="lazy"
                alt="A step test with the losses of the aquifer and borehole">
           <div><h3>Pumping tests</h3>
             <p>The aquifer, the losses of the borehole, and the flow that
               it can keep.</p></div></a>
         <a class="wx-card" href="user_guide/exploration.html">
           <img src="_static/home/card-ranking.png" loading="lazy"
                alt="Sites ranked by their expected flow">
           <div><h3>Ranked sites</h3>
             <p>The chance of success of each site, tested in areas that
               the model did not see.</p></div></a>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>One pattern for every method</h2>
       <p class="wx-lead">Create, <code>fit</code>, read the results. The
         outputs below are real: the documentation is run as a test at each
         change of the code.</p>
     </div>

.. container:: wx-try

   .. tab-set::

      .. tab-item:: Choose a station

         .. code-block:: pycon

            >>> import watex as wx
            >>> line = wx.datasets.load_gbalo(line=3)
            >>> erp = wx.ResistivityProfiling(constraints={360: "waste site"})
            >>> print(erp.fit(line).summary())
            Electrical resistivity profiling
              station      320 m
              resistivity  930 ohm.m
              power        30 m
              magnitude    750 ohm.m
              shape        V
              type         NC
              sfi          1.073
              (note: Station 360 is more conductive, but it is within 30 m of a constraint.)

      .. tab-item:: Find the layers

         .. code-block:: pycon

            >>> sounding = wx.datasets.load_boundiali(sounding="SE4")
            >>> ves = wx.VerticalSounding(n_layers=3).fit(sounding)
            >>> print(ves.summary())
            Vertical electrical sounding
              resistivity  123.7, 34.83, 936.2 ohm.m
              thickness    0.8327, 29.25 m
              depth        0.8327, 30.08 m
              misfit       2.331 %
              ohmic_area   571 ohm.m2
              ohmic_ratio  0.09438
              (layer 1: 95% interval 108 to 142 ohm.m, 0.746 to 0.929 m thick)
              (layer 2: 95% interval 32.4 to 37.5 ohm.m, 24.7 to 34.7 m thick)
              (layer 3: 95% interval 160 to 5490 ohm.m)

      .. tab-item:: Test a survey

         .. code-block:: pycon

            >>> plan = wx.make_survey("wenner", n_electrodes=24, spacing=5)
            >>> mesh = wx.Mesh2D.from_survey(plan)
            >>> rho = mesh.fill(300)
            >>> rho[mesh.box(depth=(0, 5))] = 50
            >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
            >>> print(wx.ERT().fit(line).summary())
            Electrical resistivity tomography
              misfit      2.765 %
              abs_error   2.407 %
              n_data      54
              n_doubtful  2
              n_iter      6

      .. tab-item:: Chain the steps

         .. code-block:: pycon

            >>> def cut_peaks(profile):
            ...     rho = profile["resistivity"]
            ...     profile["resistivity"] = rho.clip(upper=1500)
            ...     return profile
            >>> line = wx.datasets.load_gbalo(line=3)
            >>> pipeline = wx.SurveyPipeline([cut_peaks, "erp"]).fit(line)
            >>> pipeline.station_, pipeline.fit_log_
            (360.0, ["Step 'cut_peaks' was applied."])

.. raw:: html

   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <div class="wx-columns">
         <div><h3>Learn</h3><ul>
           <li><a href="getting_started/index.html">Getting started</a></li>
           <li><a href="getting_started/field_files.html">Read your
             files</a></li>
           <li><a href="user_guide/index.html">User guide</a></li></ul></div>
         <div><h3>Understand</h3><ul>
           <li><a href="theory/index.html">Scientific background</a></li>
           <li><a href="glossary.html">Glossary</a></li>
           <li><a href="references.html">References</a></li></ul></div>
         <div><h3>Look up</h3><ul>
           <li><a href="api/index.html">API reference</a></li>
           <li><a href="theory/index.html#theory-methods">Assumptions of
             each method</a></li>
           <li><a href="release_notes/index.html">Release notes</a></li>
           </ul></div>
         <div><h3>Extend</h3><ul>
           <li><a href="user_guide/pipeline.html">Pipelines</a></li>
           <li><a href="user_guide/plugins.html">Plug-ins</a></li>
           <li><a href="development/index.html">Development</a></li>
           </ul></div>
       </div>
       <p class="wx-cite">WATex in your research? Cite Kouadio, Liu and Liu
         (2023), <em>SoftwareX</em>,
         <a href="https://doi.org/10.1016/j.softx.2023.101367">doi:10.1016/j.softx.2023.101367</a>.
         Version 2.0 is in development and can still change.</p>
     </div>
   </section>
   </div>

.. toctree::
   :hidden:
   :maxdepth: 2

   Get started <getting_started/index>
   User guide <user_guide/index>
   Theory <theory/index>
   API <api/index>
   Development <development/index>
   Release notes <release_notes/index>
   Glossary <glossary>
   References <references>
