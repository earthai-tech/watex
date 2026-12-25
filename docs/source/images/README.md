# Figures for the documentation

All these figures were drawn with WATex 2.0, from its example datasets or from simulated data.

- `user_guide/`, `theory/` and `examples/` hold the figures of the documentation pages. `docs/scripts/` has one script for each page, which draws them again.
- `app/` holds pictures of the windows of SBC, drawn by SBC, whose code is in a private repository.
- `cli/` holds what the commands of the CLI pages draw. `docs/scripts/generate_cli.py` runs these commands, and writes their answers in the pages too.
- `readme/` holds the banner of the README. Its source is `docs/design/readme-banner.html`.
- The figures below are in this folder, and are free to use in new pages.

| File | What it shows | Data |
| --- | --- | --- |
| `erp_gbalo_line3.png` | `ResistivityProfiling`: the best station to drill | Gbalo, line 3 |
| `ves_boundiali_se4.png` | `VerticalSounding`: layers and ohmic area | Boundiali, SE4 |
| `ves_four_soundings.png` | `VerticalSounding`: axes that fit the data | Example soundings |
| `pumping_simulated.png` | `PumpingTest` | Simulated |
| `exploration_ranking.png` | `GroundwaterExploration`: ranked sites | Bagoue |
| `ert_simulated.png` | `ERT`: measured, calculated and section | Simulated |
| `ip_simulated.png` | `IP`: clay and salt water | Simulated |
| `sip_simulated.png` | `SIP`: two zones with different relaxation times | Simulated |
| `sip_simulated_spectrum.png` | `SIP`: spectrum of one block | Simulated |
| `sp_sources_simulated.png` | `SelfPotential`: two sources, and one wrong reading | Simulated |
| `sp_section_simulated.png` | `SPSection`: where the water leaves and arrives | Simulated |
| `water_piper_simulated.png` | `WaterQuality`: Piper diagram of five boreholes | Simulated |
| `water_limits_simulated.png` | `WaterQuality`: each value against its limit | Simulated |
