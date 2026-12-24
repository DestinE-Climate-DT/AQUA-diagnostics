# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)

## [Unreleased]
Unreleased in the current development version (target v0.29.0):

Main changes:
1. Output option `rebuild` renamed `overwrite`: `output.rebuild` is still read with a deprecation warning, the Python keyword `rebuild=` is removed and custom experiment kind files must rename it (#649)
2. Require aqua-core>=1.3.2 and support Python 3.15, with lazy imports of the tools (#663)

Complete list:
- Histogram, Ocean Drift and Ocean Stratification: with `plot_only` each missing netCDF file is logged as an error (#666)
- Require aqua-core>=1.3.2; Python 3.15 is supported and used by the conda lock and by the PR, nightly and cross-check tests (#663)
- Lazy imports (PEP 810) on Python 3.15: the public names of `aqua.diagnostics` are loaded when first used, `import aqua.diagnostics` goes from about 2.5 s to 0.6 s (#663)
- CI: `environment.yml` lists `python` again so that the conda lock is solved for the latest supported Python, and the test runner fails when the environment has another Python than the requested one (#654)
- Diagnostics: output option `rebuild` renamed `overwrite` in the configuration files and the Python API (#649)
- SeaIce: simplify regional sea ice extent and volume calculations (#629)
- SeaIce: simplify regional fraction and thickness maps (#645)
- SeaIce: avoid repeated regional integration when computing seasonal cycles with standard deviations (#643)
- SeaIce: the CLI honours `save_netcdf` and `dpi`, and a failing dataset, reference or figure no longer stops the others (#647)
- The CLI skips only the part that fails, for Histogram (#637), LatLonProfiles (#640) and Trends (#646)
- Ocean trends: graphical improvements for multi-level (polar projections, colormaps, layout, description) and zonal plots (units, depth label, per-region CLI execution) (#610)
- Histogram: `load` method and `plot_only` to plot from saved netCDF; `save_netcdf: false` now respected (#642)
- Teleconnections: simplification of the cli to avoid code redundancy; a failing teleconnection no longer stops the others (#181)
- OutputSaver: NetCDF files are always written from a Dataset, `save_netcdf` refuses a DataArray, which `Diagnostic.save_netcdf` converts (#613)
- Biases: CLI optimization for try/except (#563)
- Diagnostic base: `retrieve` raises `NoDataError` instead of `ValueError` when no data is found (#563)
- CI: a manually launched conda relock relocks the branch selected in the Actions tab instead of always `main` (#592)
- Ocean3d, Ensemble: centralized legend in drift, stratification and ensemble timeseries; one set of coordinate labels on MLD maps (#620)
- VariabilityMap: new tool for the standard deviation along time of any 2D variable, replacing `SshVariabilityCompute` and `SshVariabilityPlot` (#207)
- Ensemble: `aqua analysis ensemble` reads the configuration files of the diagnostics, with its plot settings in an `ensemble_plot` block, and writes its outputs with the folders and names of the realizations (#625)

## [v0.28.0]

Main changes:
1. Require aqua-core>=1.3.0: AQUA-diagnostics is installed as the `diagnostics` project, existing installations must be recreated with `aqua install` (#589)
2. ECmean: new default climatologies `EC26-CMIP-HR` and `EC26-CMIP`, results not comparable with previous versions (#619)
3. `aqua analysis ensemble` follows `--kind` and adds seasonal maps, latitude profiles and seasonal cycles (#554)
4. New Europe collection (#595) and DMI (Indian Ocean Dipole) teleconnection index (#276)
5. AQUA-friends documentation section for diagnostics developed outside AQUA-diagnostics (#622)

Complete list:
- Projects: install as the `diagnostics` project (plugin contract v2 of aqua-core 1.3): the folders are declared by owner (`project`, `exclusive`, `shared`), tool files are read from the shared `tools/<tool>` whatever the active project, analysis configs use `${AQUA_PROJECT}`, CLIs without `--config` read their template from `templates/collections`. Requires `aqua-core>=1.3.0`: existing installations must be recreated with `aqua install` (#589)
- Biases: much faster statistical significance t-test, vectorised over grid points (#621)
- Ocean3d: graphical improvements for stratification profiles and MLD maps (#608)
- Ocean3d: graphical improvements for Ocean timeseries (#594)
- Documentation: AQUA-friends section for diagnostics developed outside AQUA-diagnostics (#622)
- Diagnostic base: simplify time bound selection in `retrieve` with a single `_select_period` method and `effective_bounds` in `time_util`; a std period with only one date no longer crashes, a period with no data raises `NotEnoughDataError` (#548)
- Boxplots: centering values into the boxes (#611)
- Ensemble: seasonal climatology maps in `aqua analysis ensemble`, enabled with `seasons: true` in the `biases` params (#554)
- Ensemble: latitude profiles and seasonal cycles with `EnsembleProfiles` and `PlotEnsembleProfiles`, zonal means for the atmosphere 3D collection and sea ice maps in `aqua analysis ensemble`; missing realizations are reported (#554)
- Ensemble: `aqua analysis ensemble` uses jinja collection configs, so the references follow `--kind` as in `aqua analysis` (#554)
- ECmean: require ecmean>=0.3.1 and switch to the new default climatologies `EC26-CMIP-HR` (PIs) and `EC26-CMIP` (global means), replacing `EC24` and `EC23`; results are not comparable with previous versions (#619)
- ECmean: the global mean is checked to be finite (#583)
- Boxplots: the units option of a variable group no longer crashes, and the anomaly y-axis label uses the data units (#606)
- Trends: colorbar and units configurable per variable (#604)
- PlotBase: first centralised plot class version (#577)
- Teleconnections: new DMI (Indian Ocean Dipole) index with regression and correlation maps, run by `aqua analysis` together with ENSO in the renamed `config-teleconnections-ocean` collection config (#276)
- New Europe collection (#595)
- OutputSaver: load_netcdf date check fix (#593)

## [v0.27.0]

Main changes:
1. Experiment kinds of `aqua analysis --kind` rewritten as `default` + overrides, with new CMIP6/CMIP7 and HighResMIP kinds; `scenario` removed
2. Polygon regions use cell-centre selection by default
3. Wall time, CPU time and memory of each tool logged at the end of the run
4. Require aqua-core>=1.2.4
5. New `new-aqua-diagnostic` agent skill and major documentation update
6. All diagnostic figures share the same width and title size, so text looks equally large on the dashboard

Complete list:
- CI: conda relock PRs list the changed packages in their description (#578)
- Experiment kinds (`aqua analysis --kind`) rewritten as `default` + overrides, with new CMIP6/CMIP7 historical/projection and HighResMIP kinds (`scenario` removed) (#519)
- Remove module-level `xr.set_options(keep_attrs=True)` (#566)
- Env: require aqua-core>=1.2.4 and a single `z3fdb>=5.25.0.33` pin on every platform (the Linux pin was a PROJ workaround, fixed by `findlibs>=0.1.4`); clarify why `zarr` is pinned in the conda environments (#579)
- Regions: default to cell-centre selection (`frac_threshold: null`) to avoid expensive approximate fractional masks; retain numeric thresholds as explicit overrides. Define Europe as an inclusive lon/lat box (10°W–40°E, 30°N–72.6°N) to retain its western boundary cells without polygon masks (#569).
- CI: the Conda, PyPI, nightly and release workflows call the aqua-core failure report also on success and pass the test result, so a passing scheduled run closes the open failure issue of that suite (#574)
- DiagnosticCLI: a `Profiler` logger reports wall time, CPU time, maximum memory and dask graph size of each tool, and the memory of the dask cluster when used, at the end of the run (#558)
- CI: the labeled run that Dependabot starts when opening its PR also runs the tests, so a skipped run no longer hides the passed required check and blocks the PR (#573)
- CI: the AQUA-diagnostics tests workflow also runs on `merge_group` events, so its required check reports in the merge queue.
- Agents: split instructions into a small `AGENTS.md` entry point reading AQUA's shared `AGENTS.common.md` directly from GitHub and local diagnostics-specific `AGENTS.repo.md`; AQUA common rules take precedence and stricter materialisation timing remains local to diagnostics (#562).
- Skill: new `new-aqua-diagnostic` skill (`.claude/skills/new-aqua-diagnostic/`), the open choices to settle before starting and a tested skeleton tool (analysis class, plot class with optional reference, CLI, config template, tests, `.rst` page); `AGENTS.md` points to it (#527)
- Timeseries: Gregory plot colours the trajectories by time by default (`cmap="plasma_r"`), disabled when more than one dataset is plotted (#450)
- CI: run tests with `--max-worker-restart=0`, so a crashed pytest-xdist worker fails the job at once instead of hanging until the 40-minute step timeout (#547)
- Major documentation update (#473)
- Centralize title size and fig size (#540)
- Tropical Cyclones: forward configured `reader_kwargs`, including `config_fdb`, to catalog-based orography reads (#504)
- LUMI installation: `lumi_install.sh` works from any directory and removes its temporary environment files (#543)
- Ocean3D: EN4 trend/drift configs no longer set time chunks in `reader_kwargs` (#472)

## [v0.26.0]

Main changes:
- Temporary pin `pytest<9.2` in the `tests` extra: pytest 9.2.0 breaks `--dist loadgroup` of pytest-xdist 3.8.0, so `xdist_group` tests run in parallel and DROP tests fail; remove once pytest-xdist >3.8.0 is released (pytest-dev/pytest-xdist#1386) (#534)
- CI: labels aligned with aqua-core; Dependabot PRs get the `dependabot :dependabot:` label, relock PRs only `run tests :runner:` (as in aqua-core), issue templates use the emoji label names, bug and feature templates set the issue type instead of labels (`CONTRIBUTING.md` updated)
- CI: `aqua-diagnostics.yml` tests are triggered only by the `run tests` label; `ready for review` and `ready to merge` no longer start the tests (#511)
- CI: labels aligned with aqua-core; Dependabot PRs get the `dependabot :dependabot:` label, relock PRs only `run tests :runner:` (as in aqua-core), issue templates use the emoji label names, bug and feature templates set the issue type instead of labels
- Tropical Cyclones: retrieve atmospheric fields once and iterate over finite lazy windows, fixing repeated detection of the requested period (#508).
- Remove the `collapse_era5_duplicate` function for ERA5 handling (#459)

Complete list:
- Regions: polygon-based regions with `regionmask`, from the IPCC AR6 regions (land and atmosphere) and the IHO sea areas (oceans and seas) (#287)
- Environment: `environment.yml` and `environment-dev.yml` build on the aqua-core conda-forge package instead of listing its binaries; `environment-pypi.yml` takes aqua-core from conda-forge too, so the PyPI and release tests install only AQUA-diagnostics with pip (#532)
- Environment aligned with aqua-core 1.2.3: `aqua-core>=1.2.3`, `eccodes>=2.50.0,<2.51`, `smmregrid==0.2.0` replaces the `cdo` pin (CDO comes with smmregrid), `python-dateutil<3` for conda-lock; CDO installed with Homebrew on macOS CI runners; relock with `--filter-extras` as in aqua-core; new `conda` install mode and manual-only `aqua-diagnostics-conda.yml`; `test_trends` tolerance relaxed for macOS (#524)
- Drop support to Python 3.11, as in aqua-core (#491)
- New CI testing strategy aligned with aqua-core (see `CONTRIBUTING.md`): PR tests, nightly against released and `main` aqua-core on Ubuntu/macOS, release matrix (replaces the monthly tests), PyPI matrix, label-driven cross-check and relock, automatic failure issues; `environment-pypi.yml` holds only conda dependencies (#491)
- `pytest-timeout` added to the `tests` extra; `aqua-core[fdb]` listed in `environment.yml` to keep it in the lock file (#491)
- Fix flaky `test_select_region_without_retrieve` (#491)
- Setup checker: use absolute imports so it runs as a script from `aqua analysis` (#520)
- Configuration file for the new aqua-core `aqua analysis ensemble` entry point (#443)
- Use new exposed generic trends, preserve lazy fit, add CLI and atmosphere2d, water_cycle, ocean2d trends in analysis (#469, #507)
- Ocean3D: Hovmoller graphical improvements (#478)
- Implementation of load netcdf and plot only in ocean drift CLI (#457)
- CI test runner uses the aqua-core composite actions `setup-test-data`, `setup-fdb`, `setup-aqua` and `pytest-reports` (#490)
- Implementation of load netcdf and plot only in ocean trend CLI (#454)
- `Diagnostic.select_region()` now works without a `retrieve()` (#454)
- Deprecate the `create_catalog_entry` option in the diagnostics (#471)
- Update to aqua-core v1.2.1 (#466)
- Adopt new seldate() method for robust date selection (#403)
- Ocean3D: Stratification refactor to improve performance (#462) and netCDF loading (#484)
- Update the deprecated `ConfigPath` (#451)
- Remove parenthesis and capitalise regions (#456)
- OutputSaver: `load_netcdf` can take the `expect_netcdf` argument to log missing files as errors instead of info. It also use start and end dates to check need of eventually recomputing results. (#452)
- Reorganise OSI-SAF data and update source call from osi-saf-aqua to osi-saf-ssmis (#448)
- Unpin matplotlib and list all directly imported packages as dependencies (#446)
- reader_kwargs in default parser (#442)
- Ocean3D: Drift refactor to improve performance (#413)
- Move and update the cli_checker using diagnosticCLI (#401)
- Unified CLI for ensemble timeseries and global biases (#327)
- Teleconnections: NAO and ENSO support for additional variables for regression and correlation (#396)
- lumi_install.sh does not need a separate copy of the env file (#435)
- Update GSV paths for lumi_install (#433)
- conda-lock is now used for tests, all actions are being revised to align with aqua-core (#412)
- OutputSaver: `load_netcdf` method to read back the files written by `save_netcdf` (#392)
- Diagnostic: `load_netcdf` method (#392)
- LatLonProfiles: `load` method and `plot_only` option to plot from previous netCDF files (#392)
- Simplify enforcement of minimum number of months for diagnostics (#406)
- Rename model:'ERA5' in model='ECMWF' in collection entries (#399)
- Ocean3d: tests related to ocean drift, trends and startifications are updated (#108)

## [v0.25.1]

Complete list:
- Timeseries: support no overlap between observations and model data (#370)

## [v0.25.0]

Main changes:
1. Biases & Climatology refactor
2. Centralize CLI arguments management via `reader_kwargs`
3. Implement new DVC remote from ECMWF
4. Specify min and max allowed versions for all dependencies

Complete list:
- Ocean3D: corrected the drift plots along with adjustments in trends and stratification plots (#298)
- Dependencies update (#368)
- `reader_kwargs` centralization management of cli arguments (#264)
- Biases & Climatology refactor (#331)
- Add bokeh as dependency (#365)
- Dependabot and sync bot adjustments (#347)
- Implement new DVC remote from ECMWF (#1392)
- LatLonProfiles: std dates selection fix (#345)
- Update outputsaver notebook (#351)
- GlobalBiases: seasonal biases test fix (#346)
- Introducing `get_install_dirs` utility function to retrieve installation directories (#321)
- Removing dask tokenization for non-local clusters (#337)
- Specify min and max allowed versions for all dependencies (#333)
- Change dask load order in LonLatProfiles (#338)

## [v0.24.1]

Complete list:
- Fix micromamba setup broken by setup-micromamba v3.2.0 (#328)
- Set as default pyfdb/GSV during installation (#326)

## [v0.24.0]

Complete list:
- Dashboard review: title/description aesthetic fixes across diagnostics (#290)
- Setting up aqua-like fixed environment (#314)
- Update image to latest core container (#308)
- Fix loglevel setup from YAML in DiagnosticCLI (#304)
- GlobalBiases: add target spacing option for stippling (#305)
- Global Biases: fix titles and descriptions (#284)
- CI/CD: improve temporary folders handling (#302)
- LatLonProfiles: seasonal profiles computation fix (#288)
- Environment LUMI dependencies update (#297)
- Porting of config.aqua-analysis.yaml adjustments for ocean2d (#282)
- Bug report template update (#283)
- Upgrade to aqua-core==1.0.0a5, to python <=3.14 and to eccodes<=2.47 (#254)
- Porting of config.grouping.yaml adjustments (#280)
- Teleconnections: added the possibility to override default labels in the plot_index method (#273)
- Regions config file centralization (#267)
- Fallback test download from wilma (#269)
- Jinja templates for configuration files for collections (#230, #270, #271, #281)
- Histogram: diagnostic updates (#255)
- Seaice: Port changes from Dashboard v0.19-op (#190)
- ECmean: prevent creation of default empty dirs (#263)
- Remove `healpy` dependency (#248)
- Timeseries: backporting of dashboard updates (#250)
- Timeseries: adapt to startdate and enddate centralisation in Diagnostic, remove extend feauture (#244)
- Dashboard porting: ECmean (#192)
- CLI `load_var_config` centralization (#246)
- LatLonProfiles: major diagnostic refactor (#229)
- GlobalBiases: improve descriptions (#191)
- Tropical cyclones: simplification, reader kwargs, orography from catalogue (#184)
- Teleconnections: backporting of dashboard updates, including startdate and enddate cli features (#231)
- CI/CD: add framework to test diagnostics CLI and utils (#219)
- Handling startdate and enddate centralisation in Diagnostic (#225)
- Expose `__version__` from `aqua.core.version` module (#216)
- Boxplots: improved descriptions (#193)
- ECmean: time selection is now allowed (#178)
- Centralized management of months required thresholds (#162)

## [v0.23.0]

Main changes:
1. Introduce common `TitleBuilder` class for all diagnostics
2. Rename tools/diagnostics with tools/collections
3. Histogram integration in AQUA analysis
4. GlobalBiases: add statistical test (Welch's t-test) to global bias statistical class

Complete list:
- Implement `Ruff` linter, formatter and `pre-commit` to CI (#197, #198, #215, #220, #226)
- Apply ruff format (#202, #210, #209)
- TitleBuilder: add wrapping of long titles (#199)
- Temporarily exclude MJO test (#201)
- Centralise saving of figures; add SVG format; set default `SAVE_FORMAT` (#136)
- GlobalBiases: add statistical test (Welch's t-test) to global bias statistical class (#168)
- Update aqua analysis config diagnostic execution grouping and remove tropical rainfall (#173)
- Load in memory before saving netcdf (#174)
- Histogram: integration in AQUA analysis (#85)
- Refactor of the `TitleBuilder` class to use the parameter names in singular (#163)
- Remove unused `select_region` method from `Diagnostic` class, substituting it with the old `_select_region` (#154)
- Ocean3D Stratification: compute rho first and other small fixes (#147, #167, #171)
- ECmean: fix import (#152)
- Ocean3d: speedup with netcdf reader (#144)
- Introduce common `TitleBuilder` class for all diagnostics (#99)
- LatLonProfiles: dask fix (#63) and fixes for description and PDF generation (#82)
- Global Biases: add mean value and RMSE to global bias plot (#132)
- Teleconnections: fix timmean assignment in ENSO, NAO, MJO diagnostics (#129)
- Seaice: Add gridlines in maps (#125)
- Add cross-check workflow for testing against aqua-core main or tag/branch (#126)
- Ocean3D: adapt config files for new working datamodel (#122)
- Add gridlines in sea ice maps (#125)
- Ocean3D Drift: optimize load in memory (#120)
- Rename tools/diagnostics with tools/collections (#111, #121)
- Timeseries: CLI correctly works if `reference` is not provided (#109)
- Base diagnostic cli should not forget config file reader_kwargs (#115)
- Ocean3d trend: optimization of region computation in CLI (#105)
- Remove pandas from environment files (#117)
- Increase seaice tests approximation tolerance and fix base util tests (#112)
- Ensemble: improve the coverage of the tests (#88)
- Ensemble: fix tests after datamodel working in issue #156 (#526)
- Ensemble: implementing `find_vert_coord` in ensemble zonal plotting function (#175)
- README: added Bash quotation in the main README of AQUA-diagnostics (#208)

## [v0.22.0]

Main changes:
1. Remove intake-esm dependency
2. Refactoring of the documentation following the new repository structure

Complete list:
- Ocean3D: wrong import fixed (#107)
- Ocean3D: added realization key in plot MLD
- Add missing netcdf4 dependency in development environment (#104)
- Add LaTeX units formatting to diagnostic labels (#70)
- GlobalBiases: few small bugs fixed (#98)
- Remove intake-esm dependency (#100)
- Porting ensemble config files as in the issue #78 (#87)
- General refactoring of AQUA-diagnostics documentation (#34)
- Add troubleshooting information for Intel compatibility with gdal and rasterio modules (#84)
- Vertical coordinate for Ocean3d can be passed as a configuration arguemnt (#60)
- Fix of aqua_path for analysis console (#56)
- Boxplots: hotfix for diagnostic_name (#69)
- Histogram: CLI refactoring (#49)
- Fix argument passing by common CLI for `regrid`, `startdate` and `enddate` (#52)
- Introduce call to pd.Timestamp in Global_Bias to accomodate also non-nanoseconds time window (#52)
- Remove time selection from SeaIce, now centralised in CLI (#52)
- Rename `core` diagnostic folder to `base` to avoid mixing up with `aqua.core` (#52)
- Updated installation scripts for HPC2020 (#51)
- fixed as suggested in the issue #59 (#80)

## [v0.21.0]

Main changes:
1. Complete refactor of the repository to accomodate for the first release of AQUA-diagnostics, now depending on `aqua-core` package.
2. `aqua-diagnostics` released on pypi.

Complete list:
- Timeseries: Extra timestep in Timeseries analysis fix (#57)
- Notebooks update with new plt.close() pattern (#50)
- Workflow structure refactore to accomodate for multiple pipelines as in AQUA-core (#47)
- Removed `cli_checker` diagnostic tool from diagnostic repository (#46)
- Timeseries: Timeseries and Gregory correctly work with less that one year of data (#42)
- Adapt to new folder structure of AQUA core (fixing imports and removing diagnostics/src folder) (#36, #37)
- Complete activation of tests for CI/CD and complete coupling with aqua-core (#17)
- Coverage with coveralls and Zenodo DOI generation included (#17)
- Biases: fix contour in vertical biases plots (#41)
- Porting of the AQUA diagnostics documentation (#18)
- Added GitHub Issues and PR templates (#1)
- CHANGELOG, LICENSE and README files added (#2)
- Add LUMI installation scripts for AQUA-diagnostics (#40)

## Previous versions
Please notice that before v0.21.0 (i.e. up to v0.20.0) aqua-core and aqua-diagnostics have been developed in the same repository. Please refer to AQUA main repo for past changelog

[unreleased]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.28.0...HEAD
[v0.28.0]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.27.0...v0.28.0
[v0.27.0]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.26.0...v0.27.0
[v0.26.0]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.25.1...v0.26.0
[v0.25.1]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.25.0...v0.25.1
[v0.25.0]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.24.1...v0.25.0
[v0.24.1]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.24.0...v0.24.1
[v0.24.0]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.23.0...v0.24.0
[v0.23.0]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.22.0...v0.23.0
[v0.22.0]: https://github.com/DestinE-Climate-DT/AQUA-diagnostics/compare/v0.21.0...v0.22.0
