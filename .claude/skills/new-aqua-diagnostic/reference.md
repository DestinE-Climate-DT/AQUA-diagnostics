# Reference: shared machinery

Condensed from [DIAGNOSTIC_GUIDELINES.md](../../../DIAGNOSTIC_GUIDELINES.md) §3.1, §4.2, §5.2, §6.2 and §8.
Paths are relative to `aqua/diagnostics/` unless stated otherwise. Signatures can move: check the code
(`base/diagnostic.py`, `base/output_saver.py`, `base/cli_base.py`) before relying on a detail.

## `Diagnostic` (`base/diagnostic.py`)

| Member | What it does |
|---|---|
| `__init__(model, exp, source, catalog=None, regrid=None, startdate=None, enddate=None, std_startdate=None, std_enddate=None, loglevel="WARNING")` | Common signature, keep these names. |
| `retrieve(var=None, reader_kwargs={}, months_required=None)` | Builds the `Reader`, retrieves the widest window covering analysis and std period in one call, regrids if `regrid` is set, fills `self.data`, `self.std_data`, `self.reader`, `self.catalog`, `self.realization`. Dates outside the data are **clipped with a warning**. Raises `NotEnoughDataError` below `months_required`. Sets `AQUA_startdate/enddate` (and `AQUA_std_*`). `self.data` is a Dataset: index it with `[var]`. |
| `_retrieve(model, exp, source, var, catalog, startdate, enddate, regrid, months_required, reader_kwargs, loglevel)` | Engine behind `retrieve()` for complex retrievals (several sources, an extra dataset). Same checks, **populates no attribute**, returns `(data, reader, catalog)`. |
| `save_netcdf(data, diagnostic, diagnostic_product, outputdir, overwrite, extra_keys)` | Writes through `OutputSaver`, always as a `Dataset`: a `DataArray` is loaded in memory and converted; a missing name is restored from `short_name`/`standard_name` with a warning, `ValueError` if there is none. |
| `load_netcdf(diagnostic, diagnostic_product, outputdir, extra_keys, as_dataarray, startdate, enddate, expect_netcdf, std)` | Rebuilds the same filename and opens it, or returns `None`. Works without `retrieve()`. A file whose `AQUA_startdate/enddate` (`AQUA_std_*` with `std=True`), at dataset level or on its single variable, do not match the requested ones is not loaded. |
| `_set_region(region, regions_file_path=None, lon_limits=None, lat_limits=None)` | Resolves a region name against `config/definitions/regions.yaml`, returns `(longname, lon_limits, lat_limits)`. No data needed. |
| `select_region(data, region, drop=True)` | Area selection; sets `AQUA_region`; returns a **dict** `data, region, lon_limits, lat_limits`. |
| `_check_data(data, var, units)` | Unit conversion (factor and offset), updates `units`. |
| `_set_date_attrs()` | Re-applies the `AQUA_*date` attributes, e.g. after Dataset -> DataArray. |

## `OutputSaver` (`base/output_saver.py`)

The only way outputs are written. Filenames:

```
<diagnostic>.<diagnostic_product>.<catalog>.<model>.<exp>.<realization>[.<catalog_ref>.<model_ref>.<exp_ref>][.<extra_key values>...].<ext>
```

in `<outputdir>/netcdf|png|pdf|svg/`. With more than one model (or reference) the triplet becomes `multimodel`
(`multiref`) and the list goes to the metadata. `extra_keys` values are appended **in dict order**: keep the order
stable. Formats: `png`, `pdf`, `svg` (`SAVE_FORMAT` in `base/defaults.py`) and `nc`.
Initialise it with **one dataset for NetCDF** (done by `Diagnostic.save_netcdf`) and with **all models and
references for figures**.

## Contract with `aqua analysis`

```
python <cli> --model M --exp E --source S --outputdir <out>/<collection> \
       [--regrid R] [--nworkers N] [--cluster ADDR] [--catalog C] [--realization R] \
       [--startdate D] [--enddate D] [extra] --config <rendered .j2>
```

All tools of a collection share the output folder: that is why `diagnostic_name` matters.

## Where configuration lives

| Folder in the repo | Installed as | Used for |
|---|---|---|
| `templates/collections/config-<name>.yaml` | `$AQUA_CONFIG/templates/collections/` | Standalone template, the starting point for a user. |
| `config/collections/jinja/<collection>/*.j2` | `$AQUA_CONFIG/collections/diagnostics/jinja/` | Configs run by `aqua analysis`, rendered with the experiment kind (`{{ references.<collection>_<quantity>.model }}`, `{{ period.standard.startdate }}`, `{{ period.timeseries.std_startdate }}`) from `config/analysis/climatedt-experiment-kind.yaml`. One file can configure several tools of a collection. |
| `config/collections/legacy/<collection>/*.yaml` | `$AQUA_CONFIG/collections/diagnostics/legacy/` | The `.j2` files rendered with the `default` kind (checked by a test). |
| `config/tools/<name>/` | `$AQUA_CONFIG/tools/<name>/` | Lookup files of one tool, in the shared tools folder: the name must be unique. |
| `config/definitions/regions.yaml` | `$AQUA_CONFIG/definitions/` | Shared region registry. |
| `config/analysis/` | `$AQUA_CONFIG/analysis/diagnostics/` | `aqua analysis` orchestration. |

Helpers: `get_diagnostic_configpath(diagnostic, folder=...)`, `load_diagnostic_config(...)`. `.j2` files are only
rendered by `aqua analysis`: a standalone run with a `.j2` keeps the literal `'{{ period.standard.startdate }}'`.
Without `--config`, the CLI reads its `default_config` from `$AQUA_CONFIG/templates/collections/` (no template yet for `ecmean` and
`cli_ensemble`: pass `--config`).

## aqua-core functions worth knowing

**Reader operators**: `fldmean/fldstat/fldsum/fldintg/fldarea` (area-weighted, `lon_limits`, `lat_limits`,
`box_brd`, `dims`), `timmean/timstat/timstd/timsum/timmax/timmin` (`freq`, `exclude_incomplete`,
`center_time`), `select_area`, `regrid`, `vertinterp`, `detrend`, `histogram`. Without a Reader:
`aqua.core.fldstat.AreaSelection/FldStat`, `aqua.core.timstat.TimStat`, `aqua.core.reader.Trender`,
`aqua.core.fixer.EvaluateFormula`, `aqua.core.data_model.CoordIdentifier` (wrapped by `find_vert_coord`).

**`aqua.core.util`**: `to_list`, `get_arg`, `load_yaml`/`dump_yaml`, `time_to_string`, `pandas_freq_to_string`,
`int_month_name`, `select_season`, `convert_units`, `unit_to_latex`, `DEFAULT_REALIZATION`, `get_realizations`,
`format_realization`, `merge_attrs`, `extract_attrs`, `update_metadata`, `lon_to_180/360`, `add_cyclic_lon`,
`evaluate_colorbar_limits`, `cbar_get_label`, `generate_colorbar_ticks`, `get_projection`, `plot_box`,
`figure_size`, `grid_figure_size`, `strlist_to_phrase`, `lat_to_phrase`, `create_folder`, `clean_filename`.

**Logging, config, exceptions**: `aqua.core.logger.log_configure(log_level, log_name)` and `log_history(data, msg)`;
`aqua.core.configurer.ConfigLocator().configdir`, `ConfigCatalog`; `aqua.core.exceptions`: `NoDataError`,
`NotEnoughDataError`, `NoObservationError`, `NoRegridError`.

**`aqua.core.graphics`**: `plot_single_map`, `plot_single_map_diff`, `plot_maps`, `plot_maps_diff`,
`plot_timeseries`, `plot_seasonalcycle`, `plot_hovmoller`, `plot_vertical_profile`, `plot_vertical_profile_diff`,
`plot_lat_lon_profiles`, `plot_seasonal_lat_lon_profiles`, `plot_vertical_lines`, `plot_histogram`, `boxplot`,
`index_plot`, `indexes_plot`, `plot_gregory_monthly`, `plot_gregory_annual`, `ConfigStyle`.

**`aqua.diagnostics.base`**: `Diagnostic`, `PlotBase`, `DiagnosticCLI`, `OutputSaver`, `TitleBuilder`,
`template_parse_arguments`, `load_diagnostic_config`, `merge_config_args`, `get_diagnostic_configpath`,
`load_var_config`, `find_vert_coord`, `open_cluster/close_cluster`, `start_end_dates`,
`round_startdate/round_enddate`, `SAVE_FORMAT`; `DEFAULT_OCEAN_VERT_COORD` in `base/defaults.py`.

## Adding a tool to a collection: what to edit

Example, `trends` in the `atmosphere2d` collection (`config/collections/`):

```
jinja/atmosphere2d/config-atmosphere2d-surface.j2      # run by aqua analysis, kind values as '{{ period.standard.startdate }}'
legacy/atmosphere2d/config-atmosphere2d-surface.yaml   # the .j2 rendered with the default kind, values written out
```

The legacy file is the `.j2` rendered with the `default` kind: every `{{ ... }}` (reference dataset, dates, `regrid`,
`loglevel`, `output` settings) becomes the value of `default` in the kind file. `tests/config/test_analysis_config_contract.py`
fails if they differ, so make every change in both. A `.j2` reads the reference of its own slot,
`references.<collection>_<quantity>` (`config-atmosphere2d-surface.j2` → `references.atmosphere2d_surface`), and the
dates of one `period` block (`standard`, `radiation` or `timeseries`). A `.j2` has the same top-level blocks as the
standalone template (`datasets`, `references`, `setup`, `output`, `diagnostics`) and one block per tool of the
collection, all with `diagnostic_name: '<collection>'`. In `config.aqua-analysis.yaml`:

```yaml
cli:
  <name>: "<name>/cli_<name>.py"      # relative to aqua/diagnostics

diagnostics:
  atmosphere2d:                       # an existing collection, listed in one of the `run:` groups
    <name>:
      config: ["${AQUA_CONFIG}/collections/${AQUA_PROJECT}/jinja/atmosphere2d/config-atmosphere2d-temperature.j2",
               "${AQUA_CONFIG}/collections/${AQUA_PROJECT}/jinja/atmosphere2d/config-atmosphere2d-surface.j2"]   # the CLI runs once per file
      # optional: outname, nworkers, extra, nocluster
```

A tool without a reference needs no slot, and its `references` block stays out. A new `.j2` with a reference needs
a new slot in `default.references` of the kind file, pointing to an anchor of `default.sources`
(see `docs/sphinx/source/analysis_collections.rst`, "Creating a new collection" and "Naming scheme").

## References and std dates

A reference is not always just a second dataset to draw: when the tool shows an **uncertainty** (a shaded band, a
significance test, a normalised difference), it needs the standard deviation of the reference, computed over a
**reference period that is not the analysis period**. Such a reference therefore needs `std_startdate` and
`std_enddate` as well as its `startdate`/`enddate`.

- **Analysis class**: `Diagnostic.__init__` already takes `std_startdate`/`std_enddate`. `retrieve()` fetches the
  window covering both periods with one call, fills `self.std_data` and sets `AQUA_std_startdate`/`AQUA_std_enddate`.
  The tool computes the standard deviation from `self.std_data`, stores it as a result of its own (named, with the
  `AQUA_*` attributes), saves it with its own `diagnostic_product` and loads it back in `load()`, like any other
  result.
- **CLI**: `cli.reference_args()` returns only catalog, model, exp, source, regrid and dates. Read the std dates
  yourself, in this order of precedence: reference entry > `params.<var>` > `params.default`
  (`ref.get("std_startdate") or var_config.get("std_startdate")`), and pass them to the constructor of the reference
  instance. See `lat_lon_profiles/cli_lat_lon_profiles.py`.
- **Config**: `std_startdate`/`std_enddate` are computation options, so they go in `params` (`default` or per
  variable) or in the reference entry. In a `.j2` they are Jinja variables of one `period` block
  (`'{{ period.standard.std_startdate }}'`, `'{{ period.timeseries.std_enddate }}'`, defined in
  `config/analysis/climatedt-experiment-kind.yaml`), in the `legacy` YAML literal dates. Reuse an existing block:
  a new one must be added to `default` (other kinds inherit it), and every kind that changes the dates of all the
  analyses must override it too, since the blocks do not inherit from each other.
- **Plot class**: takes the standard deviation next to the reference (`ref_std_data`), reads its period from the
  attributes, and says in the caption what the shading is (for example "shading: +/- 2 standard deviations of
  ERA5 over 1990-2020").
- **The dataset can have std dates too** (an anomaly or a normalisation relative to a base period), with the same
  mechanism; ask the user which of the two the tool needs.
- The skeleton has no std computation: add it only if the user asked for an uncertainty, and say so in the
  decision recap.
