# Ensemble statistics

## Description

The ensemble module computes mean and standard deviation of climate model data.

## Table of Contents

- [Ensemble statistics](#ensemble-statistics)
  - [Description](#description)
  - [Table of Contents](#table-of-contents)
  - [Installation Instructions](#installation-instructions)
  - [Data requirements](#data-requirements)
  - [Seasonal climatologies](#seasonal-climatologies)
  - [Products of the ensemble analysis](#products-of-the-ensemble-analysis)
  - [Examples](#examples)
  - [Authors and contributors](#authors-and-contributors)

## Installation Instructions

To install this diagnostic you can use conda.

No more environments than the regular AQUA-diagnostics ones (located in `./environment.yml`) are needed.
Refer to the AQUA documentation for more information.

## Data requirements

The ensemble members with `1D`,`2D` in `lon-lat` or `lev-lat` dimensions need to be merged along the default dimension `ensemble` to create an `xarray.Dataset`. This `xarray.Dataset` is then given to the `ensemble` module.

## Seasonal climatologies

`EnsembleMaps` keeps any dimension other than the ensemble one, so it also handles seasonal climatologies.
Pass a separate `diagnostic_product` (e.g. `EnsembleSeasonalMaps`) so that the annual output is not overwritten, and use `PlotEnsembleMaps.plot_seasonal()` to plot DJF, MAM, JJA and SON in one figure.

In `aqua analysis ensemble`, set `seasons: true` in the `params.default` section of the `biases` block. The diagnostic then reads the `seasonal_climatology` output of each realization and produces the ensemble mean, the ensemble STD and, if a reference is available, the bias of the ensemble mean.

## Products of the ensemble analysis

`aqua analysis ensemble` works on the output of each realization. Each block of the `diagnostics` section of a configuration file enables one product:

| Block | Product | Classes |
|---|---|---|
| `timeseries` | Monthly and annual time series | `EnsembleTimeseries`, `PlotEnsembleTimeseries` |
| `biases` | Annual and, with `seasons: true`, seasonal maps | `EnsembleMaps`, `PlotEnsembleMaps` |
| `seasonalcycles` | Seasonal cycles | `EnsembleProfiles`, `PlotEnsembleProfiles` |
| `lat_lon_profiles` | Longterm and seasonal latitude profiles | `EnsembleProfiles`, `PlotEnsembleProfiles` |
| `zonal` | Zonal mean of 3D variables | `EnsembleZonal`, `PlotEnsembleZonal` |
| `seaice_2d_bias` | Sea ice fraction and thickness maps of each hemisphere | `EnsembleMaps`, `PlotEnsembleMaps` |

If a realization is missing, a warning names it and the statistics use the remaining ones. Seasonal maps, seasonal cycles, latitude profiles, zonal means and sea ice maps are skipped with less than two realizations.
Time series and annual maps do not have this check yet: with a single realization the annual maps are produced anyway, and the time series stop the collection with an error.

## Examples

The `notebooks` folder contains notebooks with examples of how to use the ensemble module and its main functions.
Please note that notebooks may load data from the DKRZ cluster, so they may not work outside of levante.

- [Example of how to use the 1D ensemble of timeseries](https://github.com/DestinE-Climate-DT/AQUA-diagnostics/blob/main/notebooks/diagnostics/ensemble/ensemble_timeseries.ipynb)

- [Example of how to use the 2D Maps (lon-lat) ensemble of atmglobalmean](https://github.com/DestinE-Climate-DT/AQUA-diagnostics/blob/main/notebooks/diagnostics/ensemble/ensemble_global_2D.ipynb)

- [Example of how to use the 2D Zonal (lev-lat) ensemble of temperature](https://github.com/DestinE-Climate-DT/AQUA-diagnostics/blob/main/notebooks/diagnostics/ensemble/ensemble_zonalaverage.ipynb)

- [Example of how to use the ensemble of latitude profiles and seasonal cycles](https://github.com/DestinE-Climate-DT/AQUA-diagnostics/blob/main/notebooks/diagnostics/ensemble/ensemble_profiles.ipynb)

- [Example of how to use the ensemble of sea ice maps](https://github.com/DestinE-Climate-DT/AQUA-diagnostics/blob/main/notebooks/diagnostics/ensemble/ensemble_seaice.ipynb)


## Authors and contributors

This diagnostic is authored and maintained by Maqsood Mubarak Rajput ([@maqsoodrajput](https://github.com/maqsoodrajput), [maqsoodmubarak.rajput@awi.de](mailto:maqsoodmubarak.rajput@awi.de)).
Contributions are welcome — please open an issue or a pull request.
For questions or suggestions, contact the AQUA team or the maintainers.
