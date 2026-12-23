# Temporal Variability Map Diagnostics Application

## Description

This application calculates the standard deviation along the time dimension at every grid point, for models such as FESOM, ICON and NEMO. It compares them against a given reference model. The results are saved in NetCDF file format. It also provides visualization of the variability for the models.

The standard deviation is computed with `Reader.timstd` over the whole selected period, once, and stored in `VariabilityMap.data_std`. It needs at least 2 time steps, whatever the frequency of the data (e.g. 2 months of monthly data or 2 days of daily data); with fewer, a `NotEnoughDataError` is raised.

## Installation Instructions

To install this diagnostic you can use conda.

No more environments than the regular AQUA-diagnostics ones (located in `./environment.yaml`) are needed.
Refer to the AQUA-diagnostics documentation for more information.

## Configuration
The CLI application reads a YAML configuration file, by default the template `aqua/diagnostics/templates/collections/config-variability_map.yaml`. The `ocean2d` collection one (monthly `zos`) is `aqua/diagnostics/config/collections/legacy/ocean2d/config-ocean2d-ssh.yaml`, standalone examples (daily data, `tos`) are in `aqua/diagnostics/config/tools/variability_map/`.

## Usage
1. Choose one of the configuration files above, or write your own.
2. Run the application via CLI or the notebooks available in `notebooks/diagnostics/variability_map` (`ssh_variability.ipynb`, `tos_variability.ipynb`).

## Note
To compare the model with the reference, both must be on the same grid: set `regrid` in the `datasets` and `references` entries of the configuration file.

## Authors and contributors

This diagnostic is authored and maintained by Maqsood Mubarak Rajput ([@maqsoodrajput](https://github.com/maqsoodrajput), [maqsoodmubarak.rajput@awi.de](mailto:maqsoodmubarak.rajput@awi.de)).
Contributions are welcome — please open an issue or a pull request.
For questions or suggestions, contact the AQUA team or the maintainers.
