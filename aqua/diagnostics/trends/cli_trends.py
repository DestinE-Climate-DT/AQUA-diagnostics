#!/usr/bin/env python3
"""Run the generic trend diagnostic from a YAML configuration.

Example:
    python -m aqua.diagnostics.trends.cli_trends --config config-trends-2d.yaml

The CLI reads only ``diagnostics.trends``. Its configuration may also contain
``ocean_trends`` for the separate ocean CLI. All variables share the configured
regions and dimensional mean. Without ``--config``, the installed shared
``templates/collections/config-trends.yaml`` is used. Plotting supports horizontal maps;
set ``plot: false`` to save three-dimensional or spatially averaged coefficients.
The separate ``config-trends-2d.yaml`` template provides a horizontal-map example.
"""

import argparse
import sys
from pathlib import Path

from aqua.core.util import to_list
from aqua.diagnostics.base import DiagnosticCLI, get_diagnostic_configpath, load_var_config, template_parse_arguments
from aqua.diagnostics.trends import PlotTrends, Trends


def parse_arguments(args):
    """Parse the standard diagnostic CLI arguments.

    Args:
        args (list): Command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Generic Trend CLI")
    return template_parse_arguments(parser).parse_args(args)


def _plot(cli, diagnostic, coefficients, config, variables, region):
    """Plot the horizontal fields of the configured variables according to output settings."""
    if not config.get("plot", True) or not cli.save_format:
        return

    plotter = PlotTrends(
        data=coefficients,
        diagnostic_name=diagnostic.diagnostic_name,
        outputdir=cli.outputdir,
        overwrite=cli.overwrite,
        loglevel=cli.loglevel,
    )
    plot_params = config.get("plot_params") or {}
    default_params = plot_params.get("default") or {}
    # Plots: the netCDF are already saved, so a failure here only skips that figure
    for var in variables:
        # The variables are not in the filename: a file may hold more or fewer of them than the configuration
        if var not in coefficients.data_vars:
            cli.logger.warning(
                "Variable %s not found in the trend results of dataset %s/%s/%s in region %s, skipping its plot",
                var,
                diagnostic.model,
                diagnostic.exp,
                diagnostic.source,
                region or "global",
            )
            continue
        var_params = {**default_params, **(plot_params.get(var) or {})}
        try:
            plotter.plot_trend(var=var, **var_params, overwrite=cli.overwrite, save_format=cli.save_format, dpi=cli.dpi)
        except Exception as e:
            cli.log_failure(
                e,
                "trend plot of %s for dataset %s/%s/%s in region %s",
                var,
                diagnostic.model,
                diagnostic.exp,
                diagnostic.source,
                region or "global",
            )


def _process_dataset(cli, dataset, config, variables, dim_mean):
    """Retrieve once and produce independent regional outputs for one dataset.

    A failing region is logged and skipped; any other failure is left to the caller, which skips the dataset.
    """
    dataset_args = cli.dataset_args(dataset)
    reader_kwargs = dataset.get("reader_kwargs") or {}
    regions = to_list(config.get("regions")) or [None]
    diagnostic_name = config.get("diagnostic_name", "trends")
    diagnostic = Trends(**dataset_args, diagnostic_name=diagnostic_name, loglevel=cli.loglevel)

    if not cli.plot_only:
        units = {}
        for var in variables:
            var_config, _ = load_var_config(cli.config_dict, var, diagnostic="trends")
            if var_config.get("units"):
                units[var] = var_config["units"]
        diagnostic.retrieve(var=variables, reader_kwargs=reader_kwargs, units=units)
        if dim_mean is None:
            coefficients = diagnostic.compute_trend()
            # Execute once at output time; regional selection also gets concrete coordinates.
            if cli.save_netcdf or (config.get("plot", True) and cli.save_format):
                coefficients = coefficients.compute()

    # A failing region is skipped and the others are saved and plotted
    for region in regions:
        try:
            # One instance serves all the regions and load leaves the results untouched if the file is missing:
            # each region starts without results, so that it never plots those of the previous one
            diagnostic.trend_coef = None
            if not cli.plot_only:
                if dim_mean is None:
                    diagnostic.trend_coef = (
                        coefficients if region is None else diagnostic.select_region(data=coefficients, region=region)["data"]
                    )
                else:
                    # A dimensional mean depends on the region and must precede each fit.
                    diagnostic.trend_coef = diagnostic.compute_trend(region=region, dim_mean=dim_mean)
                if cli.save_netcdf:
                    diagnostic.save_netcdf(outputdir=cli.outputdir, overwrite=cli.overwrite)

            # Populate from the netcdf file, written just now or by a previous run. Results computed
            # without saving them are already in memory, and an older file must not replace them.
            if cli.plot_only or cli.save_netcdf:
                diagnostic.load(outputdir=cli.outputdir, region=region, dim_mean=dim_mean, reader_kwargs=reader_kwargs)

            if diagnostic.trend_coef is None:
                reason = ", and plot_only is true so nothing was computed" if cli.plot_only else ""
                cli.logger.warning(
                    "No trend results found in %s for dataset %s/%s/%s in region %s%s, skipping the plots",
                    cli.outputdir,
                    dataset["model"],
                    dataset["exp"],
                    dataset["source"],
                    region or "global",
                    reason,
                )
                continue
            _plot(cli, diagnostic, diagnostic.trend_coef, config, variables, region)
        except Exception as e:
            cli.log_failure(
                e,
                "dataset %s/%s/%s for %s in region %s",
                dataset["model"],
                dataset["exp"],
                dataset["source"],
                ", ".join(variables),
                region or "global",
            )


def main(argv=None):
    """Run generic trends for the configured datasets.

    Args:
        argv (list, optional): Arguments. Defaults to sys.argv[1:].

    Raises:
        ValueError: When no dataset or variable is configured, or ``dim_mean`` is empty.
    """
    args = parse_arguments(argv if argv is not None else sys.argv[1:])
    if args.config is None:
        config_dir = get_diagnostic_configpath("trends", folder="templates", loglevel=args.loglevel or "WARNING")
        args.config = str(Path(config_dir) / "config-trends.yaml")
    cli = DiagnosticCLI(args, "trends", "config-trends.yaml", log_name="Trend CLI").prepare()
    config = (cli.config_dict.get("diagnostics") or {}).get("trends") or {}

    if not config.get("run", False):
        cli.logger.info("Generic trend diagnostic is disabled.")
        return

    # Configuration errors stop the whole run
    datasets = cli.config_dict.get("datasets") or []
    if not datasets:
        raise ValueError("At least one dataset must be configured for generic trends.")
    variables = to_list(config.get("var"))
    if not variables:
        raise ValueError("diagnostics.trends.var must specify at least one variable.")
    dim_mean = config.get("dim_mean")
    if dim_mean is not None and not to_list(dim_mean):
        raise ValueError("dim_mean must be null or specify at least one dimension.")

    try:
        cli.open_dask_cluster()
        for dataset in datasets:
            cli.logger.info("Processing trends for %s/%s/%s", dataset["model"], dataset["exp"], dataset["source"])
            # A failing dataset is skipped with all its variables, which are retrieved and saved together
            try:
                _process_dataset(cli, dataset, config, variables, dim_mean)
            except Exception as e:
                cli.log_failure(
                    e, "dataset %s/%s/%s for %s", dataset["model"], dataset["exp"], dataset["source"], ", ".join(variables)
                )
    finally:
        cli.close_dask_cluster()


if __name__ == "__main__":
    main()
