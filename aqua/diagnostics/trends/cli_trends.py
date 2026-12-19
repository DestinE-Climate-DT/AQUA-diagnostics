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

from aqua.core.exceptions import NoDataError
from aqua.core.util import DEFAULT_REALIZATION, to_list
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


def _save_and_plot(cli, diagnostic, coefficients, config, region):
    """Write coefficients and plot horizontal fields according to output settings."""
    if cli.save_netcdf and not cli.plot_only:
        diagnostic.save_netcdf(data=coefficients, outputdir=cli.outputdir, rebuild=cli.rebuild)

    if not config.get("plot", True) or not cli.save_format:
        return

    plotter = PlotTrends(
        data=coefficients,
        diagnostic_name=diagnostic.diagnostic_name,
        outputdir=cli.outputdir,
        rebuild=cli.rebuild,
        loglevel=cli.loglevel,
    )
    plot_params = config.get("plot_params") or {}
    default_params = plot_params.get("default") or {}
    # Plots: the netCDF are already saved, so a failure here only skips that figure
    for var in coefficients.data_vars:
        var_params = {**default_params, **(plot_params.get(var) or {})}
        try:
            plotter.plot_trend(var=var, **var_params, rebuild=cli.rebuild, save_format=cli.save_format, dpi=cli.dpi)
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


def _process_dataset(cli, dataset, config):
    """Retrieve once and produce independent regional outputs for one dataset.

    A failing region is logged and skipped; any other failure is left to the caller, which skips the dataset.
    """
    dataset_args = cli.dataset_args(dataset)
    reader_kwargs = dataset.get("reader_kwargs") or {}
    variables = to_list(config.get("var"))
    regions = to_list(config.get("regions")) or [None]
    dim_mean = config.get("dim_mean")
    diagnostic_name = config.get("diagnostic_name", "trends")
    diagnostic = Trends(**dataset_args, diagnostic_name=diagnostic_name, loglevel=cli.loglevel)

    if cli.plot_only:
        diagnostic.realization = reader_kwargs.get("realization", DEFAULT_REALIZATION)
        # A missing file skips only its region
        for region in regions:
            try:
                region_name, _, _ = diagnostic._set_region(region=region)
                extra_keys = {}
                if region_name is not None:
                    extra_keys["region"] = region_name
                if dim_mean is not None:
                    extra_keys["dim_mean"] = "_".join(to_list(dim_mean))
                coefficients = diagnostic.load_netcdf(
                    diagnostic=diagnostic_name,
                    diagnostic_product="trend",
                    outputdir=cli.outputdir,
                    extra_keys=extra_keys,
                    startdate=dataset_args["startdate"],
                    enddate=dataset_args["enddate"],
                    expect_netcdf=True,
                )
                if coefficients is None:
                    raise NoDataError(
                        f"No saved trend coefficients found for {dataset['model']} {dataset['exp']} in {region}."
                    )
                _save_and_plot(cli, diagnostic, coefficients[variables], config, region)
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
        return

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
            if dim_mean is None:
                regional = (
                    coefficients if region is None else diagnostic.select_region(data=coefficients, region=region)["data"]
                )
            else:
                # A dimensional mean depends on the region and must precede each fit.
                regional = diagnostic.compute_trend(region=region, dim_mean=dim_mean)
            _save_and_plot(cli, diagnostic, regional, config, region)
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
                _process_dataset(cli, dataset, config)
            except Exception as e:
                cli.log_failure(
                    e, "dataset %s/%s/%s for %s", dataset["model"], dataset["exp"], dataset["source"], ", ".join(variables)
                )
    finally:
        cli.close_dask_cluster()


if __name__ == "__main__":
    main()
