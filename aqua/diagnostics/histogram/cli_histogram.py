#!/usr/bin/env python3
"""Command-line interface for Histogram diagnostic."""

import argparse
import sys

from aqua.diagnostics.base import DiagnosticCLI, load_var_config, template_parse_arguments
from aqua.diagnostics.histogram import Histogram, PlotHistogram


def parse_arguments(args):
    """Parse command-line arguments for Histogram diagnostic."""
    parser = argparse.ArgumentParser(description="Histogram CLI")
    parser = template_parse_arguments(parser)
    return parser.parse_args(args)


def process_dataset(cli, dataset, var_name, var_config, diag_config, region, is_reference=False):
    """
    Run (or just load, in plot-only mode) the histogram of a single dataset.

    Args:
        cli: DiagnosticCLI instance with configuration
        dataset (dict): Dataset configuration
        var_config (dict): Variable configuration
        diag_config (dict): Diagnostic configuration
        region (str): Region to process
        is_reference (bool): Whether this is a reference dataset

    Returns:
        Histogram: Computed histogram object
    """
    cli.logger.info("Processing %s: %s/%s", "reference" if is_reference else "dataset", dataset["model"], dataset["exp"])

    # Get dataset arguments
    if is_reference:
        dataset_args = cli.reference_args(dataset)
    else:
        dataset_args = cli.dataset_args(dataset)

    # Extract variable info from params (already merged in var_config)
    units = var_config.get("units", None)
    long_name = var_config.get("long_name", None)
    standard_name = var_config.get("standard_name", None)
    lon_limits = var_config.get("lon_limits", None)
    lat_limits = var_config.get("lat_limits", None)

    # Create histogram object
    histogram = Histogram(
        **dataset_args,
        region=region,
        lon_limits=lon_limits,
        lat_limits=lat_limits,
        bins=diag_config.get("bins", 100),
        range=diag_config.get("range"),
        weighted=diag_config.get("weighted", True),
        diagnostic_name=diag_config.get("diagnostic_name", "histogram"),
        loglevel=cli.loglevel,
    )

    if not cli.plot_only:
        histogram.run(
            var=var_name,
            formula=var_config.get("is_formula", False),
            long_name=long_name,
            units=units,
            standard_name=standard_name,
            box_brd=diag_config.get("box_brd", True),
            density=diag_config.get("density", True),
            outputdir=cli.outputdir,
            overwrite=cli.overwrite,
            save_netcdf=cli.save_netcdf,
            reader_kwargs=dataset.get("reader_kwargs") or {},
        )

    # Populate from the netcdf file, written just now or by a previous run. Results computed
    # without saving them are already in memory, and an older file must not replace them.
    if cli.plot_only or cli.save_netcdf:
        histogram.load(
            var=var_name,
            standard_name=standard_name,
            outputdir=cli.outputdir,
            reader_kwargs=dataset.get("reader_kwargs") or {},
            expect_netcdf=cli.plot_only,
        )

    return histogram


def create_and_save_plots(cli, histograms, histogram_ref, diag_config):
    """
    Create and save histogram plots.

    Args:
        cli: DiagnosticCLI instance with configuration
        histograms (list): List of Histogram objects
        histogram_ref (Histogram or None): Reference histogram
        diag_config (dict): Diagnostic configuration
    """
    if not getattr(cli, "save_format", None):
        cli.logger.debug("No plot output requested, skipping plot generation")
        return

    cli.logger.info("Creating histogram plots")

    # A plot only run reads the results from disk, where some of them may be missing:
    # keep the datasets that have one.
    histograms = [h for h in histograms if h.histogram_data is not None]
    if not histograms:
        reason = ", and plot_only is true so nothing was computed" if cli.plot_only else ""
        cli.logger.warning("No histogram results found in %s%s, skipping the plot", cli.outputdir, reason)
        return
    if histogram_ref is not None and histogram_ref.histogram_data is None:
        cli.logger.warning("No histogram results available for the reference, plotting without it")
        histogram_ref = None

    data_list = [h.histogram_data for h in histograms]
    ref_data = histogram_ref.histogram_data if histogram_ref else None

    plot = PlotHistogram(
        data=data_list,
        ref_data=ref_data,
        diagnostic_name=diag_config.get("diagnostic_name", "histogram"),
        density=diag_config.get("density", True),
        loglevel=cli.loglevel,
    )

    plot_params = {
        "outputdir": cli.outputdir,
        "overwrite": cli.overwrite,
        "dpi": cli.dpi,
        "xlogscale": diag_config.get("xlogscale", False),
        "ylogscale": diag_config.get("ylogscale", True),
        "smooth": diag_config.get("smooth", False),
        "smooth_window": diag_config.get("smooth_window", 5),
        "xmin": diag_config.get("xmin"),
        "xmax": diag_config.get("xmax"),
        "ymin": diag_config.get("ymin"),
        "ymax": diag_config.get("ymax"),
    }

    cli.logger.info("Saving histogram plot(s) with formats: %s", cli.save_format)
    plot.run(format=cli.save_format, **plot_params)


def main(argv=None):
    """Run the Histogram diagnostic CLI.

    Args:
        argv (list, optional): command-line arguments. Defaults to sys.argv[1:].
    """
    args = parse_arguments(argv if argv is not None else sys.argv[1:])

    cli = DiagnosticCLI(
        args, diagnostic_name="histogram", default_config="config-histogram.yaml", log_name="Histogram CLI"
    ).prepare()

    cli.open_dask_cluster()

    # Get diagnostic configuration
    diag_config = cli.config_dict["diagnostics"].get("histogram", {})

    if diag_config and diag_config.get("run", False):
        cli.logger.info("Histogram diagnostic is enabled.")

        datasets = cli.config_dict.get("datasets", [])
        references = cli.config_dict.get("references", [])

        # Get variables and formulae
        variables = diag_config.get("variables", [])
        formulae = diag_config.get("formulae", [])
        all_vars = [(v, False) for v in variables] + [(f, True) for f in formulae]

        for var, is_formula in all_vars:
            # A wrong configuration of one variable skips only that variable
            try:
                var_config, regions = load_var_config(cli.config_dict, var, diagnostic="histogram")
            except Exception as e:
                cli.log_failure(e, "%s %s", "formula" if is_formula else "variable", var)
                continue
            var_name = var_config.get("name")
            var_config["is_formula"] = is_formula

            cli.logger.info("Running Histogram diagnostic for %s: %s", "formula" if is_formula else "variable", var_name)

            for region in regions:
                region_name = region if region else "global"
                cli.logger.info("Region: %s", region_name)

                # netCDF are saved inside Histogram.run; a failing dataset is skipped and the others are plotted
                histograms = []
                for dataset in datasets:
                    try:
                        histograms.append(
                            process_dataset(cli, dataset, var_name, var_config, diag_config, region, is_reference=False)
                        )
                    except Exception as e:
                        cli.log_failure(
                            e,
                            "dataset %s/%s/%s for %s in region %s",
                            dataset["model"],
                            dataset["exp"],
                            dataset["source"],
                            var_name,
                            region_name,
                        )
                if not histograms:
                    continue  # no histogram to plot

                # A failing reference is left out of the plot
                histogram_ref = None
                if references:
                    reference = references[0]
                    try:
                        histogram_ref = process_dataset(
                            cli, reference, var_name, var_config, diag_config, region, is_reference=True
                        )
                    except Exception as e:
                        cli.log_failure(
                            e,
                            "reference %s/%s/%s for %s in region %s",
                            reference["model"],
                            reference["exp"],
                            reference["source"],
                            var_name,
                            region_name,
                        )

                # Plots: the netCDF are already saved, so a failure here only skips the figures
                try:
                    create_and_save_plots(cli, histograms, histogram_ref, diag_config)
                except Exception as e:
                    cli.log_failure(e, "histogram plots of %s in region %s", var_name, region_name)

    cli.close_dask_cluster()

    cli.logger.info("Histogram diagnostic completed.")


if __name__ == "__main__":
    main()
