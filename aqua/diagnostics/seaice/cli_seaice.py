#!/usr/bin/env python3
"""
Command-line interface for seaice diagnostic.

This CLI allows to perform multiple plots such as the timeseries
of integrated sea ice volume and extent from a yaml configuration
file for a single or multiple experiments with the possibility to
add reference data.
"""

import argparse
import sys

from aqua.core.util import get_arg
from aqua.diagnostics import Plot2DSeaIce, PlotSeaIce, SeaIce
from aqua.diagnostics.base import DiagnosticCLI, template_parse_arguments
from aqua.diagnostics.seaice.util import filter_region_list


def parse_arguments(args):
    """Parse command-line arguments for SeaIce diagnostic.

    Args:
        args (list): list of command-line arguments to parse.
    """
    parser = argparse.ArgumentParser(description="SeaIce CLI")
    parser = template_parse_arguments(parser)

    # Add extra arguments
    parser.add_argument(
        "--proj",
        type=str,
        choices=["orthographic", "azimuthal_equidistant"],
        default="orthographic",
        help="Projection type for 2D plots (default: orthographic)",
    )
    return parser.parse_args(args)


def _run_timeseries(cli, config, regions_dict, product):
    """Compute and plot time series or seasonal cycles for one configuration block."""
    seasonal = product == "seasonalcycle"
    datasets = cli.config_dict["datasets"]
    regions = config["regions"]
    references = config.get("references", [])
    calc_ref_std = bool(references) and config["calc_ref_std"]

    for method in config["methods"]:
        cli.logger.info("Computing sea ice %s for %s", product, method)
        varname = config["varname"][method]

        # A failing dataset is skipped and the others are plotted
        monthly_models = []
        for dataset in datasets:
            try:
                seaice = SeaIce(**cli.dataset_args(dataset), regions=regions, outputdir=cli.outputdir, loglevel=cli.loglevel)
                result = seaice.compute_seaice(
                    method=method,
                    var=varname,
                    get_seasonal_cycle=seasonal,
                    reader_kwargs=dataset.get("reader_kwargs") or {},
                )
                if cli.save_netcdf:
                    seaice.save_netcdf(
                        result,
                        "seaice",
                        diagnostic_product=product,
                        extra_keys={"method": method, "source": dataset["source"], "regions_domain": "_".join(regions)},
                    )
                monthly_models.append(result)
            except Exception as e:
                cli.log_failure(
                    e,
                    "dataset %s/%s/%s for the %s of %s",
                    dataset["model"],
                    dataset["exp"],
                    dataset["source"],
                    product,
                    method,
                )
        if not monthly_models:
            continue  # no dataset to plot

        # A failing reference is left out of the plot
        monthly_ref = [None] * len(references)
        monthly_std_ref = [None] * len(references) if calc_ref_std else None
        for i, reference in enumerate(references):
            if reference.get("use_for_method") not in (None, method):
                cli.logger.info("Skipping reference %s for method %s", reference["model"], method)
                continue

            try:
                ref_regions = filter_region_list(regions_dict, regions, reference.get("domain"), cli.logger)
                seaice_ref = SeaIce(
                    **cli.reference_args(reference), regions=ref_regions, outputdir=cli.outputdir, loglevel=cli.loglevel
                )
                result = seaice_ref.compute_seaice(
                    method=method,
                    var=varname,
                    get_seasonal_cycle=seasonal,
                    calc_std_freq=config.get("ref_std_freq") if calc_ref_std else None,
                    reader_kwargs=reference.get("reader_kwargs") or {},
                )
                ref, std = result if calc_ref_std else (result, None)

                if cli.save_netcdf:
                    keys = {"method": method, "source": reference["source"], "regions_domain": "_".join(ref_regions)}
                    if calc_ref_std:
                        seaice_ref.save_netcdf(std, "seaice", diagnostic_product=f"{product}_std", extra_keys=keys)
                    seaice_ref.save_netcdf(ref, "seaice", diagnostic_product=product, extra_keys=keys)

                monthly_ref[i] = ref
                if calc_ref_std:
                    monthly_std_ref[i] = std
            except Exception as e:
                cli.log_failure(
                    e,
                    "reference %s/%s/%s for the %s of %s",
                    reference["model"],
                    reference["exp"],
                    reference["source"],
                    product,
                    method,
                )

        # The netCDF are already saved, so a failure here only skips the figure
        try:
            plot = PlotSeaIce(
                catalog=datasets[0].get("catalog"),
                model=datasets[0]["model"],
                exp=datasets[0]["exp"],
                source=datasets[0]["source"],
                loglevel=cli.loglevel,
                outputdir=cli.outputdir,
                overwrite=cli.overwrite,
                dpi=cli.dpi,
                monthly_models=monthly_models,
                monthly_ref=monthly_ref or None,
                monthly_std_ref=monthly_std_ref,
            )
            plot.plot_seaice(plot_type=product, save_format=cli.save_format)
        except Exception as e:
            cli.log_failure(e, "%s plot of %s", product, method)


def main(argv=None):
    """Run the SeaIce diagnostic CLI.

    Args:
        argv (list, optional): command-line arguments. Defaults to sys.argv[1:].
    """
    args = parse_arguments(argv if argv is not None else sys.argv[1:])

    # Initialize and prepare CLI
    cli = DiagnosticCLI(
        args=args, diagnostic_name="seaice", default_config="config-seaice.yaml", log_name="SeaIce CLI"
    ).prepare()
    cli.open_dask_cluster()

    # Diagnostic-specific options
    projection = get_arg(args, "proj", "orthographic")

    # Load region definitions from the centralized regions file. The downstream
    # helpers (filter_region_list, plotting) expect the ``{"regions": {name: spec}}`` shape.
    regions_dict = {"regions": SeaIce(model="", exp="", source="")._load_regions_from_file()}

    regrid = get_arg(args, "regrid", None)  # noqa: F841

    # Use the top-level datasets
    datasets = cli.config_dict["datasets"]

    for key, product in (("seaice_timeseries", "timeseries"), ("seaice_seasonal_cycle", "seasonalcycle")):
        config = cli.config_dict["diagnostics"].get(key)
        if config and config["run"]:
            _run_timeseries(cli, config, regions_dict, product)

    # ================ Sea Ice diagnostic - 2D Bias Maps ================
    # ===================================================================
    if "seaice_2d_bias" in cli.config_dict["diagnostics"] and cli.config_dict["diagnostics"]["seaice_2d_bias"]["run"]:
        conf_dict_2d = cli.config_dict["diagnostics"]["seaice_2d_bias"]
        cli.logger.info("Executing Sea ice 2D bias diagnostic for loaded config_dict.")

        # Get info
        regions = conf_dict_2d["regions"]
        months = conf_dict_2d.get("months", [3, 9])

        # Loop over the methods (fraction and thickness)
        for method in conf_dict_2d["methods"]:
            cli.logger.info("Method: %s", method)

            # Initialise dict to store data to plot
            plot_bias_seaice = {}

            # Get the variable name for this method from the diagnostic configuration
            varname = conf_dict_2d["varname"][method]

            # A failing dataset is skipped and the others are plotted
            clims_mod = []
            for dataset in datasets:
                try:
                    dataset_args = cli.dataset_args(dataset)
                    dataset_args["regions"] = regions

                    # Compute 2D sea ice data for the model
                    seaice = SeaIce(**dataset_args, outputdir=cli.outputdir, loglevel=cli.loglevel)

                    # Compute 2D data for each region
                    clim = seaice.compute_seaice(
                        method=method,
                        var=varname,
                        stat="mean",
                        freq="monthly",
                        reader_kwargs=dataset.get("reader_kwargs") or {},
                    )

                    if cli.save_netcdf:
                        seaice.save_netcdf(
                            clim,
                            "seaice",
                            diagnostic_product="bias",
                            extra_keys={
                                "method": method,
                                "source": dataset["source"],
                                "exp": dataset["exp"],
                                "regions_domain": "_".join(regions),
                            },
                        )
                    clims_mod.append(clim)
                except Exception as e:
                    cli.log_failure(
                        e,
                        "dataset %s/%s/%s for the bias maps of %s",
                        dataset["model"],
                        dataset["exp"],
                        dataset["source"],
                        method,
                    )
            if not clims_mod:
                continue  # no dataset to plot

            plot_bias_seaice["models"] = clims_mod

            # Initialize a list of len from the number of references
            if "references" in conf_dict_2d:
                references = conf_dict_2d["references"]

                clims_ref = [None] * len(references)

                for i, reference in enumerate(references):
                    use_for_method = reference.get("use_for_method", None)

                    if use_for_method is not None and use_for_method != method:
                        cli.logger.info(
                            "Skipping ref data %s, %s, %s as it is not meant to operate for method: '%s'",
                            reference["model"],
                            reference["exp"],
                            reference["source"],
                            method,
                        )
                        continue

                    # A failing reference is left out; with no reference left the plot below fails and is skipped
                    try:
                        domain_ref = reference.get("domain", None)

                        # Filter the regions from the domain information
                        regs_indomain = filter_region_list(regions_dict, regions, domain_ref, cli.logger)

                        # Get reference args and override specific fields
                        reference_args = cli.reference_args(reference)
                        reference_args["regions"] = regs_indomain

                        # Get by method the reference data and store them in a list.
                        seaice_ref = SeaIce(**reference_args, outputdir=cli.outputdir, loglevel=cli.loglevel)

                        clim = seaice_ref.compute_seaice(
                            method=method,
                            var=varname,
                            stat="mean",
                            freq="monthly",
                            reader_kwargs=reference.get("reader_kwargs") or {},
                        )

                        if cli.save_netcdf:
                            seaice_ref.save_netcdf(
                                clim,
                                "seaice",
                                diagnostic_product="bias",
                                extra_keys={
                                    "method": method,
                                    "source": reference["source"],
                                    "exp": reference["exp"],
                                    "regions_domain": "_".join(regs_indomain),
                                },
                            )
                        clims_ref[i] = clim
                    except Exception as e:
                        cli.log_failure(
                            e,
                            "reference %s/%s/%s for the bias maps of %s",
                            reference["model"],
                            reference["exp"],
                            reference["source"],
                            method,
                        )

                plot_bias_seaice["ref"] = clims_ref

            cli.logger.info("Plotting 2D Bias Maps for method: %s", method)

            # The netCDF are already saved, so a failure here only skips the figures
            try:
                projkw = conf_dict_2d["projections"][projection]

                longregs_indomain = [regions_dict["regions"][reg]["longname"] for reg in regions]

                # Start plotting
                psi = Plot2DSeaIce(
                    ref=plot_bias_seaice.get("ref"),
                    models=plot_bias_seaice.get("models"),
                    regions_to_plot=longregs_indomain,
                    outputdir=cli.outputdir,
                    overwrite=cli.overwrite,
                    dpi=cli.dpi,
                    loglevel=cli.config_dict["setup"]["loglevel"],
                )

                psi.plot_2d_seaice(
                    plot_type="bias",
                    months=months,
                    method=method,
                    projkw=projkw,
                    plot_ref_contour=True if method == "fraction" else False,
                    save_format=cli.save_format,
                )
            except Exception as e:
                cli.log_failure(e, "bias maps of %s", method)

    cli.close_dask_cluster()

    cli.logger.info("Sea Ice diagnostic completed.")


if __name__ == "__main__":
    main()
