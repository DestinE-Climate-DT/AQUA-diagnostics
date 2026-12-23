"""Command-line interface for Biases diagnostic."""

import argparse
import sys

from aqua.core.util import to_list
from aqua.diagnostics import Climatology, PlotBias, PlotClimatology
from aqua.diagnostics.base import DiagnosticCLI, template_parse_arguments

TOOLNAME = "Biases"
TOOLNAME_KEY = TOOLNAME.lower()


def parse_arguments(args):
    """Parse command-line arguments for Biases diagnostic.

    Args:
        args (list): list of command-line arguments to parse.
    """
    parser = argparse.ArgumentParser(description=f"{TOOLNAME} CLI")
    parser = template_parse_arguments(parser)

    # Add extra arguments
    parser.add_argument(
        "--climatology",
        action="store_true",
        help="compute and plot only the dataset climatology, without reference (default if no references are configured)",
    )
    return parser.parse_args(args)


def main(argv=None):
    """Run the Biases diagnostic CLI.

    Args:
        argv (list, optional): command-line arguments. Defaults to sys.argv[1:].
    """
    args = parse_arguments(argv if argv is not None else sys.argv[1:])

    cli = DiagnosticCLI(
        args,
        diagnostic_name=TOOLNAME_KEY,
        default_config="config-biases.yaml",
    )
    cli.prepare()
    cli.open_dask_cluster()

    # Retrieve tool-specific configuration
    tool_dict = cli.config_dict["diagnostics"].get(TOOLNAME_KEY, {})
    # Biases diagnostic
    if tool_dict and tool_dict.get("run", False):
        cli.logger.info(f"{TOOLNAME} diagnostic is enabled.")

        if len(cli.config_dict["datasets"]) > 1:
            cli.logger.warning(
                "Only the first entry in 'datasets' will be used.\nMultiple datasets are not supported by this diagnostic."
            )
        # Climatology-only mode if requested or if no reference is available
        climatology_only = args.climatology or not cli.config_dict.get("references")
        if climatology_only:
            cli.logger.info("Climatology-only mode: no reference will be used.")
        elif len(cli.config_dict["references"]) > 1:
            cli.logger.warning(
                "Only the first entry in 'references' will be used.\nMultiple references are not supported by this diagnostic."
            )
        diagnostic_name = tool_dict.get("diagnostic_name", TOOLNAME_KEY)
        dataset = cli.config_dict["datasets"][0]
        dataset_args = cli.dataset_args(dataset)
        region = tool_dict.get("region")
        regions_file_path = tool_dict.get("regions_file_path")

        variables = tool_dict.get("variables", [])
        formulae = tool_dict.get("formulae", [])
        plev = tool_dict.get("params", {}).get("default", {}).get("plev")
        seasons = tool_dict.get("params", {}).get("default", {}).get("seasons", False)
        seasons_stat = tool_dict.get("params", {}).get("default", {}).get("seasons_stat", "mean")
        vertical = tool_dict.get("params", {}).get("default", {}).get("vertical", False)

        cli.logger.debug("Selected levels for vertical plots: %s", plev)

        biases_dataset = Climatology(
            **dataset_args,
            region=region,
            regions_file_path=regions_file_path,
            diagnostic=diagnostic_name,
            outputdir=cli.outputdir,
            loglevel=cli.loglevel,
        )
        if climatology_only:
            plot_clim = PlotClimatology(
                diagnostic=diagnostic_name,
                save_format=cli.save_format,
                dpi=cli.dpi,
                outputdir=cli.outputdir,
                loglevel=cli.loglevel,
            )
        else:
            reference = cli.config_dict["references"][0]
            biases_reference = Climatology(
                **cli.reference_args(reference),
                region=region,
                regions_file_path=regions_file_path,
                diagnostic=diagnostic_name,
                outputdir=cli.outputdir,
                loglevel=cli.loglevel,
            )

        all_vars = [(v, False) for v in variables] + [(f, True) for f in formulae]

        all_plot_params = tool_dict.get("plot_params", {})
        default_params = all_plot_params.get("default", {})

        for var, is_formula in all_vars:
            cli.logger.info("Running Climatology diagnostic for %s: %s", "formula" if is_formula else "variable", var)
            var_params = all_plot_params.get(var, {})
            plot_params = {**default_params, **var_params}

            vmin, vmax = plot_params.get("vmin"), plot_params.get("vmax")
            param_dict = tool_dict.get("params", {}).get(var, {})
            units = param_dict.get("units", None)
            long_name = param_dict.get("long_name", None)
            short_name = param_dict.get("short_name", None)

            show_stats = default_params.get("show_stats", False)
            show_significance = plot_params.get("show_significance", False)
            significance_alpha = plot_params.get("significance_alpha", 0.05)
            stipple_density = plot_params.get("stipple_density", None)
            stipple_size = plot_params.get("stipple_size", 0.8)
            target_spacing_deg = plot_params.get("target_spacing_deg", 2)

            # Data and climatologies (saved as netCDF by compute_climatology): a failure skips the variable
            try:
                biases_dataset.retrieve(
                    var=var,
                    units=units,
                    formula=is_formula,
                    long_name=long_name,
                    short_name=short_name,
                    reader_kwargs=dataset.get("reader_kwargs") or {},
                )
                if not climatology_only:
                    biases_reference.retrieve(
                        var=var,
                        units=units,
                        formula=is_formula,
                        long_name=long_name,
                        short_name=short_name,
                        reader_kwargs=reference.get("reader_kwargs") or {},
                    )

                # Compute climatologies (seasonal if specified) and areas if stats are to be shown
                biases_dataset.compute_climatology(
                    seasonal=seasons,
                    seasons_stat=seasons_stat,
                    # DEPRECATED
                    # create_catalog_entry=cli.create_catalog_entry,
                    areas=bool(show_stats),
                )
                if not climatology_only:
                    biases_reference.compute_climatology(seasonal=seasons, seasons_stat=seasons_stat, areas=bool(show_stats))
            except Exception as e:
                cli.log_failure(e, "%s %s", "formula" if is_formula else "variable", var)
                continue

            if short_name is not None:
                var = short_name

            # Plots: the netCDF are already saved, so a failure here only skips the figures
            try:
                if "plev" in biases_dataset.data.get(var, {}).dims and plev:
                    plev_list = to_list(plev)
                else:
                    plev_list = [None]

                # None: chosen by PlotBias, plate_carree zoomed on a region, robinson for global or circumpolar data
                proj = plot_params.get("projection")
                proj_params = plot_params.get("projection_params", {})

                # vmin/vmax/cmap in plot_params refer to biases, so climatology uses automatic ranges
                if climatology_only:
                    # PlotClimatology does not choose a projection by itself
                    clim_kwargs = {"var": var, "proj": proj or "robinson", "proj_params": proj_params}
                    for p in plev_list:
                        try:
                            plot_clim.plot_climatology(data=biases_dataset.climatology, plev=p, **clim_kwargs)
                            if seasons:
                                plot_clim.plot_seasonal_climatology(
                                    data=biases_dataset.seasonal_climatology, plev=p, **clim_kwargs
                                )
                        except Exception as e:
                            cli.log_failure(e, "climatology plots of %s at pressure level %s", var, p)
                    if vertical and "plev" in biases_dataset.data.get(var, {}).dims:
                        plot_clim.plot_vertical_climatology(data=biases_dataset.climatology, var=var)
                    continue

                cmap = plot_params.get("cmap", "RdBu_r")

                cli.logger.debug("Using projection: %s for variable: %s", proj, var)

                if show_stats:
                    cli.logger.info("Calculating and displaying global bias statistics for variable: %s", var)
                    area = biases_dataset.climatology["cell_area"]

                # Created once, so that the vertical plot does not depend on the pressure levels
                plot_biases = PlotBias(
                    diagnostic=diagnostic_name,
                    save_format=cli.save_format,
                    dpi=cli.dpi,
                    outputdir=cli.outputdir,
                    cmap=cmap,
                    loglevel=cli.loglevel,
                )

                # Loop over pressure levels (or just once if no vertical dimension) to create plots
                for p in plev_list:
                    cli.logger.info(
                        f"Processing variable: {var} at pressure level: {p}"
                        if p
                        else f"Processing variable: {var} at surface level"
                    )
                    try:
                        plot_biases.plot_bias(
                            data=biases_dataset.climatology,
                            data_ref=biases_reference.climatology,
                            data_timeseries=biases_dataset.data,
                            data_ref_timeseries=biases_reference.data,  # data with 'time' dimension for t-test
                            var=var,
                            plev=p,
                            proj=proj,
                            proj_params=proj_params,
                            vmin=vmin,
                            vmax=vmax,
                            area=area if show_stats else None,
                            show_stats=show_stats,
                            show_significance=show_significance,
                            significance_alpha=significance_alpha,
                            stipple_density=stipple_density,
                            stipple_size=stipple_size,
                            target_spacing_deg=target_spacing_deg,
                        )

                        if seasons:
                            plot_biases.plot_seasonal_bias(
                                data=biases_dataset.seasonal_climatology,
                                data_ref=biases_reference.seasonal_climatology,
                                var=var,
                                plev=p,
                                proj=proj,
                                proj_params=proj_params,
                                vmin=vmin,
                                vmax=vmax,
                            )
                    except Exception as e:
                        cli.log_failure(e, "bias plots of %s at pressure level %s", var, p)

                if vertical and "plev" in biases_dataset.data.get(var, {}).dims:
                    cli.logger.debug("Plotting vertical bias for variable:  %s", var)
                    vmin_v, vmax_v = plot_params.get("vmin_v"), plot_params.get("vmax_v")
                    plot_biases.plot_vertical_bias(
                        data=biases_dataset.climatology,
                        data_ref=biases_reference.climatology,
                        var=var,
                        vmin=vmin_v,
                        vmax=vmax_v,
                    )
            except Exception as e:
                cli.log_failure(e, "plots of %s", var)

    cli.close_dask_cluster()

    cli.logger.info("Biases diagnostic completed.")


if __name__ == "__main__":
    main()
