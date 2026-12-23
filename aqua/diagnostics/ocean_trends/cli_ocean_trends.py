#!/usr/bin/env python3
"""Command-line interface for Ocean trends diagnostic.

This CLI allows to run the trends, OceanTrends diagnostics.
Details of the run are defined in a yaml configuration file for a
single or multiple experiments.
"""

import argparse
import sys

from aqua.core.exceptions import NoDataError
from aqua.core.util import to_list
from aqua.diagnostics.base import DiagnosticCLI, template_parse_arguments
from aqua.diagnostics.base.defaults import DEFAULT_OCEAN_VERT_COORD
from aqua.diagnostics.ocean_trends import PlotTrends, Trends


def parse_arguments(args):
    """Parse command-line arguments for OceanTrends diagnostic.

    Args:
        args (list): list of command-line arguments to parse.

    """
    parser = argparse.ArgumentParser(description="OceanTrends CLI")
    parser = template_parse_arguments(parser)
    return parser.parse_args(args)


def main(argv=None):
    """Run the OceanTrends diagnostic CLI."""
    args = parse_arguments(argv if argv is not None else sys.argv[1:])

    cli = DiagnosticCLI(args, "ocean3d", "config-trends.yaml", log_name="OceanTrends CLI").prepare()
    cli.open_dask_cluster()

    config_dict = cli.config_dict

    dataset = config_dict["datasets"][0]
    dataset_args = cli.dataset_args(dataset)

    # Output options (from cli_base)
    reader_kwargs = dataset.get("reader_kwargs") or {}
    outputdir = cli.outputdir
    overwrite = cli.overwrite
    save_format = cli.save_format
    dpi = cli.dpi

    ocean_trends_cfg = config_dict["diagnostics"].get("ocean_trends", {})
    if "multilevel" in ocean_trends_cfg or "zonal" in ocean_trends_cfg:
        multilevel_config = ocean_trends_cfg.get("multilevel", {})
        zonal_config = ocean_trends_cfg.get("zonal", {})
        trends_config = multilevel_config if multilevel_config.get("run") else zonal_config
        cli.logger.info(
            "Ocean Trends diagnostic: multilevel=%s, zonal=%s",
            multilevel_config.get("run", False),
            zonal_config.get("run", False),
        )
        if multilevel_config.get("run", False) or zonal_config.get("run", False):
            diagnostic_name = trends_config.get("diagnostic_name", "ocean_trends")
            var = trends_config.get("var", None)
            # dim_mean = trends_config.get("dim_mean", None)
            vert_coord = trends_config.get("vert_coord", DEFAULT_OCEAN_VERT_COORD)
            # Add the global region if not present
            # if regions != [None] or 'go' not in regions:
            #     regions.append('go')

            # Calculating Trend on whole dataset

            # A failing dataset leaves nothing to plot: all its variables are retrieved and saved together
            trend_coef = None
            try:
                data_trends = Trends(
                    **dataset_args, diagnostic_name=diagnostic_name, vert_coord=vert_coord, loglevel=cli.loglevel
                )
                if not cli.plot_only:
                    data_trends.run(
                        # region=region,
                        var=var,
                        # dim_mean=dim_mean,
                        outputdir=outputdir,
                        overwrite=overwrite,
                        reader_kwargs=reader_kwargs,
                        save_netcdf=cli.save_netcdf,
                    )

                # Populate from the netcdf file, written just now or by a previous run. Results computed
                # without saving them are already in memory, and an older file must not replace them.
                if cli.plot_only or cli.save_netcdf:
                    data_trends.load(outputdir=outputdir, reader_kwargs=reader_kwargs)

                trend_coef = data_trends.trend_coef
                if trend_coef is None:
                    reason = ", and plot_only is true so nothing was computed" if cli.plot_only else ""
                    raise NoDataError(f"No trend results found in {outputdir}{reason}")
            except Exception as e:
                cli.log_failure(
                    e, "dataset %s/%s/%s for %s", dataset["model"], dataset["exp"], dataset["source"], ", ".join(to_list(var))
                )

            # Plots: the netCDF are already saved, so a failure here only skips that figure
            if trend_coef is not None:
                for region in multilevel_config.get("regions", [None]) if multilevel_config.get("run", False) else []:
                    try:
                        cli.logger.info("Processing region: %s", region)
                        data_trends_region, region = data_trends.select_region(data=trend_coef, region=region)

                        trends_plot = PlotTrends(
                            data=data_trends_region,
                            diagnostic_name=diagnostic_name,
                            vert_coord=vert_coord,
                            outputdir=outputdir,
                            overwrite=overwrite,
                            loglevel=cli.loglevel,
                        )

                        trends_plot.plot_multilevel(
                            levels=[10, 100, 500, 1000],
                            cbar_limits={
                                "thetao": {
                                    "vmin": -0.1,
                                    "vmax": 0.1,
                                },
                                "so": {
                                    "vmin": -0.05,
                                    "vmax": 0.05,
                                },
                            },
                            sym=True,
                            save_format=save_format,
                            dpi=dpi,
                        )
                    except Exception as e:
                        cli.log_failure(e, "multilevel trend plot in region %s", region or "global")

                zonal_regions = zonal_config.get("regions", [None]) if zonal_config.get("run", False) else []
                for region in zonal_regions:
                    try:
                        cli.logger.info("Processing zonal region: %s", region)
                        data_trends_region, region = data_trends.select_region(data=trend_coef, region=region)

                        zonal_trend_plot = PlotTrends(
                            data=data_trends_region.mean("lon", keep_attrs=True),
                            diagnostic_name=zonal_config.get("diagnostic_name", diagnostic_name),
                            vert_coord=zonal_config.get("vert_coord", vert_coord),
                            outputdir=outputdir,
                            overwrite=overwrite,
                            loglevel=cli.loglevel,
                        )
                        zonal_trend_plot.plot_zonal(save_format=save_format, dpi=dpi)
                    except Exception as e:
                        cli.log_failure(e, "zonal trend plot in region %s", region or "global")

    cli.close_dask_cluster()

    cli.logger.info("Ocean Trends diagnostic completed.")


if __name__ == "__main__":
    main()
