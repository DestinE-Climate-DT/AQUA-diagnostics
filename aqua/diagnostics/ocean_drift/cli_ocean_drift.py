#!/usr/bin/env python3
"""Command-line interface for Ocean drift diagnostic.

This CLI allows to run the hovmoller, OceanDrift diagnostics.
Details of the run are defined in a yaml configuration file for a
single or multiple experiments.
"""

import argparse
import sys

from aqua.core.util import to_list
from aqua.diagnostics.base import DiagnosticCLI, template_parse_arguments
from aqua.diagnostics.base.defaults import DEFAULT_OCEAN_VERT_COORD
from aqua.diagnostics.ocean_drift.hovmoller import Hovmoller
from aqua.diagnostics.ocean_drift.plot_hovmoller import PlotHovmoller


def parse_arguments(args):
    """Parse command-line arguments for OceanDrift diagnostic.

    Args:
        args (list): list of command-line arguments to parse.

    """
    parser = argparse.ArgumentParser(description="OceanDrift CLI")
    parser = template_parse_arguments(parser)
    return parser.parse_args(args)


def main(argv=None):
    """Run the OceanDrift diagnostic CLI."""
    args = parse_arguments(argv if argv is not None else sys.argv[1:])

    cli = DiagnosticCLI(
        args, diagnostic_name="ocean3d", default_config="config-drift.yaml", log_name="OceanDrift CLI"
    ).prepare()
    cli.open_dask_cluster()

    logger = cli.logger
    config_dict = cli.config_dict

    dataset = cli.config_dict["datasets"][0]
    dataset_args = cli.dataset_args(dataset)

    if "hovmoller" in config_dict["diagnostics"]["ocean_drift"]:
        hovmoller_config = config_dict["diagnostics"]["ocean_drift"]["hovmoller"]
        logger.info("Hovmoller diagnostic is set to %s", hovmoller_config["run"])
        if hovmoller_config["run"]:
            regions = to_list(hovmoller_config.get("regions", None))
            diagnostic_name = hovmoller_config.get("diagnostic_name", "ocean_drift")
            var = hovmoller_config.get("var", None)
            dim_mean = hovmoller_config.get("dim_mean", ["lat", "lon"])
            vert_coord = hovmoller_config.get("vert_coord", DEFAULT_OCEAN_VERT_COORD)
            # Add the global region if not present
            # if regions != [None]:
            #    regions.append(None)

            anomaly_ref = "t0"
            reader_kwargs = dataset.get("reader_kwargs") or {}

            logger.info("Processing regions: %s", regions)
            try:
                data_hovmoller = Hovmoller(
                    **dataset_args, diagnostic_name=diagnostic_name, vert_coord=vert_coord, loglevel=cli.loglevel
                )
                if not cli.plot_only:
                    data_hovmoller.run(
                        regions=regions,
                        var=var,
                        dim_mean=dim_mean,
                        anomaly_ref=anomaly_ref,
                        outputdir=cli.outputdir,
                        reader_kwargs=reader_kwargs,
                        overwrite=cli.overwrite,
                        save_netcdf=cli.save_netcdf,
                    )

                # Populate from the netcdf files, written just now or by a previous run. Results computed
                # without saving them are already in memory, and older files must not replace them.
                if cli.plot_only or cli.save_netcdf:
                    data_hovmoller.load(
                        regions=regions,
                        anomaly_ref=anomaly_ref,
                        outputdir=cli.outputdir,
                        reader_kwargs=reader_kwargs,
                        expect_netcdf=cli.plot_only,
                    )
            except Exception as e:
                logger.error("Error processing regions %s: %s", regions, e)
            else:
                if not data_hovmoller.processed_data:
                    reason = ", and plot_only is true so nothing was computed" if cli.plot_only else ""
                    logger.warning("No Hovmoller results found in %s%s, skipping the plots", cli.outputdir, reason)
                for region, processed in data_hovmoller.processed_data.items():
                    try:
                        hov_plot = PlotHovmoller(
                            diagnostic_name=diagnostic_name,
                            data=processed,
                            vert_coord=vert_coord,
                            outputdir=cli.outputdir,
                            loglevel=cli.loglevel,
                        )

                        save_format = getattr(cli, "save_format", None)
                        if not save_format:
                            logger.debug("No plot output requested, skipping plot generation for region %s", region)
                            continue
                        logger.info("Saving Hovmoller plots for region %s with formats: %s", region, save_format)

                        hov_plot.plot_hovmoller(overwrite=cli.overwrite, save_format=save_format, dpi=cli.dpi)
                        hov_plot.plot_timeseries(overwrite=cli.overwrite, save_format=save_format, dpi=cli.dpi)
                    except Exception as e:
                        logger.error("Error plotting region %s: %s", region, e)

    cli.close_dask_cluster()

    logger.info("Ocean Drift diagnostic completed.")


if __name__ == "__main__":
    main()
