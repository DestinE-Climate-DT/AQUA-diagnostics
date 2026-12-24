#!/usr/bin/env python3
"""Command-line interface for Ocean stratification diagnostic.

This CLI allows to run the stratification, OceanStratification diagnostics.
Details of the run are defined in a yaml configuration file for a
single or multiple experiments.
"""

import argparse
import sys

from aqua.core.util import to_list
from aqua.diagnostics.base import DiagnosticCLI, template_parse_arguments
from aqua.diagnostics.base.defaults import DEFAULT_OCEAN_VERT_COORD
from aqua.diagnostics.ocean_stratification import PlotMLD, PlotStratification
from aqua.diagnostics.ocean_stratification.stratification import Stratification


def parse_arguments(args):
    """Parse command-line arguments for OceanStratification diagnostic.

    Args:
        args (list): list of command-line arguments to parse.

    """
    parser = argparse.ArgumentParser(description="OceanStratification CLI")
    parser = template_parse_arguments(parser)
    return parser.parse_args(args)


def main(argv=None):
    """Run the OceanStratification diagnostic CLI."""
    args = parse_arguments(argv if argv is not None else sys.argv[1:])

    cli = DiagnosticCLI(
        args,
        diagnostic_name="ocean3d",
        default_config="config-stratification.yaml",
        log_name="OceanStratification CLI",
    ).prepare()
    cli.open_dask_cluster()

    logger = cli.logger
    config_dict = cli.config_dict

    dataset = cli.config_dict["datasets"][0]
    dataset_args = cli.dataset_args(dataset)
    cli.logger.debug(f"Dataset args: {dataset_args}")

    if "references" in config_dict:
        references = config_dict["references"]
        logger.info(f"References found: {references}")
        reference = config_dict["references"][0]
        reference_args = cli.reference_args(reference)
        cli.logger.debug(f"Reference args: {reference_args}")

    if "stratification" in config_dict["diagnostics"]["ocean_stratification"]:
        stratification_config = config_dict["diagnostics"]["ocean_stratification"]["stratification"]
        logger.info(f"Stratification diagnostic is set to {stratification_config['run']}")
        if stratification_config["run"]:
            regions = to_list(stratification_config.get("regions", None))
            diagnostic_name = stratification_config.get("diagnostic_name", "ocean_stratification")
            climatologies = stratification_config.get("climatology", None)
            vert_coord = stratification_config.get("vert_coord", DEFAULT_OCEAN_VERT_COORD)
            var = stratification_config.get("var", None)
            # dim_mean = stratification_config.get("dim_mean", ["lat", "lon"])
            dim_mean = ["lat", "lon"]
            model_stratification = Stratification(
                **dataset_args,
                diagnostic_name=diagnostic_name,
                vert_coord=vert_coord,
                loglevel=cli.loglevel,
            )
            if not cli.plot_only:
                model_stratification.run(
                    regions=regions,
                    var=var,
                    dim_mean=dim_mean,
                    mld=False,
                    climatology=climatologies,
                    outputdir=cli.outputdir,
                    reader_kwargs=dataset.get("reader_kwargs") or {},
                    overwrite=cli.overwrite,
                    save_netcdf=cli.save_netcdf,
                )
            # Populate from the netcdf files, written just now or by a previous run. Results computed
            # without saving them are already in memory, and older files must not replace them.
            if cli.plot_only or cli.save_netcdf:
                model_stratification.load(
                    regions=regions,
                    climatology=climatologies,
                    mld=False,
                    outputdir=cli.outputdir,
                    reader_kwargs=dataset.get("reader_kwargs") or {},
                    expect_netcdf=cli.plot_only,
                )
            if "references" in config_dict:
                logger.info("Processing reference data")
                obs_stratification = Stratification(
                    **reference_args,
                    diagnostic_name=diagnostic_name,
                    vert_coord=vert_coord,
                    loglevel=cli.loglevel,
                )
                if not cli.plot_only:
                    obs_stratification.run(
                        regions=regions,
                        var=var,
                        dim_mean=dim_mean,
                        mld=False,
                        climatology=climatologies,
                        outputdir=cli.outputdir,
                        reader_kwargs=reference.get("reader_kwargs") or {},
                        overwrite=cli.overwrite,
                        save_netcdf=cli.save_netcdf,
                    )
                if cli.plot_only or cli.save_netcdf:
                    obs_stratification.load(
                        regions=regions,
                        climatology=climatologies,
                        mld=False,
                        outputdir=cli.outputdir,
                        reader_kwargs=reference.get("reader_kwargs") or {},
                        expect_netcdf=cli.plot_only,
                    )
            else:
                obs_stratification = None
            if not model_stratification.processed_data:
                reason = ", and plot_only is true so nothing was computed" if cli.plot_only else ""
                logger.warning("No stratification results found in %s%s, skipping the plots", cli.outputdir, reason)
            for (region, climatology), model_data in model_stratification.processed_data.items():
                obs_data = (
                    obs_stratification.processed_data.get((region, climatology)) if obs_stratification is not None else None
                )
                if obs_stratification is not None and obs_data is None:
                    logger.warning(
                        "No reference stratification results for region %s, climatology %s: plotting without it",
                        region,
                        climatology,
                    )
                strat_plot = PlotStratification(
                    data=model_data[["thetao", "so", "rho"]],
                    obs=(obs_data[["thetao", "so", "rho"]] if obs_data is not None else None),
                    diagnostic_name=diagnostic_name,
                    vert_coord=vert_coord,
                    outputdir=cli.outputdir,
                    loglevel=cli.loglevel,
                )
                strat_plot.plot_stratification(save_format=cli.save_format, dpi=cli.dpi)

    if "mld" in config_dict["diagnostics"]["ocean_stratification"]:
        mld_config = config_dict["diagnostics"]["ocean_stratification"]["mld"]
        logger.info(f"Stratification diagnostic is set to {mld_config['run']}")
        if mld_config["run"]:
            regions = to_list(mld_config.get("regions", None))
            diagnostic_name = mld_config.get("diagnostic_name", "ocean_stratification")
            climatologies = mld_config.get("climatology", None)
            vert_coord = mld_config.get("vert_coord", None)
            var = mld_config.get("var", None)
            model_stratification = Stratification(
                **dataset_args,
                diagnostic_name=diagnostic_name,
                vert_coord=vert_coord,
                loglevel=cli.loglevel,
            )
            if not cli.plot_only:
                model_stratification.run(
                    regions=regions,
                    var=var,
                    mld=True,
                    climatology=climatologies,
                    outputdir=cli.outputdir,
                    reader_kwargs=dataset.get("reader_kwargs") or {},
                    overwrite=cli.overwrite,
                    save_netcdf=cli.save_netcdf,
                )
            # Same logic as the stratification section above
            if cli.plot_only or cli.save_netcdf:
                model_stratification.load(
                    regions=regions,
                    climatology=climatologies,
                    mld=True,
                    outputdir=cli.outputdir,
                    reader_kwargs=dataset.get("reader_kwargs") or {},
                    expect_netcdf=cli.plot_only,
                )
            if "references" in config_dict:
                logger.info("Processing reference data")
                obs_stratification = Stratification(
                    **reference_args,
                    diagnostic_name=diagnostic_name,
                    vert_coord=vert_coord,
                    loglevel=cli.loglevel,
                )
                if not cli.plot_only:
                    obs_stratification.run(
                        regions=regions,
                        var=var,
                        mld=True,
                        climatology=climatologies,
                        outputdir=cli.outputdir,
                        reader_kwargs=reference.get("reader_kwargs") or {},
                        overwrite=cli.overwrite,
                        save_netcdf=cli.save_netcdf,
                    )
                if cli.plot_only or cli.save_netcdf:
                    obs_stratification.load(
                        regions=regions,
                        climatology=climatologies,
                        mld=True,
                        outputdir=cli.outputdir,
                        reader_kwargs=reference.get("reader_kwargs") or {},
                        expect_netcdf=cli.plot_only,
                    )
            else:
                obs_stratification = None
            if not model_stratification.processed_data:
                reason = ", and plot_only is true so nothing was computed" if cli.plot_only else ""
                logger.warning("No MLD results found in %s%s, skipping the plots", cli.outputdir, reason)
            for (region, climatology), model_data in model_stratification.processed_data.items():
                obs_data = (
                    obs_stratification.processed_data.get((region, climatology)) if obs_stratification is not None else None
                )
                if obs_stratification is not None and obs_data is None:
                    logger.warning(
                        "No reference MLD results for region %s, climatology %s: plotting without it", region, climatology
                    )
                mld_plot = PlotMLD(
                    data=model_data[["mld"]],
                    obs=(obs_data[["mld"]] if obs_data is not None else None),
                    diagnostic_name=diagnostic_name,
                    outputdir=cli.outputdir,
                    loglevel=cli.loglevel,
                )
                mld_plot.plot_mld(region=region, proj_name="Orthographic", save_format=cli.save_format, dpi=cli.dpi)

    cli.close_dask_cluster()

    logger.info("Ocean stratification diagnostic completed.")


if __name__ == "__main__":
    main()
