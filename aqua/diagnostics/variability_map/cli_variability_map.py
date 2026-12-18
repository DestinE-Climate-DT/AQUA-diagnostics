"""
Command-line interface for VariabilityMap diagnostic.

This CLI allows to plot maps of VariabilityMap (STD in time dimension)
defined in a yaml configuration file for single model and reference dataset.
"""

import argparse
import sys

from aqua.diagnostics.base import DiagnosticCLI, template_parse_arguments
from aqua.diagnostics.variability_map import PlotVariabilityMap, VariabilityMap

# Default config, in aqua/diagnostics/templates/collections/
DEFAULT_CONFIG = "config-variability_map.yaml"
DEFAULT_DIAGNOSTIC_NAME = "ocean2d"
TOOLNAME = "variabilitymap"


def parse_arguments(args):
    """
    Parse command-line arguments for VariabilityMap diagnostic.

    Args:
        args (list[str]): list of command-line arguments to parse.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="VariabilityMap CLI")
    parser = template_parse_arguments(parser)
    return parser.parse_args(args)


def main(argv=None):
    """
    Run the VariabilityMap diagnostic CLI.

    Args:
        argv (list[str], optional): command-line arguments. Defaults to sys.argv[1:].
    """
    args = parse_arguments(argv if argv is not None else sys.argv[1:])
    cli = DiagnosticCLI(args, diagnostic_name=DEFAULT_DIAGNOSTIC_NAME, default_config=DEFAULT_CONFIG).prepare()
    cli.open_dask_cluster()
    try:
        tool_dict = cli.config_dict["diagnostics"].get(TOOLNAME) or {}
        if not tool_dict.get("run", False):
            cli.logger.info("VariabilityMap is disabled, nothing to do")
            return
        diagnostic_name = tool_dict.get("diagnostic_name", "variability_map")
        dataset = cli.config_dict["datasets"][0]
        # Only the first dataset and the first reference are used
        references = cli.config_dict.get("references") or []
        reference = references[0] if references else None

        plot_params = tool_dict.get("plot_params", {})
        default_plot = plot_params.get("default", {})
        sub_region = plot_params.get("sub_region") or {}
        map_args = {
            "proj": default_plot.get("projection", "robinson"),
            "proj_params": default_plot.get("projection_params", {}),
            "contour": default_plot.get("contour", False),
            "vmin": default_plot.get("vmin"),
            "vmax": default_plot.get("vmax"),
            "cmap": default_plot.get("cmap") or "RdBu_r",
        }
        # Plot settings of each region, None is the global map
        region_args = {None: map_args}
        if sub_region.get("name"):
            region_args[sub_region["name"]] = {
                **map_args,
                "proj": sub_region.get("projection", "plate_carree"),
                "proj_params": sub_region.get("projection_params", {}),
                "contour": sub_region.get("contour", False),
            }

        plot_class = PlotVariabilityMap(
            diagnostic_name=diagnostic_name,
            outputdir=cli.outputdir,
            rebuild=cli.rebuild,
            save_format=cli.save_format,
            dpi=cli.dpi,
            loglevel=cli.loglevel,
        )

        for var in tool_dict.get("variables") or []:
            cli.logger.info("VariabilityMap diagnostic for %s", var)
            try:
                model_map = _compute(cli, cli.dataset_args(dataset), dataset, var, diagnostic_name)
            except Exception as e:
                cli.log_failure(e, "variable %s", var)
                continue

            ref_map = None
            if reference is not None:
                try:
                    ref_map = _compute(cli, cli.reference_args(reference), reference, var, diagnostic_name)
                except Exception as e:
                    cli.log_failure(e, "reference of variable %s", var)

            for region, plot_args in region_args.items():
                for std_map in filter(None, (model_map, ref_map)):
                    try:
                        plot_class.plot(_select(std_map, region), **plot_args)
                    except Exception as e:
                        cli.log_failure(e, "%s map of %s for %s", region or "global", var, std_map.model)

                if ref_map is not None:
                    try:
                        plot_class.plot_diff(
                            _select(model_map, region),
                            _select(ref_map, region),
                            proj=plot_args["proj"],
                            proj_params=plot_args["proj_params"],
                            contour=True,
                        )
                    except Exception as e:
                        cli.log_failure(e, "%s difference map of %s", region or "global", var)
            cli.logger.info("VariabilityMap diagnostic for %s completed.", var)
    finally:
        cli.close_dask_cluster()


def _compute(cli, dataset_args, entry, var, diagnostic_name):
    """Compute (and save) the STD map of one dataset or reference."""
    std_map = VariabilityMap(
        **dataset_args,
        var=var,
        reader_kwargs=entry.get("reader_kwargs") or {},
        diagnostic_name=diagnostic_name,
        loglevel=cli.loglevel,
    )
    std_map.run(outputdir=cli.outputdir, rebuild=cli.rebuild, save_netcdf=cli.save_netcdf)
    return std_map


def _select(std_map, region):
    """STD map of a region, from the global one already computed. The global map itself if region is None."""
    if region is None:
        return std_map.data_std
    return std_map.select_region(std_map.data_std, region=region)["data"]


if __name__ == "__main__":
    main()
