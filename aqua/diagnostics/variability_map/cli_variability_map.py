"""
Command-line interface for VariabilityMap diagnostic.

This CLI allows to plot maps of VariabilityMap (STD in time dimension)
defined in a yaml configuration file for single model and reference dataset.
"""

import argparse
import sys

from aqua.diagnostics.base import DiagnosticCLI, load_var_config, template_parse_arguments
from aqua.diagnostics.variability_map import PlotVariabilityMap, VariabilityMap

# Default config, in aqua/diagnostics/templates/collections/
DEFAULT_CONFIG = "config-variability_map.yaml"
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
    cli = DiagnosticCLI(args, diagnostic_name=TOOLNAME, default_config=DEFAULT_CONFIG, log_name="VariabilityMap CLI").prepare()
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

        plot_params = tool_dict.get("plot_params") or {}

        plot_class = PlotVariabilityMap(
            diagnostic_name=diagnostic_name,
            outputdir=cli.outputdir,
            overwrite=cli.overwrite,
            save_format=cli.save_format,
            dpi=cli.dpi,
            loglevel=cli.loglevel,
        )

        for var in tool_dict.get("variables") or []:
            cli.logger.info("VariabilityMap diagnostic for %s", var)
            # params.default updated by params.<var>: the dataset and the reference are processed in the same way
            var_config, _ = load_var_config(cli.config_dict, var, diagnostic=TOOLNAME)
            options = {key: var_config.get(key, False) for key in ("anomalies", "detrend")}
            try:
                model_map = _compute(cli, cli.dataset_args(dataset), dataset, var, diagnostic_name, options)
            except Exception as e:
                cli.log_failure(e, "variable %s", var)
                continue

            ref_map = None
            if reference is not None:
                try:
                    ref_map = _compute(cli, cli.reference_args(reference), reference, var, diagnostic_name, options)
                except Exception as e:
                    cli.log_failure(e, "reference of variable %s", var)

            for region, plot_args in _region_plot_args(plot_params, var).items():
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
                            contour=plot_args["contour"],
                        )
                    except Exception as e:
                        cli.log_failure(e, "%s difference map of %s", region or "global", var)
            cli.logger.info("VariabilityMap diagnostic for %s completed.", var)
    finally:
        cli.close_dask_cluster()


def _region_plot_args(plot_params, var):
    """Plot settings of a variable for each region, None being the global map: the default ones updated by its own."""
    var_params = {**(plot_params.get("default") or {}), **(plot_params.get(var) or {})}
    map_args = {
        "proj": var_params.get("projection", "robinson"),
        "proj_params": var_params.get("projection_params", {}),
        "contour": var_params.get("contour", False),
        "vmin": var_params.get("vmin"),
        "vmax": var_params.get("vmax"),
        "cmap": var_params.get("cmap") or "RdBu_r",
    }
    region_args = {None: map_args}
    sub_region = plot_params.get("sub_region") or {}
    if sub_region.get("name"):
        region_args[sub_region["name"]] = {
            **map_args,
            "proj": sub_region.get("projection", "plate_carree"),
            "proj_params": sub_region.get("projection_params", {}),
            "contour": sub_region.get("contour", False),
        }
    return region_args


def _compute(cli, dataset_args, entry, var, diagnostic_name, options):
    """Compute (and save) the STD map of one dataset or reference, with the anomalies and detrend options."""
    std_map = VariabilityMap(
        **dataset_args,
        var=var,
        **options,
        reader_kwargs=entry.get("reader_kwargs") or {},
        diagnostic_name=diagnostic_name,
        loglevel=cli.loglevel,
    )
    std_map.run(outputdir=cli.outputdir, overwrite=cli.overwrite, save_netcdf=cli.save_netcdf)
    return std_map


def _select(std_map, region):
    """STD map of a region, from the global one already computed. The global map itself if region is None."""
    if region is None:
        return std_map.data_std
    return std_map.select_region(std_map.data_std, region=region)["data"]


if __name__ == "__main__":
    main()
