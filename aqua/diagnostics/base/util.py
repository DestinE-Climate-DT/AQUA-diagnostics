"""
Utility functions for the CLI
"""

import argparse
import json
import os
from functools import partial, wraps

import xarray as xr
from dask.distributed import Client, LocalCluster

from aqua.core.configurer import ConfigLocator
from aqua.core.data_model.coordidentifier import CoordIdentifier
from aqua.core.logger import log_configure
from aqua.core.util import get_arg, load_yaml


def template_parse_arguments(
    parser: argparse.ArgumentParser,
    extra_parser_options: set | None = None,
) -> argparse.ArgumentParser:
    """
    Add the default arguments to the parser.

    Args:
        parser: argparse.ArgumentParser
        extra_parser_options: Additional parser options to check for conflicts in reader_kwargs.
                             Defaults to None.

    Returns:
        argparse.ArgumentParser
    """
    parser.add_argument("--loglevel", "-l", type=str, required=False, help="loglevel")
    parser.add_argument("--catalog", type=str, required=False, help="catalog name")
    parser.add_argument("--model", type=str, required=False, help="model name")
    parser.add_argument("--exp", type=str, required=False, help="experiment name")
    parser.add_argument("--source", type=str, required=False, help="source name")
    parser.add_argument("--realization", type=str, default=None, help="realization name (default: None)")
    parser.add_argument("--config", "-c", type=str, default=None, help="yaml configuration file")
    parser.add_argument("--nworkers", "-n", type=int, required=False, help="number of workers")
    parser.add_argument("--cluster", type=str, required=False, help="cluster address")
    parser.add_argument("--regrid", type=str, required=False, help="target regrid resolution")
    parser.add_argument("--outputdir", type=str, required=False, help="output directory")
    parser.add_argument("--startdate", type=str, required=False, help="start date (YYYY-MM-DD)")
    parser.add_argument("--enddate", type=str, required=False, help="end date (YYYY-MM-DD)")

    # argparse's `type` callable only ever receives the raw string value, so we bind
    # extra_parser_options via partial; `wraps` keeps a readable __name__ for error messages.
    reader_kwargs_type = wraps(_parse_reader_kwargs)(partial(_parse_reader_kwargs, extra_parser_options=extra_parser_options))
    parser.add_argument(
        "--reader_kwargs",
        type=reader_kwargs_type,
        metavar="JSON",
        help='additional Reader kwargs as a JSON object, e.g. \'{"engine": "polytope", "chunks": {"time": 12}}\'; '
        "use dedicated flags for dataset selection, regrid, dates, loglevel, realization etc.",
    )

    return parser


def open_cluster(nworkers, cluster, loglevel: str = "WARNING"):
    """
    Open a dask cluster if nworkers is provided, otherwise connect to an existing cluster.

    Args:
        nworkers (int): number of workers
        cluster (str): cluster address
        loglevel (str): logging level

    Returns:
        client (dask.distributed.Client): dask client
        cluster (dask.distributed.LocalCluster): dask cluster
        private_cluster (bool): whether the cluster is private
    """

    logger = log_configure(log_name="Cluster", log_level=loglevel)

    private_cluster = False
    if nworkers or cluster:
        if not cluster:
            cluster = LocalCluster(n_workers=nworkers, threads_per_worker=1)
            logger.info(f"Initializing private cluster {cluster.scheduler_address} with {nworkers} workers.")
            private_cluster = True
        else:
            logger.info(f"Connecting to cluster {cluster}.")

        client = Client(cluster)
    else:
        client = None

    return client, cluster, private_cluster


def close_cluster(client, cluster, private_cluster, loglevel: str = "WARNING"):
    """
    Close the dask cluster and client.

    Args:
        client (dask.distributed.Client): dask client
        cluster (dask.distributed.LocalCluster): dask cluster
        private_cluster (bool): whether the cluster is private
        loglevel (str): logging level
    """
    logger = log_configure(log_name="Cluster", log_level=loglevel)

    if client:
        client.close()
        logger.debug("Dask client closed.")

    if private_cluster:
        cluster.close()
        logger.debug("Dask cluster closed.")


def get_diagnostic_configpath(diagnostic: str, folder="templates", loglevel="WARNING") -> str:
    """
    Get the path to the diagnostic configuration directory.

    Args:
        diagnostic (str): diagnostic name
        folder (str): "templates" (default) for the blank collection templates in ``templates/collections``,
            or "tools" for the static files of the tool in ``tools/<diagnostic>``. Both are shared folders of the
            AQUA configuration folder: they do not depend on the active project.
        loglevel (str): logging level. Default is 'WARNING'.

    Returns:
        str: path to the diagnostic configuration directory

    Raises:
        ValueError: if ``folder`` is not "templates" or "tools".
    """
    if folder not in ("tools", "templates"):
        raise ValueError(f"Invalid folder name: {folder}. Must be 'tools' or 'templates'.")
    logger = log_configure(log_name="get_diagnostic_configpath", log_level=loglevel)
    configdir = ConfigLocator(logger=logger).configdir
    if folder == "tools":
        return os.path.join(configdir, "tools", diagnostic)
    return os.path.join(configdir, "templates", "collections")


def load_diagnostic_config(
    diagnostic: str, config: str = None, default_config: str = None, folder="templates", loglevel: str = "WARNING"
):
    """
    Load the diagnostic configuration file and return the configuration dictionary.

    Args:
        diagnostic (str): diagnostic name
        config (str): configuration file. If provided, it is loaded and the other arguments are ignored.
        default_config (str): file loaded from ``folder`` when ``config`` is not provided.
            Defaults to "config-{diagnostic}.yaml".
        folder (str): "templates" (default, ``templates/collections``) or "tools" (``tools/<diagnostic>``).
        loglevel (str): logging level. Default is 'WARNING'.

    Returns:
        dict: configuration dictionary
    """
    if config:
        return load_yaml(config)

    if not default_config:
        default_config = f"config-{diagnostic}.yaml"

    filename = os.path.join(get_diagnostic_configpath(diagnostic, folder=folder, loglevel=loglevel), default_config)

    return load_yaml(filename)


def load_var_config(
    config_dict: dict,
    var,
    diagnostic: str,
    prepend_global: bool = False,
    collapse_freq_keys: tuple | None = None,
) -> tuple:
    """
    Build the variable-specific configuration for a diagnostic CLI.
    Merge precedence: params.default < params.<var_name> < inline dict.

    Args:
        config_dict (dict): full configuration dictionary.
        var (str | dict): variable name, or inline dict (any keys the diagnostic expects, e.g. ``units``,
            ``long_name``, ``regions``); the optional ``name`` key is the only one read here, to look up ``params.<name>``.
        diagnostic (str): key under ``config_dict["diagnostics"]`` to read from.
        prepend_global (bool): if True, always prepend ``None`` to the regions list (deduped), so the diagnostic
            is also run on the full (global) domain in addition to any configured regions.
        collapse_freq_keys (tuple | None): if set, pop these boolean flags and combine the True ones into a ``freq`` list.

    Returns:
        tuple: ``(var_config, regions)``; ``regions`` is always popped from ``var_config``.

    Raises:
        ValueError: if ``var`` is a string but the ``diagnostics.<diagnostic>`` block is missing or empty.
    """
    # Read the diagnostic-specific config block. Per-variable settings live
    # under params.<var_name>; shared defaults under params.default.
    diag_block = config_dict.get("diagnostics", {}).get(diagnostic, {}) or {}
    params = diag_block.get("params", {}) or {}
    default_params = params.get("default", {}) or {}

    # Merge precedence: params.default < params.<var_name> < inline dict.
    # Rightmost dict wins, so an inline override beats per-var which beats default.
    if isinstance(var, dict):
        var_name = var.get("name")
        var_specific = (params.get(var_name, {}) or {}) if var_name else {}
        var_config = {**default_params, **var_specific, **var}
    else:
        if not diag_block:
            raise ValueError(
                f"Cannot resolve config for variable '{var}': section 'diagnostics.{diagnostic}' is missing or empty."
            )
        var_name = var
        var_specific = params.get(var_name, {}) or {}
        var_config = {**default_params, **var_specific}
        var_config.setdefault("name", var_name)

    # Collapse boolean frequency flags (e.g. hourly/daily/monthly/annual) into a single `freq` list,
    # because Timeseries.run() expects a list of active frequencies, not separate booleans.
    if collapse_freq_keys:
        freq = [key for key in collapse_freq_keys if var_config.get(key)]
        for key in collapse_freq_keys:
            # The flags are then popped so they do not propagate as stray kwargs downstream
            var_config.pop(key, None)
        var_config["freq"] = freq

    # Regions are returned separately and not consumed as a kwarg by the diagnostic,
    # so with prepend_global=True the global case (None) is always run first.
    regions_in_config = var_config.pop("regions", None)
    if prepend_global:
        regions = [None]
        if regions_in_config:
            regions.extend(r for r in regions_in_config if r is not None)
    else:
        regions = list(regions_in_config) if regions_in_config else [None]

    return var_config, regions


def merge_config_args(config: dict, args: argparse.Namespace, loglevel: str = "WARNING") -> dict:
    """
    Merge the configuration dictionary with the arguments of the CLI.

    Args:
        config (dict): configuration dictionary
        args (argparse.Namespace): arguments of the CLI
        loglevel (str): logging level. Default is 'WARNING'.

    Returns:
        dict: merged configuration dictionary
    """
    logger = log_configure(log_name="merge_config_args", log_level=loglevel)
    datasets = config["datasets"]

    # Override the first dataset in the config file if provided in the command line
    datasets[0]["catalog"] = get_arg(args, "catalog", datasets[0]["catalog"])
    datasets[0]["model"] = get_arg(args, "model", datasets[0]["model"])
    datasets[0]["exp"] = get_arg(args, "exp", datasets[0]["exp"])
    datasets[0]["source"] = get_arg(args, "source", datasets[0]["source"])
    # CLI dataset overrides apply only to the first configured dataset.
    reader_kwargs_arg = get_arg(args, "reader_kwargs", None)
    realization = get_arg(args, "realization", None)
    if reader_kwargs_arg or realization:
        reader_kwargs = dict(datasets[0].get("reader_kwargs") or {})
        if reader_kwargs_arg:
            logger.info("Merging --reader_kwargs into dataset reader_kwargs: %s", reader_kwargs_arg)
            reader_kwargs.update(reader_kwargs_arg)
        if realization:
            logger.info("Realization option is set to: %s", realization)
            reader_kwargs["realization"] = realization
        datasets[0]["reader_kwargs"] = reader_kwargs

    config["output"]["outputdir"] = get_arg(args, "outputdir", config["output"]["outputdir"])

    logger.debug("Analyzing models:")
    for model in config["datasets"]:
        logger.debug(f"  - {model['catalog']} {model['model']} {model['exp']} {model['source']}")

    if "references" in config:
        logger.debug("Using reference data:")
        for ref in config["references"]:
            logger.debug(f"  - {ref['catalog']} {ref['model']} {ref['exp']} {ref['source']}")

    return config


def find_vert_coord(ds: xr.Dataset | xr.DataArray) -> list[str]:
    """
    Identify the vertical coordinate name(s) based on coordinate units. Returns always a list.
    The list will be empty if none found.
    """
    coords = CoordIdentifier(ds.coords).identify_coords()
    full_vert_coord = [y["name"] for x, y in coords.items() if y is not None and x in ["isobaric", "depth", "height"]]
    return full_vert_coord


def _parse_reader_kwargs(value, extra_parser_options=None):
    """
    Parse a JSON object of Reader kwargs without overriding default parser options.

    Args:
        value (str): JSON string representing Reader kwargs.
        extra_parser_options (set, optional): Additional parser options to check for conflicts. Defaults to None.

    Returns:
        dict: Parsed Reader kwargs.
    """
    reader_kwargs = json.loads(value)

    if not isinstance(reader_kwargs, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")

    # Some tool like the checker may have additional parser options that
    # should not be overridden by reader_kwargs.
    parser_options = {
        "catalog",
        "model",
        "exp",
        "source",
        "regrid",
        "startdate",
        "enddate",
        "loglevel",
        "realization",
    }
    if extra_parser_options:
        parser_options.update(extra_parser_options)

    conflicts = parser_options.intersection(reader_kwargs)
    if conflicts:
        raise argparse.ArgumentTypeError("use dedicated CLI flags for: " + ", ".join(sorted(conflicts)))

    return reader_kwargs


def get_overwrite(output_config: dict, logger=None) -> bool:
    """
    Read the ``overwrite`` option of the ``output`` block of a configuration file.

    The option was previously called ``rebuild``: it is still accepted, with a deprecation warning,
    if ``overwrite`` is not set.

    Args:
        output_config (dict): The ``output`` block of the configuration.
        logger (logging.Logger, optional): Logger used for the deprecation warning.

    Returns:
        bool: Whether existing output files must be overwritten. Default is True.
    """
    if "overwrite" not in output_config and "rebuild" in output_config:
        if logger is not None:
            logger.warning("The 'output.rebuild' option is deprecated, use 'output.overwrite' instead")
        return output_config["rebuild"]
    return output_config.get("overwrite", True)
