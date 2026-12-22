#!/usr/bin/env python3
"""
Command-line interface for ensemble diagnostics.

Runs the ensemble diagnostics for a single model, from the output of each realization.
It reads the same collection configuration files as the diagnostics that produced that output,
and each block of their ``diagnostics`` section enables one product:

- ``timeseries``: EnsembleTimeseries
- ``biases``: EnsembleMaps of the annual climatology and, with ``seasons: true``
  in the params, of the seasonal climatology. With ``vertical: true`` (3D variables),
  EnsembleZonal of the zonal mean of the annual climatology instead
- ``seasonalcycles``: EnsembleProfiles of the seasonal cycles
- ``lat_lon_profiles``: EnsembleProfiles of the longterm and seasonal latitude profiles
- ``zonal``: EnsembleZonal of the zonal mean of the 3D annual climatologies
- ``seaice_2d_bias``: EnsembleMaps of the monthly sea ice climatologies of each hemisphere

The graphical settings of the ensemble products (e.g. ``vmin_ensemble``, ``cmap_std_ensemble``,
``plot_ensemble_members``) go in an ``ensemble_plot`` block of each diagnostic block, with the same
``default`` and per-key layout as ``plot_params``. They override ``plot_params``, which still sets the bias plots.

If no reference is configured, or the reference files cannot be found or
loaded, the reference is skipped and only the ensemble products are plotted.

CLI overrides (``--catalog``, ``--model``, ``--exp``, ``--source``,
``--outputdir``, ``--loglevel``) are applied to both configs.
"""

import argparse
import calendar
import glob
import os
import sys
from dataclasses import dataclass

import xarray as xr

from aqua.core.configurer import ConfigLocator
from aqua.core.exceptions import NoDataError
from aqua.core.lock import SafeFileLock
from aqua.core.logger import log_configure
from aqua.core.util import dump_yaml, format_realization, get_arg, load_yaml, to_list
from aqua.diagnostics import (
    EnsembleMaps,
    EnsembleProfiles,
    EnsembleTimeseries,
    EnsembleZonal,
    PlotEnsembleMaps,
    PlotEnsembleProfiles,
    PlotEnsembleTimeseries,
    PlotEnsembleZonal,
    reader_retrieve_and_merge,
)
from aqua.diagnostics.base import (
    SAVE_FORMAT,
    DiagnosticCLI,
    TitleBuilder,
    template_parse_arguments,
)
from aqua.diagnostics.ensemble import extract_realizations_list, generate_realizations_path_single_model
from aqua.diagnostics.ensemble.plot_ensemble_maps import SEASONS
from aqua.diagnostics.ensemble.plot_ensemble_seaice import PlotEnsembleSeaIce
from aqua.diagnostics.seaice.util import filter_region_list

# Default config filename: the configuration of the diagnostics whose outputs are read
DEFAULT_CONFIG = "config-atmosphere2d-temperature.yaml"
DEFAULT_DIAGNOSTIC_NAME = "atmosphere2d"
# Product names of the outputs: the same as the diagnostics use for the same product
TIMESERIES_PRODUCT = "timeseries"
MAPS_PRODUCT = "bias"
SEASONAL_PRODUCT = "seasonal_bias"
SEASONAL_CYCLE_PRODUCT = "seasonalcycles"
ZONAL_PRODUCT = "vertical_bias"
SEAICE_PRODUCT = "bias"
# The maps of the ensemble mean and standard deviation are climatologies: they are named as the climatologies of
# the members, while the bias of the ensemble mean keeps the product of the bias of a member
MAPS_CLIMATOLOGY = "annual_climatology"
SEASONAL_CLIMATOLOGY = "seasonal_climatology"
ZONAL_CLIMATOLOGY = "vertical_climatology"
SEAICE_CLIMATOLOGY = "climatology"
MIN_MEMBERS = 2  # A smaller ensemble has no spread

# Filename keys of the periods of the latitude profiles
PROFILE_PERIODS = {
    "longterm": {"freq": "longterm"},
    **{season: {"freq": "seasonal", "season": season.lower()} for season in SEASONS},
}


def parse_arguments(args):
    """Parse command-line arguments for the unified ensemble diagnostic CLI.

    Args:
        args (list): list of command-line arguments to parse.

    Returns:
        argparse.Namespace: parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=("Unified Ensemble diagnostic CLI. Runs EnsembleTimeseries and EnsembleMaps back-to-back, "),
        # formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser = template_parse_arguments(parser)

    return parser.parse_args(args)


def write_experiment_yaml(ensemble_dir, realization_list, loglevel="WARNING"):
    """Write the experiment.yaml of the ensemble folder from the one of the first member that has it.

    The dashboard reads the title and description of the ensemble from this file, as for a realization.

    Args:
        ensemble_dir (str): The ensemble folder, ``<outputdir>/<catalog>/<model>/<exp>/ensemble``.
        realization_list (list): The realizations of the ensemble.
        loglevel (str, optional): Logging level. Defaults to "WARNING".
    """
    logger = log_configure(log_level=loglevel, log_name="Ensemble CLI")
    exp_dir = os.path.dirname(ensemble_dir)
    for realization in realization_list:
        member_file = os.path.join(exp_dir, format_realization(realization), "experiment.yaml")
        if os.path.isfile(member_file):
            metadata = load_yaml(member_file, jinja=False)
            metadata["realization"] = "ensemble"
            outfile = os.path.join(ensemble_dir, "experiment.yaml")
            os.makedirs(ensemble_dir, exist_ok=True)
            # The collections may run in parallel and all write the same file
            with SafeFileLock(outfile + ".lock", loglevel=loglevel):
                dump_yaml(outfile=outfile, cfg=metadata)
            logger.info("Written %s from %s", outfile, member_file)
            return
    logger.warning("No experiment.yaml found in the realizations of %s: the ensemble has none", exp_dir)


def ensemble_plot_params(diag_config, key):
    """
    Plot settings of one variable, method or region of a diagnostic block.

    The ``ensemble_plot`` block, specific to the ensemble, overrides the ``plot_params`` of the diagnostic.
    In both, the ``default`` settings are overridden by the ones of the key.

    Args:
        diag_config (dict): A block of the ``diagnostics`` section of the configuration.
        key (str): Variable, method or region.

    Returns:
        dict: The merged settings.
    """
    params = {}
    for block in ("plot_params", "ensemble_plot"):
        settings = diag_config.get(block) or {}
        params.update(settings.get("default") or {})
        params.update(settings.get(key) or {})
    return params


def cell_area(filenames):
    """
    Grid cell areas saved with a climatology, to weight the bias statistics as the biases diagnostic does.
    The Reader keeps only the variable, so the areas are read from the file itself.

    Args:
        filenames (list[str]): Climatology files (the first existing one is used).

    Returns:
        xarray.DataArray | None: The ``cell_area`` of the file, or None if there is none.
    """
    for filename in filenames or []:
        if os.path.exists(filename):
            with xr.open_dataset(filename) as data:
                return data["cell_area"].load() if "cell_area" in data else None
    return None


def long_name(data, variable):
    """Long name of a variable of a Dataset or of a DataArray, for the titles. Defaults to the variable name."""
    if isinstance(data, xr.Dataset):
        data = data[variable]
    return data.attrs.get("long_name", variable)


def with_global(regions):
    """The regions of a block, after ``global``: the diagnostics always write the global output too."""
    return list(dict.fromkeys(["global", *(regions or [])]))


def _squeeze(data):
    """Squeeze a DataArray/Dataset, passing None through unchanged."""
    return data.squeeze() if data is not None else None


def load_reference(cli, filenames, variable, region, fix, label, select_variable=True):
    """
    Load a reference dataset, returning None if it is not available.

    Args:
        cli (DiagnosticCLI): CLI object, used for logging and loglevel.
        filenames (list[str]): Candidate reference file paths.
        variable (str): Variable to load.
        region (str): Region to select (may be None).
        fix (bool): Fixer flag for the reference.
        label (str): Short description used in log messages.
        select_variable (bool): If True, return the variable's DataArray instead of the Dataset.

    Returns:
        xarray.DataArray | xarray.Dataset | None: The reference data, or None if unavailable.
    """
    existing = [f for f in (filenames or []) if os.path.exists(f)]
    if not existing:
        cli.logger.warning(
            "Reference %s not available for variable '%s', region '%s' (no file found among %s). Skipping reference.",
            label,
            variable,
            region,
            filenames,
        )
        return None

    try:
        data = reader_retrieve_and_merge(
            filenames=existing,
            variable=variable,
            region=region,
            realizations="1",  # TODO
            fix=fix,
            loglevel=cli.loglevel,
        )
    except Exception as e:
        cli.logger.warning(
            "Failed to load reference %s for variable '%s', region '%s': %s. Skipping reference.",
            label,
            variable,
            region,
            e,
        )
        return None

    if data is None:
        cli.logger.warning(
            "Reference %s could not be loaded for variable '%s', region '%s'. Skipping reference.",
            label,
            variable,
            region,
        )
        return None

    if select_variable and isinstance(data, xr.Dataset) and variable in data:
        data = data[variable]
    if "ensemble" in data.dims:
        data = data.squeeze("ensemble", drop=True)

    return data


@dataclass
class EnsembleContext:
    """Everything the products of one ensemble have in common."""

    cli: DiagnosticCLI
    catalog: str
    model: str
    exp: str
    source: str
    fixer: bool
    fixer_ref: bool
    realization_list: list
    ref_args: dict
    save_format: list
    dpi: int

    @property
    def names(self):
        """Dataset names, as expected by the ensemble classes."""
        return {"catalog_list": self.catalog, "model_list": self.model, "exp_list": self.exp, "source_list": self.source}

    def paths(self, diagnostic_name, diagnostic_product, variable, extra_keys, ref_args=None):
        """Return the file of each realization, or the candidate files of the reference if `ref_args` is given."""
        return generate_realizations_path_single_model(
            catalog=self.catalog,
            model=self.model,
            exp=self.exp,
            realization_list=self.realization_list,
            diagnostic_name=diagnostic_name,
            diagnostic_product=diagnostic_product,
            variable=variable,
            file_dir=self.cli.outputdir,
            extra_keys=extra_keys,
            file_format=".nc",
            loglevel=self.cli.loglevel,
            **(ref_args or {}),
        )

    def load(self, filenames, variable):
        """
        Merge the available members of one variable.

        Args:
            filenames (list[str]): File of each realization. Glob patterns are accepted.
            variable (str): Variable to load.

        Returns:
            xarray.Dataset | None: The merged members, None if less than MIN_MEMBERS are available.
        """
        found = {r: sorted(glob.glob(f)) for r, f in zip(self.realization_list, filenames)}
        available = {r: files[0] for r, files in found.items() if files}

        missing = [r for r in self.realization_list if r not in available]
        if missing:
            self.cli.logger.warning("No file for variable '%s' in realizations %s: %s", variable, missing, filenames)
        if len(available) < MIN_MEMBERS:
            self.cli.logger.warning("Less than %d members available for variable '%s'. Skipping it!", MIN_MEMBERS, variable)
            return None

        return reader_retrieve_and_merge(
            filenames=list(available.values()),
            variable=variable,
            realizations=list(available),
            fix=self.fixer,
            loglevel=self.cli.loglevel,
        )

    def reference(self, diagnostic_name, diagnostic_product, variable, extra_keys, label, ref_args=None):
        """Load a reference as a DataArray, returning None if there is no reference or it is not available."""
        ref_args = ref_args or self.ref_args
        if not ref_args:
            return None
        filenames = self.paths(diagnostic_name, diagnostic_product, variable, extra_keys, ref_args)
        return load_reference(self.cli, filenames, variable, None, self.fixer_ref, label=label)

    def region_name(self, region):
        """
        Long name of a region of the regions file, as the tools write it in titles and filenames.

        Args:
            region (str | None): Key of the region in the regions file (e.g. ``nh``).

        Returns:
            str | None: The long name of the region (e.g. ``North Midlatitudes``). None and ``global`` are returned unchanged.
        """
        if region in (None, "global"):
            return region
        return self.regions[region].get("longname", region)

    @property
    def regions(self):
        """Definitions of the regions file."""
        if not hasattr(self, "_regions"):
            self._regions = load_yaml(os.path.join(ConfigLocator().configdir, "definitions", "regions.yaml"))["regions"]
        return self._regions

    def ref_names(self, ref_args=None, with_catalog=True):
        """Reference names for the plot classes. The bias maps of the diagnostics name it without its catalog."""
        ref_args = ref_args or self.ref_args or {}
        return {
            "ref_catalog": ref_args.get("catalog_ref") if with_catalog else None,
            "ref_model": ref_args.get("model_ref"),
            "ref_exp": ref_args.get("exp_ref"),
        }


def run_seasonal_maps(ctx, diag_config, variable):
    """
    Compute and plot the ensemble statistics of the seasonal climatology of one variable.

    Args:
        ctx (EnsembleContext): The ensemble to process.
        diag_config (dict): The ``biases`` block of the configuration.
        variable (str): Variable to process.
    """
    cli = ctx.cli
    diagnostic_name = diag_config.get("diagnostic_name", "biases")
    path_args = (diagnostic_name, "seasonal_climatology", variable, {"variable": variable})

    dataset = ctx.load(ctx.paths(*path_args), variable)
    if dataset is None:
        cli.logger.warning("Unable to load the seasonal climatology for variable '%s'. Skipping it!", variable)
        return

    ens_seasonal = EnsembleMaps(
        var=variable,
        dataset=dataset,
        diagnostic_name=diagnostic_name,
        diagnostic_product=SEASONAL_CLIMATOLOGY,
        outputdir=cli.outputdir,
        loglevel=cli.loglevel,
        **ctx.names,
    )
    ens_seasonal.run()

    dataset_ref = ctx.reference(*path_args, label="seasonal map")

    ens_plot = PlotEnsembleMaps(
        diagnostic_name=diagnostic_name,
        diagnostic_product=SEASONAL_PRODUCT,
        climatology_product=SEASONAL_CLIMATOLOGY,
        outputdir=cli.outputdir,
        loglevel=cli.loglevel,
        **ctx.names,
        **(ctx.ref_names(with_catalog=False) if dataset_ref is not None else {}),
    )

    plot_params = ensemble_plot_params(diag_config, variable)
    common = {
        "var": variable,
        "save_format": ctx.save_format,
        "dpi": ctx.dpi,
        "proj": plot_params.get("projection", "robinson"),
        "proj_params": plot_params.get("projection_params", {}),
        "cbar_label": plot_params.get("cbar_label"),
        "cmap": plot_params.get("cmap"),
    }

    ens_plot.plot_seasonal(
        dataset=ens_seasonal.dataset_mean,
        vmin=plot_params.get("vmin_ensemble"),
        vmax=plot_params.get("vmax_ensemble"),
        data_name="ensemble_mean",
        title=TitleBuilder(
            diagnostic="Seasonal ensemble mean",
            variable=long_name(ens_seasonal.dataset_mean, variable),
            model=ctx.model,
            exp=ctx.exp,
        ).generate(),
        **common,
    )
    ens_plot.plot_seasonal(
        dataset=ens_seasonal.dataset_std,
        vmin=plot_params.get("vmin_std_ensemble"),
        vmax=plot_params.get("vmax_std_ensemble"),
        data_name="ensemble_std",
        title=TitleBuilder(
            diagnostic="Seasonal ensemble STD",
            variable=long_name(ens_seasonal.dataset_mean, variable),
            model=ctx.model,
            exp=ctx.exp,
        ).generate(),
        **common,
    )
    if dataset_ref is not None:
        # The bias takes the colormap of the diagnostic, not the one of ensemble_plot
        bias_cmap = ensemble_plot_params({"plot_params": diag_config.get("plot_params")}, variable).get("cmap")
        ens_plot.plot_seasonal(
            dataset=ens_seasonal.dataset_mean,
            ref_dataset=dataset_ref,
            vmin=plot_params.get("vmin"),
            vmax=plot_params.get("vmax"),
            data_name="ensemble_bias_mean",
            # Title of the seasonal bias of a member, for the ensemble mean
            title=TitleBuilder(
                diagnostic="Seasonal difference",
                variable=long_name(ens_seasonal.dataset_mean, variable),
                model=ctx.model,
                exp=ctx.exp,
                realizations="ensemble mean",
                ref_model=ctx.ref_names()["ref_model"],
                ref_exp=ctx.ref_names()["ref_exp"],
                timeseason="climatology",
            ).generate(max_chars=90, split_on=["for"]),
            **{**common, "cmap": bias_cmap},
        )

    cli.logger.info("Seasonal ensemble maps finished for variable '%s'.", variable)


def run_seasonal_cycles(ctx, diag_config):
    """
    Compute and plot the ensemble statistics of the seasonal cycles.

    Args:
        ctx (EnsembleContext): The ensemble to process.
        diag_config (dict): The ``seasonalcycles`` block of the configuration.
    """
    cli = ctx.cli
    diagnostic_name = diag_config.get("diagnostic_name", "seasonalcycles")

    for variable in diag_config.get("variables") or []:
        regions = with_global(diag_config.get("params", {}).get(variable, {}).get("regions"))
        for region in map(ctx.region_name, regions):
            cli.logger.info("Ensemble seasonal cycle for variable: %s, region: %s", variable, region)
            path_args = (
                diagnostic_name,
                "seasonalcycles",
                variable,
                {"variable": variable, "freq": "monthly", "region": region},
            )

            dataset = ctx.load(ctx.paths(*path_args), variable)
            if dataset is None:
                continue

            ens = EnsembleProfiles(
                var=variable,
                dataset=dataset,
                diagnostic_name=diagnostic_name,
                diagnostic_product=SEASONAL_CYCLE_PRODUCT,
                region=region,
                outputdir=cli.outputdir,
                loglevel=cli.loglevel,
                **ctx.names,
            )
            ens.run()

            ref = ctx.reference(*path_args, label="seasonal cycle")
            plot = PlotEnsembleProfiles(
                diagnostic_name=diagnostic_name,
                diagnostic_product=SEASONAL_CYCLE_PRODUCT,
                # The diagnostic names the global seasonal cycle without region
                region=None if region == "global" else region,
                outputdir=cli.outputdir,
                loglevel=cli.loglevel,
                **ctx.names,
                **(ctx.ref_names() if ref is not None else {}),
            )
            plot.plot(
                var=variable,
                mean=ens.dataset_mean,
                std=ens.dataset_std,
                members=dataset[variable],
                ref=ref,
                coord="month",
                title=TitleBuilder(
                    diagnostic="Seasonal cycle",
                    variable=long_name(dataset, variable),
                    regions=region,
                    model=ctx.model,
                    exp=ctx.exp,
                    realizations="ensemble",
                ).generate(),
                save_format=ctx.save_format,
                dpi=ctx.dpi,
            )

    cli.logger.info("Ensemble seasonal cycles completed!")


def run_lat_lon_profiles(ctx, diag_config):
    """
    Compute and plot the ensemble statistics of the longterm and seasonal latitude profiles.

    Args:
        ctx (EnsembleContext): The ensemble to process.
        diag_config (dict): The ``lat_lon_profiles`` block of the configuration.
    """
    cli = ctx.cli
    diagnostic_name = diag_config.get("diagnostic_name", "lat_lon_profiles")
    product = f"{diag_config.get('mean_type', 'zonal')}_profile"

    for entry in diag_config.get("variables") or []:
        variable = entry["name"]
        for region in map(ctx.region_name, entry.get("regions") or [None]):
            cli.logger.info("Ensemble %s for variable: %s, region: %s", product, variable, region)

            members = {}
            refs = {}
            for period, keys in PROFILE_PERIODS.items():
                extra_keys = {**keys, "variable": variable}
                if region is not None:
                    extra_keys["region"] = region
                path_args = (diagnostic_name, product, variable, extra_keys)
                members[period] = ctx.load(ctx.paths(*path_args), variable)
                refs[period] = ctx.reference(*path_args, label=f"{period} profile")

            members = {period: data for period, data in members.items() if data is not None}
            if set(members) != set(PROFILE_PERIODS):
                cli.logger.warning("Incomplete profiles for variable '%s', region '%s'. Skipping them!", variable, region)
                continue

            # The longterm and seasonal statistics are handled together along the period dimension
            dataset = xr.concat(
                [data.drop_vars("season", errors="ignore") for data in members.values()],
                dim=xr.DataArray(list(members), dims="period", name="period"),
            )

            ens = EnsembleProfiles(
                var=variable,
                dataset=dataset,
                diagnostic_name=diagnostic_name,
                diagnostic_product=product,
                region=region,
                outputdir=cli.outputdir,
                loglevel=cli.loglevel,
                **ctx.names,
            )
            ens.run()

            has_ref = any(ref is not None for ref in refs.values())

            def profile_plot(diagnostic_product, region=region, has_ref=has_ref):
                """Plot class of the latitude profiles, for one product."""
                return PlotEnsembleProfiles(
                    diagnostic_name=diagnostic_name,
                    diagnostic_product=diagnostic_product,
                    region=region,
                    # The diagnostic names the profiles without reference: it is only in the legend
                    ref_label=ctx.ref_names()["ref_model"] if has_ref else None,
                    outputdir=cli.outputdir,
                    loglevel=cli.loglevel,
                    **ctx.names,
                )

            common = {
                "var": variable,
                "mean": ens.dataset_mean,
                "std": ens.dataset_std,
                "members": dataset[variable],
                "save_format": ctx.save_format,
                "dpi": ctx.dpi,
            }
            longterm = {key: common[key].sel(period="longterm") for key in ("mean", "std", "members")}
            profile_plot(product).plot(
                **{**common, **longterm},
                ref=refs["longterm"],
                title=TitleBuilder(
                    diagnostic="Zonal profile",
                    variable=long_name(dataset, variable),
                    regions=region,
                    model=ctx.model,
                    exp=ctx.exp,
                    realizations="ensemble",
                ).generate(),
            )
            profile_plot(f"seasonal_{product}").plot(
                **common,
                ref=refs,
                panels={season: {"period": season} for season in SEASONS},
                figure_size=(12, 8),
                title=TitleBuilder(
                    diagnostic="Seasonal zonal profile",
                    variable=long_name(dataset, variable),
                    regions=region,
                    model=ctx.model,
                    exp=ctx.exp,
                    realizations="ensemble",
                ).generate(),
            )

    cli.logger.info("Ensemble latitude profiles completed!")


def run_zonal(ctx, diag_config):
    """
    Compute and plot the ensemble statistics of the zonal mean of the 3D annual climatologies.

    Args:
        ctx (EnsembleContext): The ensemble to process.
        diag_config (dict): The ``zonal`` block of the configuration, or the ``biases`` one of 3D variables.
    """
    cli = ctx.cli
    diagnostic_name = diag_config.get("diagnostic_name", "zonal")

    for variable in diag_config.get("variables") or []:
        cli.logger.info("Ensemble zonal mean for variable: %s", variable)
        plot_params = ensemble_plot_params(diag_config, variable)
        path_args = (diagnostic_name, "annual_climatology", variable, {"variable": variable})

        dataset = ctx.load(ctx.paths(*path_args), variable)
        if dataset is None:
            continue

        ens = EnsembleZonal(
            var=variable,
            dataset=dataset[[variable]].mean("lon"),
            diagnostic_name=diagnostic_name,
            diagnostic_product=ZONAL_CLIMATOLOGY,
            outputdir=cli.outputdir,
            loglevel=cli.loglevel,
            **ctx.names,
        )
        ens.run()

        ref = ctx.reference(*path_args, label="zonal mean")
        plot = PlotEnsembleZonal(
            diagnostic_name=diagnostic_name,
            diagnostic_product=ZONAL_PRODUCT,
            climatology_product=ZONAL_CLIMATOLOGY,
            outputdir=cli.outputdir,
            loglevel=cli.loglevel,
            **ctx.names,
            **(ctx.ref_names(with_catalog=False) if ref is not None else {}),
        )
        common = {
            "var": variable,
            "save_format": ctx.save_format,
            "dpi": ctx.dpi,
            "ylim": tuple(plot_params.get("ylim", (100000, 100))),
            "ylabel": plot_params.get("ylabel", "Pressure Level (Pa)"),
        }
        plot.plot(
            dataset=ens.dataset_mean.compute(),
            data_name="ensemble_mean",
            title=TitleBuilder(
                diagnostic="Ensemble mean zonal mean",
                variable=long_name(ens.dataset_mean, variable),
                model=ctx.model,
                exp=ctx.exp,
            ).generate(),
            description=f"Ensemble zonal mean of {variable}",
            cmap=plot_params.get("cmap", "RdBu_r"),
            **common,
        )
        plot.plot(
            dataset=ens.dataset_std.compute(),
            data_name="ensemble_std",
            title=TitleBuilder(
                diagnostic="Ensemble STD zonal mean",
                variable=long_name(ens.dataset_mean, variable),
                model=ctx.model,
                exp=ctx.exp,
            ).generate(),
            description=f"Ensemble zonal STD of {variable}",
            cmap=plot_params.get("cmap_std", "viridis"),
            **common,
        )

        if ref is not None:
            # As the vertical bias of a member: log pressure axis, ensemble mean contours, and the plot_params
            # of the diagnostic only (the ensemble_plot block sets the plots of the ensemble mean and STD)
            bias_params = {**(diag_config.get("plot_params") or {}).get("default", {})}
            bias_params.update((diag_config.get("plot_params") or {}).get(variable) or {})
            plot.plot_bias(
                var=variable,
                dataset=ens.dataset_mean.compute(),
                ref_dataset=ref.mean("lon").compute(),
                title=TitleBuilder(
                    diagnostic="Vertical difference",
                    variable=long_name(ens.dataset_mean, variable),
                    model=ctx.model,
                    exp=ctx.exp,
                    realizations="ensemble mean",
                    comparison="\nrelative to",
                    ref_model=ctx.ref_args["model_ref"],
                    ref_exp=ctx.ref_args["exp_ref"],
                    timeseason="climatology",
                ).generate(),
                description=f"Vertical difference of the ensemble mean of {variable} against the reference",
                vmin=bias_params.get("vmin_v"),
                vmax=bias_params.get("vmax_v"),
                cmap=bias_params.get("cmap", "RdBu_r"),
                save_format=ctx.save_format,
                dpi=ctx.dpi,
            )

    cli.logger.info("Ensemble zonal means completed!")


def seaice_reference(ctx, diag_config, method, region):
    """
    Reference of one method and region among the ``references`` of a ``seaice_2d_bias`` block.

    As in the sea ice diagnostic, a reference is used for its ``use_for_method`` (all methods if not set)
    and for the regions of its ``domain`` (``nh`` or ``sh``).

    Args:
        ctx (EnsembleContext): The ensemble to process.
        diag_config (dict): The ``seaice_2d_bias`` block of the configuration.
        method (str): Sea ice method (e.g. ``fraction``).
        region (str): Region (e.g. ``arctic``).

    Returns:
        dict | None: The reference, None if there is none for the method and region.
    """
    for reference in diag_config.get("references") or []:
        if reference.get("use_for_method") not in (None, method):
            continue
        regions = filter_region_list({"regions": ctx.regions}, [region], reference.get("domain"), ctx.cli.logger)
        if region in to_list(regions):
            return reference
    ctx.cli.logger.warning("No reference for sea ice method '%s' in region '%s'.", method, region)
    return None


def plot_seaice_bias(ctx, diag_config, saver, method, region, members, mean, ref, ref_config):
    """
    Plot the bias of the sea ice ensemble mean with the figure of the sea ice diagnostic: reference, ensemble mean
    and their difference for each month, in its projection and colour scales.

    Args:
        ctx (EnsembleContext): The ensemble to process.
        diag_config (dict): The ``seaice_2d_bias`` block of the configuration.
        saver (PlotEnsembleMaps): Plot class that names and saves the figure as the ensemble does.
        method (str): Sea ice method (``fraction`` or ``thickness``).
        region (str): Key of the region (``arctic`` or ``antarctic``).
        members (xarray.DataArray): Data of the members, for the long name and units.
        mean (xarray.DataArray | xarray.Dataset): Ensemble mean.
        ref (xarray.DataArray): Reference.
        ref_config (dict): Reference entry of the configuration.
    """
    if isinstance(mean, xr.Dataset):
        mean = mean[method]
    longname = ctx.region_name(region)
    # The figure takes its titles from the AQUA attributes, as for a member. The panel of a member is titled
    # "<model> <exp>": "<model> ensemble mean" keeps the same length, so the titles of the panels do not overlap
    mean = mean.assign_attrs(
        {
            **members.attrs,
            "AQUA_catalog": ctx.catalog,
            "AQUA_model": ctx.model,
            "AQUA_exp": "ensemble mean",
            "AQUA_region": longname,
        }
    )
    ref = ref.assign_attrs({"AQUA_model": ref_config["model"], "AQUA_exp": ref_config["exp"], "AQUA_region": longname})
    projections = diag_config.get("projections") or {}
    projkw = projections.get("orthographic") or {"projname": "orthographic", "projpars": {}}

    PlotEnsembleSeaIce(
        saver=saver,
        ref=ref,
        models=mean,
        regions_to_plot=[longname],
        outputdir=ctx.cli.outputdir,
        dpi=ctx.dpi,
        loglevel=ctx.cli.loglevel,
    ).plot_2d_seaice(
        plot_type="bias",
        months=diag_config.get("months") or [3, 9],
        method=method,
        projkw=projkw,
        plot_ref_contour=method == "fraction",
        save_format=ctx.save_format,
    )


def run_seaice_maps(ctx, diag_config):
    """
    Compute and plot the ensemble statistics of the monthly sea ice climatologies of each hemisphere.

    Args:
        ctx (EnsembleContext): The ensemble to process.
        diag_config (dict): The ``seaice_2d_bias`` block of the configuration.
    """
    cli = ctx.cli
    diagnostic_name = diag_config.get("diagnostic_name", "seaice")
    regions = diag_config.get("regions") or ["arctic", "antarctic"]
    months = diag_config.get("months") or [3, 9]
    month_names = [calendar.month_name[month] for month in months]

    for method in diag_config.get("methods") or []:
        method_params = ensemble_plot_params(diag_config, method)
        # The members were produced from their own source: match it instead of assuming the CLI one
        filenames = ctx.paths(diagnostic_name, "bias", method, {"method": method, "source": "*", "regions": "_".join(regions)})

        for region in regions:
            variable = f"sea_ice_{method}_{region}"
            cli.logger.info("Ensemble sea ice maps for %s", variable)

            dataset = ctx.load(filenames, variable)
            if dataset is None:
                continue
            # The diagnostic names its outputs after the method and the region (e.g. fraction.arctic)
            dataset = dataset.rename({variable: method})

            ens = EnsembleMaps(
                var=method,
                dataset=dataset,
                diagnostic_name=diagnostic_name,
                diagnostic_product=SEAICE_CLIMATOLOGY,
                region=region,
                outputdir=cli.outputdir,
                loglevel=cli.loglevel,
                **ctx.names,
            )
            ens.run()

            ref_config = seaice_reference(ctx, diag_config, method, region)
            ref = None
            ref_args = None
            if ref_config:
                ref_args = {
                    "catalog_ref": ref_config["catalog"],
                    "model_ref": ref_config["model"],
                    "exp_ref": ref_config["exp"],
                    "realization_ref": "r1",  # TODO
                }
                ref = ctx.reference(
                    diagnostic_name,
                    "bias",
                    variable,
                    {"method": method, "source": ref_config["source"], "regions": region},
                    label="sea ice map",
                    ref_args=ref_args,
                )

            plot = PlotEnsembleMaps(
                diagnostic_name=diagnostic_name,
                diagnostic_product=SEAICE_PRODUCT,
                climatology_product=SEAICE_CLIMATOLOGY,
                # Same metadata as the diagnostic: method=fraction, region=Arctic
                region=ctx.region_name(region),
                var_key="method",
                outputdir=cli.outputdir,
                loglevel=cli.loglevel,
                **ctx.names,
                **(ctx.ref_names(ref_args, with_catalog=False) if ref is not None else {}),
            )
            region_params = ensemble_plot_params(diag_config, region)
            common = {
                "var": method,
                "save_format": ctx.save_format,
                "dpi": ctx.dpi,
                "proj": region_params.get("projection", "orthographic"),
                "proj_params": region_params.get("projection_params", {}),
                "extent": region_params.get("extent"),
                "cyclic_lon": True,
                "dim": "month",
                "panels": months,
                "titles": month_names,
                "figsize": (10, 5),
                "cbar_label": method_params.get("cbar_label"),
            }

            plot.plot_seasonal(
                dataset=ens.dataset_mean,
                vmin=method_params.get("vmin_ensemble"),
                vmax=method_params.get("vmax_ensemble"),
                cmap=method_params.get("cmap_ensemble"),
                data_name="ensemble_mean",
                title=TitleBuilder(
                    diagnostic="Ensemble mean",
                    variable=f"sea ice {method}",
                    regions=ctx.region_name(region),
                    model=ctx.model,
                    exp=ctx.exp,
                ).generate(),
                **common,
            )
            plot.plot_seasonal(
                dataset=ens.dataset_std,
                vmin=0,
                vmax=method_params.get("vmax_std_ensemble"),
                cmap=method_params.get("cmap_std_ensemble"),
                data_name="ensemble_std",
                title=TitleBuilder(
                    diagnostic="Ensemble STD",
                    variable=f"sea ice {method}",
                    regions=ctx.region_name(region),
                    model=ctx.model,
                    exp=ctx.exp,
                ).generate(),
                **common,
            )
            if ref is not None:
                plot_seaice_bias(ctx, diag_config, plot, method, region, dataset[method], ens.dataset_mean, ref, ref_config)

    cli.logger.info("Ensemble sea ice maps completed!")


def main(argv=None):
    """
    Main function for running multiple Ensemble classes

    Args:
        argv(list, optional): command-line arguments. Defaults to sys.argv[1:].
    """

    args = parse_arguments(argv if argv is not None else sys.argv[1:])

    # Initialize and prepare CLI
    cli = DiagnosticCLI(args, diagnostic_name=DEFAULT_DIAGNOSTIC_NAME, default_config=DEFAULT_CONFIG)

    # Preparing Dask cluster
    cli.prepare()
    cli.open_dask_cluster()

    # Dataset for single model
    datasets = cli.config_dict.get("datasets")
    first = datasets[0]
    catalog = get_arg(args, "catalog", first["catalog"])
    model = get_arg(args, "model", first["model"])
    exp = get_arg(args, "exp", first["exp"])
    source = get_arg(args, "source", first["source"])
    get_arg(args, "regrid", first.get("regrid"))
    fixer = get_arg(args, "fix", first.get("fix"))

    cli.logger.debug(f"Ensemble single model catalog: {catalog}, model: {model}, exp: {exp}, and source {source}")

    # Single reference (optional)
    catalog_ref = model_ref = exp_ref = source_ref = fixer_ref = None
    references = cli.config_dict.get("references") or []
    if references:
        first_ref = references[0]
        catalog_ref = first_ref.get("catalog")
        model_ref = first_ref.get("model")
        exp_ref = first_ref.get("exp")
        source_ref = first_ref.get("source")
        fixer_ref = first_ref.get("fix")

    has_ref = all(x is not None for x in (catalog_ref, model_ref, exp_ref, source_ref))
    if has_ref:
        cli.logger.debug(f"Reference catalog: {catalog_ref}, model: {model_ref}, exp: {exp_ref} and source: {source_ref}")
    else:
        cli.logger.warning("No complete reference configured. Reference data will be skipped.")

    # Output parameters
    # outputdir = cli.outputdir #config_dict.get("output", {}).get("outputdir", "./")
    # config_dict.get("output", {}).get("overwrite", True)
    # cli.config_dict.get("output", {}).get("save_netcdf", True)
    save_format = cli.config_dict.get("output", {}).get("save_format", SAVE_FORMAT)
    dpi = cli.config_dict.get("output", {}).get("dpi", 300)

    ctx = EnsembleContext(
        cli=cli,
        catalog=catalog,
        model=model,
        exp=exp,
        source=source,
        fixer=fixer,
        fixer_ref=fixer_ref,
        realization_list=extract_realizations_list(catalog=catalog, model=model, exp=exp, source=source),
        ref_args={"catalog_ref": catalog_ref, "model_ref": model_ref, "exp_ref": exp_ref, "realization_ref": "r1"}  # TODO
        if has_ref
        else None,
        save_format=save_format,
        dpi=dpi,
    )
    write_experiment_yaml(os.path.dirname(cli.outputdir), ctx.realization_list, loglevel=cli.loglevel)

    # Time series ensemble
    ts_diag_config = cli.config_dict["diagnostics"].get("timeseries", {})

    if "timeseries" in cli.config_dict["diagnostics"]:
        if cli.config_dict["diagnostics"]["timeseries"]["run"]:
            cli.logger.info("Running CLI for EnsembleTimeseries diagnostic for a single model")

            params = ts_diag_config.get("params", {}).get("default", {})
            monthly = params.get("monthly")
            annual = params.get("annual")
            ensemble_plot = ensemble_plot_params(ts_diag_config, "default")
            plot_ensemble_members = ensemble_plot.get("plot_ensemble_members", True)

            # TODO: discuss the length of the time interval for timeseries plots
            # startdate = params.get("startdate")
            # enddate = params.get("enddate")
            # cli.logger.info(f"Timeseries startdate {startdate} enddate {enddate}")
            # if startdate is None:
            #    startdate = get_arg(args, "startdate", first.get("startdate") or None)
            # if enddate is None:
            #    enddate = get_arg(args, "enddate", first.get("enddate") or None)

            variables = ts_diag_config.get("variables") or []

            # Variables in Timeseries config
            for variable in variables:
                var_params = ts_diag_config.get("params", {}).get(variable, {})
                regions = with_global(var_params.get("regions"))
                for region in map(ctx.region_name, regions):
                    cli.logger.info("Ensemble Timeseries for variable: %s, region: %s", variable, region)

                    # Dictionary to contain all the inputs for the Ensemble Timeseries class
                    timeseries_dict = {}
                    mon_realization_list = None
                    ann_realization_list = None

                    # Monthly dataset
                    if monthly:
                        extra_dict = {"variable": variable, "freq": "monthly", "region": region}
                        mon_realization_list = extract_realizations_list(catalog=catalog, model=model, exp=exp, source=source)
                        cli.logger.info(f"realization list: {mon_realization_list}")
                        mon_filenames = generate_realizations_path_single_model(
                            catalog=catalog,
                            model=model,
                            exp=exp,
                            realization_list=mon_realization_list,
                            diagnostic_name=ts_diag_config.get("diagnostic_name", "timeseries"),
                            diagnostic_product="timeseries",
                            variable=variable,
                            file_dir=cli.outputdir,
                            extra_keys=extra_dict,
                            file_format=".nc",
                            loglevel=cli.loglevel,
                        )

                        cli.logger.debug(f"Files for monthly ensemble timeseries {mon_filenames}")

                        # Loading and merging monthly Timeseries datasets
                        dataset_mon = reader_retrieve_and_merge(
                            filenames=mon_filenames,
                            variable=variable,
                            realizations=mon_realization_list,
                            region=region,
                            fix=fixer,
                            loglevel=cli.loglevel,
                        )
                        if dataset_mon is None:
                            cli.logger.warning(
                                "Skipping monthly timeseries for variable '%s', region '%s'.",
                                variable,
                                region,
                            )
                            continue

                        if dataset_mon:
                            timeseries_dict["monthly_data"] = dataset_mon

                    # Annual dataset
                    if annual:
                        extra_dict = {"variable": variable, "freq": "annual", "region": region}
                        ann_realization_list = extract_realizations_list(catalog=catalog, model=model, exp=exp, source=source)
                        cli.logger.info(f"realization list: {ann_realization_list}")
                        ann_filenames = generate_realizations_path_single_model(
                            catalog=catalog,
                            model=model,
                            exp=exp,
                            realization_list=ann_realization_list,
                            diagnostic_name=ts_diag_config.get("diagnostic_name", "timeseries"),
                            diagnostic_product="timeseries",
                            variable=variable,
                            file_dir=cli.outputdir,
                            extra_keys=extra_dict,
                            file_format=".nc",
                            loglevel=cli.loglevel,
                        )

                        cli.logger.debug(f"Files for annual ensemble timeseries {ann_filenames}")

                        # Loading and merging annual Timeseries datasets
                        dataset_ann = reader_retrieve_and_merge(
                            filenames=ann_filenames,
                            variable=variable,
                            realizations=ann_realization_list,
                            region=region,
                            fix=fixer,
                            loglevel=cli.loglevel,
                        )
                        if dataset_ann is None:
                            cli.logger.warning(
                                "Skipping annual timeseries for variable '%s', region '%s'.",
                                variable,
                                region,
                            )
                            continue

                        if dataset_ann:
                            timeseries_dict["annual_data"] = dataset_ann

                    # Instantiate the ensemble timeseries class
                    ts = EnsembleTimeseries(
                        **timeseries_dict,
                        var=variable,
                        diagnostic_name=ts_diag_config.get("diagnostic_name", "timeseries"),
                        diagnostic_product=TIMESERIES_PRODUCT,
                        # The diagnostic names the global time series without region
                        region=None if region == "global" else region,
                        catalog_list=catalog,
                        model_list=model,
                        exp_list=exp,
                        source_list=source,
                        outputdir=cli.outputdir,
                        loglevel=cli.loglevel,
                    )
                    # Compute statistics and save the results as netcdf
                    ts.run()

                    has_data = any(
                        getattr(ts, attr, None) is not None
                        for attr in (
                            "monthly_data",
                            "monthly_data_mean",
                            "monthly_data_std",
                            "annual_data",
                            "annual_data_mean",
                            "annual_data_std",
                        )
                    )
                    if not has_data:
                        cli.logger.warning(
                            "No timeseries output for variable '%s'. Skipping plot.",
                            variable,
                        )
                        continue

                    # Reference timeseries (optional)
                    dataset_mon_ref = None
                    dataset_ann_ref = None

                    if has_ref:
                        ts_realization_list = mon_realization_list or ann_realization_list

                        # Monthly reference timeseries
                        if monthly:
                            extra_dict = {"variable": variable, "freq": "monthly", "region": region}
                            mon_ref_filenames = generate_realizations_path_single_model(
                                catalog=catalog,
                                model=model,
                                exp=exp,
                                catalog_ref=catalog_ref,
                                model_ref=model_ref,
                                exp_ref=exp_ref,
                                realization_list=ts_realization_list,
                                realization_ref="r1",  # TODO
                                diagnostic_name=ts_diag_config.get("diagnostic_name", "timeseries"),
                                diagnostic_product="timeseries",
                                variable=variable,
                                file_dir=cli.outputdir,
                                extra_keys=extra_dict,
                                file_format=".nc",
                                loglevel=cli.loglevel,
                            )
                            cli.logger.info(f"Reference monthly timeseries file: {mon_ref_filenames}")
                            dataset_mon_ref = load_reference(
                                cli, mon_ref_filenames, variable, region, fixer_ref, label="monthly timeseries"
                            )

                        # Annual reference timeseries
                        if annual:
                            extra_dict = {"variable": variable, "freq": "annual", "region": region}
                            ann_ref_filenames = generate_realizations_path_single_model(
                                catalog=catalog,
                                model=model,
                                exp=exp,
                                catalog_ref=catalog_ref,
                                model_ref=model_ref,
                                exp_ref=exp_ref,
                                realization_list=ts_realization_list,
                                realization_ref="r1",  # TODO
                                diagnostic_name=ts_diag_config.get("diagnostic_name", "timeseries"),
                                diagnostic_product="timeseries",
                                variable=variable,
                                file_dir=cli.outputdir,
                                extra_keys=extra_dict,
                                file_format=".nc",
                                loglevel=cli.loglevel,
                            )
                            cli.logger.info(f"Reference annual timeseries file: {ann_ref_filenames}")
                            dataset_ann_ref = load_reference(
                                cli, ann_ref_filenames, variable, region, fixer_ref, label="annual timeseries"
                            )

                    # Instantiating ensemble timeseries plotting class
                    ts_plot = PlotEnsembleTimeseries(
                        diagnostic_name=ts_diag_config.get("diagnostic_name", "timeseries"),
                        diagnostic_product=TIMESERIES_PRODUCT,
                        catalog_list=catalog,
                        model_list=model,
                        exp_list=exp,
                        source_list=source,
                        ref_catalog=catalog_ref if dataset_mon_ref is not None or dataset_ann_ref is not None else None,
                        ref_model=model_ref if dataset_mon_ref is not None or dataset_ann_ref is not None else None,
                        ref_exp=exp_ref if dataset_mon_ref is not None or dataset_ann_ref is not None else None,
                        region=None if region == "global" else region,
                        outputdir=cli.outputdir,
                        loglevel=cli.loglevel,
                    )

                    # Ensemble Timeseries plotting function
                    ts_plot.plot(
                        var=variable,
                        monthly_data=_squeeze(ts.monthly_data),
                        monthly_data_mean=_squeeze(ts.monthly_data_mean),
                        monthly_data_std=_squeeze(ts.monthly_data_std),
                        annual_data=_squeeze(ts.annual_data),
                        annual_data_mean=_squeeze(ts.annual_data_mean),
                        annual_data_std=_squeeze(ts.annual_data_std),
                        ref_monthly_data=_squeeze(dataset_mon_ref),
                        ref_annual_data=_squeeze(dataset_ann_ref),
                        save_format=save_format,
                        plot_ensemble_members=plot_ensemble_members,
                        # startdate=startdate,
                        # enddate=enddate,
                    )

                    cli.logger.info("Timeseries diagnostic finished for variable '%s'.", variable)

            cli.logger.info("Ensemble timeseries diagnostic completed!")

    # Bias Ensemble Maps
    gb_diag_config = cli.config_dict["diagnostics"].get("biases", {})
    # The biases of 3D variables are handled by the zonal ensemble below
    vertical = gb_diag_config.get("params", {}).get("default", {}).get("vertical", False)

    if "biases" in cli.config_dict["diagnostics"] and not vertical:
        if cli.config_dict["diagnostics"]["biases"]["run"]:
            cli.logger.info("Running CLI for EnsembleMap diagnostic for a single model")

            params = gb_diag_config.get("params", {}).get("default", {})
            variables = gb_diag_config.get("variables") or []

            for variable in variables:
                cli.logger.info("2D Maps (lat-lon) — variable: %s", variable)
                var_params = gb_diag_config.get("params", {}).get(variable, {})

                region = None

                realization_list = extract_realizations_list(catalog=catalog, model=model, exp=exp, source=source)
                cli.logger.info(f"Realization list: {realization_list}")

                if params.get("seasons", False):
                    run_seasonal_maps(ctx, gb_diag_config, variable)

                extra_dict = {"variable": variable}
                filenames = generate_realizations_path_single_model(
                    catalog=catalog,
                    model=model,
                    exp=exp,
                    realization_list=realization_list,
                    diagnostic_name=gb_diag_config.get("diagnostic_name", "biases"),
                    diagnostic_product="annual_climatology",
                    variable=variable,
                    file_dir=cli.outputdir,
                    extra_keys=extra_dict,
                    file_format=".nc",
                    loglevel=cli.loglevel,
                )

                dataset = reader_retrieve_and_merge(
                    filenames=filenames,
                    variable=variable,
                    realizations=realization_list,
                    fix=fixer,
                    loglevel=cli.loglevel,
                )
                if dataset is None:
                    cli.logger.warning(
                        "Unable to load and merge the dataset in Ensemble maps for for variable '%s'. Skipping it!", variable
                    )
                    continue

                ens_latlon = EnsembleMaps(
                    var=variable,
                    dataset=dataset,
                    diagnostic_name=gb_diag_config.get("diagnostic_name", "biases"),
                    diagnostic_product=MAPS_CLIMATOLOGY,
                    catalog_list=catalog,
                    model_list=model,
                    exp_list=exp,
                    source_list=source,
                    outputdir=cli.outputdir,
                    loglevel=cli.loglevel,
                )
                ens_latlon.run()

                # Plot parameters (needed with or without a reference)
                plot_params = ensemble_plot_params(gb_diag_config, variable)

                # Ensemble mean and STD: set in the ensemble_plot block
                vmin_ensemble = plot_params.get("vmin_ensemble")
                vmax_ensemble = plot_params.get("vmax_ensemble")
                vmin_std_ensemble = plot_params.get("vmin_std_ensemble")
                vmax_std_ensemble = plot_params.get("vmax_std_ensemble")

                # Bias: the plot_params of the diagnostic
                vmin_bias = plot_params.get("vmin")
                vmax_bias = plot_params.get("vmax")
                vmin_std_bias = plot_params.get("vmin_std")
                vmax_std_bias = plot_params.get("vmax_std")

                cmap = plot_params.get("cmap")
                bias_cmap = ensemble_plot_params({"plot_params": gb_diag_config.get("plot_params")}, variable).get("cmap")
                cbar_label = plot_params.get("cbar_label")

                # Reference (optional)
                dataset_ref = None
                # TODO:
                # Reference dataset STD bias is not plotted because we do not have reference STD data
                dataset_std_ref = None

                if has_ref:
                    ref_filenames = generate_realizations_path_single_model(
                        catalog=catalog,
                        model=model,
                        exp=exp,
                        catalog_ref=catalog_ref,
                        model_ref=model_ref,
                        exp_ref=exp_ref,
                        realization_ref="r1",  # TODO
                        realization_list=realization_list,
                        diagnostic_name=gb_diag_config.get("diagnostic_name", "biases"),
                        diagnostic_product="annual_climatology",
                        variable=variable,
                        file_dir=cli.outputdir,
                        extra_keys=extra_dict,
                        file_format=".nc",
                        loglevel=cli.loglevel,
                    )
                    cli.logger.info(f"reference file name: {ref_filenames}")
                    dataset_ref = load_reference(
                        cli, ref_filenames, variable, region, fixer_ref, label="map", select_variable=False
                    )
                    cli.logger.debug(f"Reference dataset: {dataset_ref}")

                ens_latlon_plot = PlotEnsembleMaps(
                    diagnostic_name=gb_diag_config.get("diagnostic_name", "biases"),
                    diagnostic_product=MAPS_PRODUCT,
                    climatology_product=MAPS_CLIMATOLOGY,
                    catalog_list=catalog,
                    model_list=model,
                    exp_list=exp,
                    source_list=source,
                    # The bias maps of the diagnostic name the reference without its catalog
                    ref_model=model_ref if dataset_ref is not None else None,
                    ref_exp=exp_ref if dataset_ref is not None else None,
                    region=region,
                    outputdir=cli.outputdir,
                    loglevel=cli.loglevel,
                )

                # Ensemble mean plot
                if ens_latlon.dataset_mean is not None:
                    title = TitleBuilder(
                        diagnostic="Ensemble mean",
                        variable=long_name(ens_latlon.dataset_mean, variable),
                        model=model,
                        exp=exp,
                    ).generate()
                    ens_latlon_plot.plot(
                        var=variable,
                        dataset=ens_latlon.dataset_mean.squeeze(),
                        save_format=save_format,
                        dpi=dpi,
                        proj=plot_params.get("projection", "robinson"),
                        proj_params=plot_params.get("projection_params", {}),
                        vmin=vmin_ensemble,
                        vmax=vmax_ensemble,
                        units=plot_params.get("units"),
                        long_name=plot_params.get("long_name"),
                        transform_first=False,
                        cyclic_lon=True,
                        contour=True,
                        coastlines=True,
                        cbar_label=cbar_label,
                        data_name="ensemble_mean",
                        cmap=cmap,
                        title=title,
                    )

                # Ensemble STD plot
                if ens_latlon.dataset_std is not None:
                    title = TitleBuilder(
                        diagnostic="Ensemble STD",
                        variable=long_name(ens_latlon.dataset_mean, variable),
                        model=model,
                        exp=exp,
                    ).generate()

                    ens_latlon_plot.plot(
                        var=variable,
                        dataset=ens_latlon.dataset_std.squeeze(),
                        save_format=save_format,
                        dpi=dpi,
                        proj=plot_params.get("projection", "robinson"),
                        proj_params=plot_params.get("projection_params", {}),
                        vmin=vmin_std_ensemble,
                        vmax=vmax_std_ensemble,
                        units=plot_params.get("units"),
                        long_name=plot_params.get("long_name"),
                        transform_first=False,
                        cyclic_lon=True,
                        contour=True,
                        coastlines=True,
                        cbar_label=cbar_label,
                        data_name="ensemble_std",
                        cmap=cmap,
                        title=title,
                    )

                # Ensemble mean bias plot (only with a reference)
                if (ens_latlon.dataset_mean is not None) and (dataset_ref is not None):
                    # Title of the bias of a member, for the ensemble mean
                    title = TitleBuilder(
                        diagnostic="Difference",
                        variable=long_name(ens_latlon.dataset_mean, variable),
                        model=model,
                        exp=exp,
                        realizations="ensemble mean",
                        comparison="\nrelative to",
                        ref_model=model_ref,
                        ref_exp=exp_ref,
                        timeseason="climatology",
                    ).generate()
                    # Mean bias and RMSE, weighted by the cell areas of the climatologies, as for a member
                    show_stats = plot_params.get("show_stats", False)
                    area = cell_area(ref_filenames) if show_stats else None

                    ens_latlon_plot.plot_ensemble_diff_bias(
                        var=variable,
                        dataset=ens_latlon.dataset_mean.squeeze(),
                        ref_dataset=dataset_ref.squeeze(),
                        save_format=save_format,
                        dpi=dpi,
                        proj=plot_params.get("projection", "robinson"),
                        proj_params=plot_params.get("projection_params", {}),
                        vmin=vmin_bias,
                        vmax=vmax_bias,
                        units=plot_params.get("units"),
                        long_name=plot_params.get("long_name"),
                        transform_first=False,
                        cyclic_lon=True,
                        contour=True,
                        coastlines=True,
                        cbar_label=cbar_label,
                        data_name="ensemble_bias_mean",
                        cmap=bias_cmap,
                        title=title,
                        show_stats=show_stats,
                        area=area,
                    )
                elif dataset_ref is None:
                    cli.logger.info("No reference for variable '%s': skipping ensemble bias plots.", variable)

                # Ensemble STD bias plot
                if (ens_latlon.dataset_std is not None) and (dataset_std_ref is not None):
                    title = TitleBuilder(
                        diagnostic="Ensemble STD bias",
                        variable=long_name(ens_latlon.dataset_mean, variable),
                        model=model,
                        exp=exp,
                    ).generate()

                    ens_latlon_plot.plot_ensemble_diff_bias(
                        var=variable,
                        dataset=ens_latlon.dataset_std.squeeze(),
                        ref_dataset=dataset_std_ref.squeeze(),
                        save_format=save_format,
                        dpi=dpi,
                        proj=plot_params.get("projection", "robinson"),
                        proj_params=plot_params.get("projection_params", {}),
                        vmin=vmin_std_bias,
                        vmax=vmax_std_bias,
                        units=plot_params.get("units"),
                        long_name=plot_params.get("long_name"),
                        transform_first=False,
                        cyclic_lon=True,
                        contour=True,
                        coastlines=True,
                        cbar_label=cbar_label,
                        data_name="ensemble_bias_std",
                        cmap=bias_cmap,
                        title=title,
                    )

                cli.logger.info("Ensemble maps diagnostic finished for variable '%s'.", variable)

            cli.logger.info("Ensemble maps diagnostic completed!")

    runners = {
        "seasonalcycles": run_seasonal_cycles,
        "lat_lon_profiles": run_lat_lon_profiles,
        "zonal": run_zonal,
        "seaice_2d_bias": run_seaice_maps,
    }
    if vertical:
        runners["biases"] = run_zonal
    for key, runner in runners.items():
        diag_config = cli.config_dict["diagnostics"].get(key, {})
        if diag_config.get("run", False):
            try:
                runner(ctx, diag_config)
            except (NoDataError, KeyError, ValueError) as e:
                cli.logger.warning("Ensemble diagnostic '%s' failed: %s", key, e)

    cli.close_dask_cluster()


if __name__ == "__main__":
    main()
