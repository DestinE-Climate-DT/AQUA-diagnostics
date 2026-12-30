"""Tests of the orchestration in cli_ensemble, with synthetic members instead of the Reader."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr
import yaml

from aqua.diagnostics.ensemble import cli_ensemble
from aqua.diagnostics.ensemble.cli_ensemble import (
    EnsembleContext,
    run_lat_lon_profiles,
    run_seaice_maps,
    run_seasonal_cycles,
    run_seasonal_maps,
    run_zonal,
    write_experiment_yaml,
)

pytestmark = [pytest.mark.aqua, pytest.mark.diagnostics]

LAT = np.linspace(-85, 85, 18)
LON = np.linspace(0, 350, 36)


@pytest.fixture
def ctx(tmp_path):
    outputdir = tmp_path / "catalog" / "model" / "exp" / "ensemble" / "collection"
    return EnsembleContext(
        cli=MagicMock(outputdir=str(outputdir), loglevel="WARNING"),
        catalog="catalog",
        model="model",
        exp="exp",
        source="source",
        fixer=None,
        fixer_ref=None,
        realization_list=[2, 3, 4],
        ref_args=None,
        save_format="png",
        dpi=50,
    )


def touch(paths):
    for path in paths:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).touch()


def ensemble(variable, dims, shape, **coords):
    data = np.arange(3).reshape((3,) + (1,) * len(shape)) + np.full(shape, 280.0)
    return xr.Dataset(
        {variable: (("ensemble", *dims), data, {"units": "K"})},
        coords={"ensemble": ["r2", "r3", "r4"], **coords},
    )


class TestLoad:
    def paths(self, ctx):
        return ctx.paths("collection", "product", "2t", {"variable": "2t"})

    def test_one_file_per_realization(self, ctx):
        paths = self.paths(ctx)

        assert [path.split("/")[-4] for path in paths] == ["r2", "r3", "r4"]

    def test_all_members(self, ctx):
        paths = self.paths(ctx)
        touch(paths)

        with patch.object(cli_ensemble, "reader_retrieve_and_merge") as merge:
            ctx.load(paths, "2t")

        assert merge.call_args.kwargs["filenames"] == paths
        assert merge.call_args.kwargs["realizations"] == [2, 3, 4]
        ctx.cli.logger.warning.assert_not_called()

    def test_missing_member_is_reported_and_realizations_stay_aligned(self, ctx):
        paths = self.paths(ctx)
        touch([paths[0], paths[2]])

        with patch.object(cli_ensemble, "reader_retrieve_and_merge") as merge:
            ctx.load(paths, "2t")

        assert merge.call_args.kwargs["filenames"] == [paths[0], paths[2]]
        assert merge.call_args.kwargs["realizations"] == [2, 4]
        assert ctx.cli.logger.warning.call_args.args[2] == [3]

    def test_too_few_members(self, ctx):
        paths = self.paths(ctx)
        touch(paths[:1])

        with patch.object(cli_ensemble, "reader_retrieve_and_merge") as merge:
            assert ctx.load(paths, "2t") is None

        merge.assert_not_called()

    def test_glob_pattern(self, ctx):
        paths = self.paths(ctx)
        touch([path.replace("*", "x") for path in paths])
        pattern = [path.replace(".nc", "*.nc") for path in paths]

        with patch.object(cli_ensemble, "reader_retrieve_and_merge") as merge:
            ctx.load(pattern, "2t")

        assert merge.call_args.kwargs["filenames"] == paths


class TestRegionName:
    @pytest.mark.parametrize(
        "region, expected",
        [("nh", "North Midlatitudes"), ("tropics", "Tropics"), ("global", "global"), (None, None)],
    )
    def test_key_is_translated_to_the_long_name(self, ctx, region, expected):
        assert ctx.region_name(region) == expected

    @staticmethod
    def recording_load(calls):
        def load(self, filenames, variable):
            calls.extend(filenames)
            return None

        return load

    def test_seasonal_cycles_look_for_the_long_name(self, ctx):
        calls = []
        config = {"variables": ["2t"], "params": {"2t": {"regions": ["nh"]}}}

        with patch.object(EnsembleContext, "load", self.recording_load(calls)):
            run_seasonal_cycles(ctx, config)

        # The global seasonal cycle, always written by the diagnostic, comes first (one file per realization)
        assert len(calls) == 6
        assert all(".global." in filename for filename in calls[:3])
        assert all(".north_midlatitudes." in filename for filename in calls[3:])

    def test_lat_lon_profiles_look_for_the_long_name(self, ctx):
        calls = []
        config = {"variables": [{"name": "2t", "regions": ["nh"]}]}

        with patch.object(EnsembleContext, "load", self.recording_load(calls)):
            run_lat_lon_profiles(ctx, config)

        assert calls and all(".north_midlatitudes" in filename for filename in calls)

    def test_timeseries_look_for_the_long_name(self, tmp_path):
        config = {
            "datasets": [{"catalog": "catalog", "model": "model", "exp": "exp", "source": "source"}],
            "diagnostics": {
                "timeseries": {
                    "run": True,
                    "variables": ["2t"],
                    "params": {"default": {"monthly": True}, "2t": {"regions": ["nh"]}},
                }
            },
        }
        cli = MagicMock(config_dict=config, outputdir=str(tmp_path), loglevel="WARNING")

        with (
            patch.object(cli_ensemble, "DiagnosticCLI", return_value=cli),
            patch.object(cli_ensemble, "extract_realizations_list", return_value=[1, 2]),
            patch.object(cli_ensemble, "generate_realizations_path_single_model", return_value=[]) as paths,
            patch.object(cli_ensemble, "reader_retrieve_and_merge", return_value=None),
        ):
            cli_ensemble.main([])

        # The global time series, always written by the diagnostic, then the configured regions
        assert [call.kwargs["extra_keys"]["region"] for call in paths.call_args_list] == ["global", "North Midlatitudes"]

    def test_timeseries_outputs_are_named_after_the_region(self, tmp_path):
        config = {
            "datasets": [{"catalog": "catalog", "model": "model", "exp": "exp", "source": "source"}],
            "diagnostics": {
                "timeseries": {
                    "run": True,
                    "variables": ["2t"],
                    "params": {"default": {"monthly": True}, "2t": {"regions": ["nh"]}},
                    "ensemble_plot": {"default": {"plot_ensemble_members": False}},
                }
            },
        }
        cli = MagicMock(config_dict=config, outputdir=str(tmp_path), loglevel="WARNING")

        with (
            patch.object(cli_ensemble, "DiagnosticCLI", return_value=cli),
            patch.object(cli_ensemble, "extract_realizations_list", return_value=[1, 2]),
            patch.object(cli_ensemble, "generate_realizations_path_single_model", return_value=[]),
            patch.object(cli_ensemble, "reader_retrieve_and_merge", return_value=MagicMock()),
            patch.object(cli_ensemble, "EnsembleTimeseries") as ens,
            patch.object(cli_ensemble, "PlotEnsembleTimeseries") as plot,
        ):
            cli_ensemble.main([])

        # Without a region in the names, the regions would overwrite each other
        assert [call.kwargs["region"] for call in ens.call_args_list] == [None, "North Midlatitudes"]
        assert [call.kwargs["region"] for call in plot.call_args_list] == [None, "North Midlatitudes"]
        assert plot.return_value.plot.call_args.kwargs["plot_ensemble_members"] is False


class TestRunners:
    def test_lat_lon_profiles_stack_the_periods(self, ctx):
        members = ensemble("2t", ("lat",), (LAT.size,), lat=LAT)
        config = {"diagnostic_name": "collection", "variables": [{"name": "2t", "regions": [None]}]}

        with (
            patch.object(EnsembleContext, "load", return_value=members),
            patch.object(cli_ensemble, "EnsembleProfiles") as ens,
        ):
            with patch.object(cli_ensemble, "PlotEnsembleProfiles"):
                run_lat_lon_profiles(ctx, config)

        dataset = ens.call_args.kwargs["dataset"]
        assert dataset.period.values.tolist() == ["longterm", "DJF", "MAM", "JJA", "SON"]

    def test_lat_lon_profiles_skip_incomplete_periods(self, ctx):
        config = {"variables": [{"name": "2t", "regions": [None]}]}

        with patch.object(EnsembleContext, "load", return_value=None), patch.object(cli_ensemble, "EnsembleProfiles") as ens:
            run_lat_lon_profiles(ctx, config)

        ens.assert_not_called()

    def test_zonal_averages_over_longitude(self, ctx):
        members = ensemble(
            "t", ("plev", "lat", "lon"), (3, LAT.size, LON.size), plev=[100000.0, 50000.0, 10000.0], lat=LAT, lon=LON
        )
        config = {"diagnostic_name": "collection", "variables": ["t"]}

        with patch.object(EnsembleContext, "load", return_value=members), patch.object(cli_ensemble, "EnsembleZonal") as ens:
            with patch.object(cli_ensemble, "PlotEnsembleZonal"):
                run_zonal(ctx, config)

        assert "lon" not in ens.call_args.kwargs["dataset"].dims

    def test_seaice_runs_each_hemisphere_and_matches_any_source(self, ctx):
        calls = []

        def load(self, filenames, variable):
            calls.append((filenames[0], variable))
            return None

        config = {"diagnostic_name": "collection", "methods": ["fraction"], "regions": ["arctic", "antarctic"]}
        with patch.object(EnsembleContext, "load", load):
            run_seaice_maps(ctx, config)

        assert [variable for _, variable in calls] == ["sea_ice_fraction_arctic", "sea_ice_fraction_antarctic"]
        assert all(".fraction.*.arctic_antarctic.nc" in filename for filename, _ in calls)

    def test_seaice_uses_the_reference_of_each_method_and_hemisphere(self, ctx):
        members = ensemble(
            "sea_ice_fraction_arctic",
            ("month", "lat", "lon"),
            (12, LAT.size, LON.size),
            month=np.arange(1, 13),
            lat=LAT,
            lon=LON,
        )
        reference = {"catalog": "obs", "model": "OSI-SAF", "exp": "osi-saf-ssmis", "source": "nh-monthly", "domain": "nh"}
        config = {
            "diagnostic_name": "collection",
            "methods": ["fraction"],
            "regions": ["arctic"],
            "months": [3, 9],
            # The references of the sea ice diagnostic: one per method and hemisphere
            "references": [
                {**reference, "model": "PSC", "source": "monthly", "use_for_method": "thickness"},
                {**reference, "source": "sh-monthly", "domain": "sh", "use_for_method": "fraction"},
                {**reference, "use_for_method": "fraction"},
            ],
        }

        with (
            patch.object(EnsembleContext, "load", return_value=members),
            patch.object(EnsembleContext, "reference", return_value=MagicMock()) as load_reference,
            patch.object(cli_ensemble, "EnsembleMaps"),
            patch.object(cli_ensemble, "PlotEnsembleMaps") as plot,
            patch.object(cli_ensemble, "plot_seaice_bias") as plot_bias,
        ):
            run_seaice_maps(ctx, config)

        assert load_reference.call_args.args[3] == {"method": "fraction", "source": "nh-monthly", "regions": "arctic"}
        assert load_reference.call_args.kwargs["ref_args"]["model_ref"] == "OSI-SAF"
        assert plot.call_args.kwargs["ref_model"] == "OSI-SAF"

        calls = plot.return_value.plot_seasonal.call_args_list
        assert [call.kwargs["data_name"] for call in calls] == ["ensemble_mean", "ensemble_std"]
        # The bias of the ensemble mean is drawn by the sea ice diagnostic, with the reference of the hemisphere
        method, region = plot_bias.call_args.args[3:5]
        assert (method, region) == ("fraction", "arctic")
        assert plot_bias.call_args.args[8]["source"] == "nh-monthly"
        assert all(call.kwargs["dim"] == "month" and call.kwargs["panels"] == [3, 9] for call in calls)
        assert calls[0].kwargs["titles"] == ["March", "September"]

    def test_seasonal_cycles_run_each_region(self, ctx):
        members = ensemble("2t", ("month",), (12,), month=np.arange(1, 13))
        config = {
            "diagnostic_name": "collection",
            "variables": ["2t"],
            "params": {"2t": {"regions": ["global", "europe"]}},
        }

        with (
            patch.object(EnsembleContext, "load", return_value=members),
            patch.object(cli_ensemble, "EnsembleProfiles") as ens,
            patch.object(cli_ensemble, "PlotEnsembleProfiles") as plot,
        ):
            run_seasonal_cycles(ctx, config)

        assert [call.kwargs["region"] for call in ens.call_args_list] == ["global", "Europe"]
        assert all(call.kwargs["diagnostic_product"] == cli_ensemble.SEASONAL_CYCLE_PRODUCT for call in ens.call_args_list)
        assert plot.return_value.plot.call_args.kwargs["coord"] == "month"
        assert plot.return_value.plot.call_args.kwargs["ref"] is None

    def test_seasonal_cycles_skip_missing_data(self, ctx):
        config = {"variables": ["2t"], "params": {"2t": {"regions": ["global"]}}}

        with patch.object(EnsembleContext, "load", return_value=None), patch.object(cli_ensemble, "EnsembleProfiles") as ens:
            run_seasonal_cycles(ctx, config)

        ens.assert_not_called()

    @pytest.mark.parametrize(
        "reference, products",
        [
            (None, ["ensemble_mean", "ensemble_std"]),
            (MagicMock(), ["ensemble_mean", "ensemble_std", "ensemble_bias_mean"]),
        ],
    )
    def test_seasonal_maps_plot_the_bias_only_with_a_reference(self, ctx, reference, products):
        with (
            patch.object(EnsembleContext, "load", return_value=MagicMock()),
            patch.object(EnsembleContext, "reference", return_value=reference),
            patch.object(cli_ensemble, "EnsembleMaps") as ens,
            patch.object(cli_ensemble, "PlotEnsembleMaps") as plot,
        ):
            run_seasonal_maps(ctx, {"diagnostic_name": "collection"}, "2t")

        # The outputs are named after the collection and the product of the diagnostic: the ensemble mean
        # and standard deviation are climatologies, the bias of the ensemble mean is a bias
        assert ens.call_args.kwargs["diagnostic_name"] == "collection"
        assert ens.call_args.kwargs["diagnostic_product"] == "seasonal_climatology"
        assert plot.call_args.kwargs["diagnostic_name"] == "collection"
        assert plot.call_args.kwargs["diagnostic_product"] == "seasonal_bias"
        assert plot.call_args.kwargs["climatology_product"] == "seasonal_climatology"
        calls = plot.return_value.plot_seasonal.call_args_list
        assert [call.kwargs["data_name"] for call in calls] == products

    def test_seasonal_maps_skip_missing_data(self, ctx):
        with patch.object(EnsembleContext, "load", return_value=None), patch.object(cli_ensemble, "EnsembleMaps") as ens:
            run_seasonal_maps(ctx, {}, "2t")

        ens.assert_not_called()

    def test_zonal_bias_is_drawn_as_the_vertical_bias_of_a_member(self, ctx):
        plev = [100000.0, 50000.0]
        members = ensemble("t", ("plev", "lat", "lon"), (2, LAT.size, LON.size), plev=plev, lat=LAT, lon=LON)
        zonal_mean = members["t"].mean(("ensemble", "lon"))
        reference = members["t"].isel(ensemble=0, drop=True) - 2.0
        ctx.ref_args = {"catalog_ref": "obs", "model_ref": "ECMWF", "exp_ref": "era5", "realization_ref": "r1"}

        with (
            patch.object(EnsembleContext, "load", return_value=members),
            patch.object(EnsembleContext, "reference", return_value=reference),
            patch.object(cli_ensemble, "EnsembleZonal") as ens,
            patch.object(cli_ensemble, "PlotEnsembleZonal") as plot,
        ):
            ens.return_value.dataset_mean = zonal_mean
            ens.return_value.dataset_std = zonal_mean
            run_zonal(
                ctx,
                {
                    "diagnostic_name": "collection",
                    "variables": ["t"],
                    # The bias takes the colour scale of the vertical bias of the diagnostic, not of ensemble_plot
                    "plot_params": {"t": {"vmin_v": -12, "vmax_v": 12, "cmap": "RdBu_r"}},
                    "ensemble_plot": {"default": {"cmap": "viridis"}},
                },
            )

        calls = plot.return_value.plot.call_args_list
        assert [call.kwargs["data_name"] for call in calls] == ["ensemble_mean", "ensemble_std"]
        bias = plot.return_value.plot_bias.call_args.kwargs
        # The reference is 2 K below the first member, which is 1 K below the ensemble mean
        assert (bias["dataset"] - bias["ref_dataset"]).values == pytest.approx(3.0)
        assert (bias["vmin"], bias["vmax"], bias["cmap"]) == (-12, 12, "RdBu_r")


class TestReference:
    def test_no_reference_configured(self, ctx):
        assert ctx.reference("collection", "product", "2t", {"variable": "2t"}, label="test") is None

    def test_reference_files_are_generated_from_the_reference_names(self, ctx):
        ctx.ref_args = {"catalog_ref": "obs", "model_ref": "ERA5", "exp_ref": "era5", "realization_ref": "r1"}

        with patch.object(cli_ensemble, "load_reference") as load_reference:
            ctx.reference("collection", "product", "2t", {"variable": "2t"}, label="test")

        filenames = load_reference.call_args.args[1]
        assert all(".obs.ERA5.era5.r1." in filename for filename in filenames)


class TestEnsemblePlot:
    def test_ensemble_plot_overrides_plot_params(self):
        config = {
            "plot_params": {"default": {"cmap": "RdBu_r", "vmin": -1}, "2t": {"vmin": -7, "vmax": 7}},
            "ensemble_plot": {"default": {"vmin_ensemble": 250}, "2t": {"cmap": "viridis"}},
        }

        params = cli_ensemble.ensemble_plot_params(config, "2t")

        assert params == {"cmap": "viridis", "vmin": -7, "vmax": 7, "vmin_ensemble": 250}

    def test_without_settings(self):
        assert cli_ensemble.ensemble_plot_params({}, "2t") == {}

    @pytest.mark.parametrize("seasons", [False, True])
    def test_map_settings(self, tmp_path, seasons):
        """A limit of 0 is kept, and the cmap of ensemble_plot does not change the bias."""
        config = {
            "datasets": [{"catalog": "catalog", "model": "model", "exp": "exp", "source": "source"}],
            "references": [{"catalog": "obs", "model": "ERA5", "exp": "era5", "source": "monthly"}],
            "diagnostics": {
                "biases": {
                    "run": True,
                    "variables": ["2t"],
                    "params": {"default": {"seasons": seasons}},
                    "plot_params": {"default": {"cmap": "RdBu_r"}, "2t": {"vmin": 0, "vmax": 7}},
                    "ensemble_plot": {"2t": {"cmap": "viridis", "vmin_std_ensemble": 0, "vmax_std_ensemble": 2}},
                },
            },
        }
        cli = MagicMock(config_dict=config, outputdir=str(tmp_path), loglevel="WARNING")
        members = ensemble("2t", ("lat", "lon"), (LAT.size, LON.size), lat=LAT, lon=LON)

        with (
            patch.object(cli_ensemble, "DiagnosticCLI", return_value=cli),
            patch.object(cli_ensemble, "extract_realizations_list", return_value=[2, 3]),
            patch.object(cli_ensemble, "generate_realizations_path_single_model", return_value=[]),
            patch.object(cli_ensemble, "reader_retrieve_and_merge", return_value=members),
            patch.object(cli_ensemble, "load_reference", return_value=members.isel(ensemble=0)),
            patch.object(EnsembleContext, "load", return_value=members),
            patch.object(EnsembleContext, "reference", return_value=members.isel(ensemble=0)),
            patch.object(cli_ensemble, "EnsembleMaps") as ens,
            patch.object(cli_ensemble, "PlotEnsembleMaps") as plot,
        ):
            ens.return_value.dataset_mean = members.mean("ensemble")
            ens.return_value.dataset_std = members.std("ensemble")
            cli_ensemble.main(["--config", "config.yaml"])

        plot = plot.return_value
        calls = [plot.plot.call_args_list + plot.plot_ensemble_diff_bias.call_args_list]
        if seasons:
            calls.append(plot.plot_seasonal.call_args_list)
        for maps in calls:
            mean, std, bias = (call.kwargs for call in maps)
            assert (mean["cmap"], std["cmap"], bias["cmap"]) == ("viridis", "viridis", "RdBu_r")
            assert (std["vmin"], std["vmax"]) == (0, 2)
            assert (bias["vmin"], bias["vmax"]) == (0, 7)

    def test_vertical_biases_run_the_zonal_ensemble(self, tmp_path):
        config = {
            "datasets": [{"catalog": "catalog", "model": "model", "exp": "exp", "source": "source"}],
            "diagnostics": {
                "biases": {"run": True, "variables": ["t"], "params": {"default": {"vertical": True}}},
            },
        }
        cli = MagicMock(config_dict=config, outputdir=str(tmp_path), loglevel="WARNING")

        with (
            patch.object(cli_ensemble, "DiagnosticCLI", return_value=cli),
            patch.object(cli_ensemble, "extract_realizations_list", return_value=[2, 3]),
            patch.object(cli_ensemble, "run_zonal") as run_zonal,
            patch.object(cli_ensemble, "EnsembleMaps") as maps,
        ):
            cli_ensemble.main(["--config", "config.yaml"])

        run_zonal.assert_called_once()
        assert run_zonal.call_args.args[1] is config["diagnostics"]["biases"]
        maps.assert_not_called()


class TestBiasHelpers:
    def test_cell_area_is_read_from_the_climatology(self, tmp_path):
        path = tmp_path / "clim.nc"
        xr.Dataset({"2t": ("lat", [1.0, 2.0]), "cell_area": ("lat", [3.0, 4.0])}, coords={"lat": [0, 1]}).to_netcdf(path)

        assert cli_ensemble.cell_area([str(tmp_path / "missing.nc"), str(path)]).values.tolist() == [3.0, 4.0]
        assert cli_ensemble.cell_area([str(tmp_path / "missing.nc")]) is None

    def test_long_name(self):
        data = xr.DataArray([1.0], dims="x", attrs={"long_name": "2 metre temperature"})

        assert cli_ensemble.long_name(data, "2t") == "2 metre temperature"
        assert cli_ensemble.long_name(data.to_dataset(name="2t"), "2t") == "2 metre temperature"
        assert cli_ensemble.long_name(xr.DataArray([1.0], dims="x"), "2t") == "2t"


class TestExperimentYaml:
    """The ensemble folder gets the experiment.yaml of its members, which the dashboard reads."""

    def test_copied_from_the_first_member_that_has_it(self, tmp_path):
        """A missing member is skipped and the copy is marked as the ensemble realization."""
        exp_dir = tmp_path / "catalog" / "model" / "exp"
        for realization, menu in (("r3", "from r3"), ("r4", "from r4")):
            (exp_dir / realization).mkdir(parents=True)
            (exp_dir / realization / "experiment.yaml").write_text(f"menu: {menu}\nexpid: '0001'\n")

        write_experiment_yaml(str(exp_dir / "ensemble"), [2, 3, 4])

        written = yaml.safe_load((exp_dir / "ensemble" / "experiment.yaml").read_text())
        assert written == {"menu": "from r3", "expid": "0001", "realization": "ensemble"}

    def test_no_member_has_it(self, tmp_path):
        """Without a member file nothing is written."""
        ensemble_dir = tmp_path / "catalog" / "model" / "exp" / "ensemble"

        write_experiment_yaml(str(ensemble_dir), [2, 3])

        assert not (ensemble_dir / "experiment.yaml").exists()
