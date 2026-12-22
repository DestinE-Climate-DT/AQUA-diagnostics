"""Tests for the Teleconnections CLI (parse_arguments + main orchestration)."""

from unittest.mock import ANY

import pytest

from aqua.diagnostics.teleconnections.cli_teleconnections import main, parse_arguments

CLI_MODULE = "aqua.diagnostics.teleconnections.cli_teleconnections"

# Minimal block shared by NAO and ENSO (they have identical orchestration shape).
BASE_TC_BLOCK = {
    "run": True,
    "seasons": ["annual"],
    "months_window": 3,
}

BASE_DMI_BLOCK = {
    "run": True,
    "seasons": ["annual"],
}

BASE_TC = {
    "NAO": BASE_TC_BLOCK,
    "ENSO": BASE_TC_BLOCK,
    "DMI": BASE_DMI_BLOCK,
}

pytestmark = [pytest.mark.aqua, pytest.mark.diagnostics]


# ======================================================================
# Argument parsing
# ======================================================================
def test_parse_arguments_cli_options():
    """
    Verify parse_arguments parses CLI options.
    Detailed flag coverage lives in test_base_util.py
    """
    args = parse_arguments(["--model", "IFS", "--loglevel", "WARNING"])
    assert args.model == "IFS"
    assert args.loglevel == "WARNING"
    assert args.catalog is None

    with pytest.raises(SystemExit):
        parse_arguments(["--help"])


# ======================================================================
# CLI execution flow (main)
# ======================================================================
class TestMainExecutionFlow:
    """Test main() execution flow with mocked teleconnections and plot classes."""

    @pytest.fixture
    def mock_tc(self, mocker):
        """
        Patch NAO, ENSO and their plot counterparts.
        Returns a dict of mocks keyed by class name.

        plot_index() is configured to return a 2-tuple so that the
        ``fig_index, _ = plot_*.plot_index()`` unpacking in main() succeeds.
        """
        mocks = {
            "NAO": mocker.patch(f"{CLI_MODULE}.NAO"),
            "ENSO": mocker.patch(f"{CLI_MODULE}.ENSO"),
            "DMI": mocker.patch(f"{CLI_MODULE}.DMI"),
            "PlotNAO": mocker.patch(f"{CLI_MODULE}.PlotNAO"),
            "PlotENSO": mocker.patch(f"{CLI_MODULE}.PlotENSO"),
            "PlotDMI": mocker.patch(f"{CLI_MODULE}.PlotDMI"),
        }
        mocks["NAO"].return_value.var = "msl"
        mocks["ENSO"].return_value.var = "tos"
        mocks["PlotNAO"].return_value.plot_index.return_value = (mocker.MagicMock(), mocker.MagicMock())
        mocks["PlotENSO"].return_value.plot_index.return_value = (mocker.MagicMock(), mocker.MagicMock())
        mocks["PlotDMI"].return_value.plot_index.return_value = (mocker.MagicMock(), mocker.MagicMock())
        return mocks

    def test_all_diagnostics_disabled_skip_processing(self, build_config, mock_cluster, mock_tc):
        """When all teleconnections have run=False, no diagnostic class is instantiated."""
        config_file = build_config(
            {
                "teleconnections": {
                    "NAO": {"run": False},
                    "ENSO": {"run": False},
                    "DMI": {"run": False},
                },
            }
        )

        main(["--config", config_file, "--loglevel", "WARNING"])

        mock_tc["NAO"].assert_not_called()
        mock_tc["ENSO"].assert_not_called()
        mock_tc["DMI"].assert_not_called()
        mock_tc["PlotNAO"].assert_not_called()
        mock_tc["PlotENSO"].assert_not_called()
        mock_tc["PlotDMI"].assert_not_called()

    def test_nao_full_pipeline(self, build_config, mock_cluster, mock_tc):
        """
        With NAO enabled, verify NAO is created for each dataset and reference,
        compute_index + compute_regression + compute_correlation are called,
        and PlotNAO produces the index and map plots.
        """
        config_file = build_config(
            {
                "teleconnections": {"NAO": BASE_TC["NAO"]},
            }
        )

        main(["--config", config_file, "--loglevel", "WARNING"])

        nao_instance = mock_tc["NAO"].return_value
        # 1 dataset + 1 reference = 2 NAO instantiations
        assert mock_tc["NAO"].call_count == 2
        assert nao_instance.retrieve.call_count == 2
        assert nao_instance.compute_index.call_count == 2

        # 1 season * 2 (dataset + reference) = 2 regression/correlation calls
        assert nao_instance.compute_regression.call_count == 2
        assert nao_instance.compute_correlation.call_count == 2

        mock_tc["PlotNAO"].assert_called_once()
        plot_nao_instance = mock_tc["PlotNAO"].return_value
        plot_nao_instance.plot_index.assert_called_once()
        # plot_maps called once per season for regression and once for correlation
        assert plot_nao_instance.plot_maps.call_count == 2
        mock_tc["ENSO"].assert_not_called()

    def test_enso_full_pipeline(self, build_config, mock_cluster, mock_tc):
        """
        With ENSO enabled, verify ENSO is created for each dataset and reference,
        compute_index + compute_regression + compute_correlation are called,
        and PlotENSO produces the index and map plots.
        """
        config_file = build_config(
            {
                "teleconnections": {"ENSO": BASE_TC["ENSO"]},
            }
        )

        main(["--config", config_file, "--loglevel", "WARNING"])

        enso_instance = mock_tc["ENSO"].return_value
        assert mock_tc["ENSO"].call_count == 2
        assert enso_instance.compute_regression.call_count == 2
        assert enso_instance.compute_correlation.call_count == 2

        mock_tc["PlotENSO"].assert_called_once()
        plot_enso_instance = mock_tc["PlotENSO"].return_value
        plot_enso_instance.plot_index.assert_called_once()
        assert plot_enso_instance.plot_maps.call_count == 2
        mock_tc["NAO"].assert_not_called()

    def test_dmi_full_pipeline(self, build_config, mock_cluster, mock_tc):
        """
        With DMI enabled, verify DMI is created for each dataset and reference,
        compute_index + compute_regression + compute_correlation are called,
        and PlotDMI produces the index and map plots.
        """
        dmi_block = {
            **BASE_DMI_BLOCK,
            "seasons": ["JJA"],
            "statistics_var": ["tos", "tprate"],
            "plot_params": {"default": {"vmin": -1, "vmax": 1}, "tprate": {"vmin": -2, "vmax": 2, "units": "mm/day"}},
        }
        config_file = build_config(
            {
                "teleconnections": {"DMI": dmi_block},
            }
        )

        main(["--config", config_file, "--loglevel", "WARNING"])

        dmi_instance = mock_tc["DMI"].return_value
        assert mock_tc["DMI"].call_count == 2
        # DMI does not accept months_window: it is not passed when missing from the config
        dmi_instance.compute_index.assert_called_with(overwrite=ANY)
        # 2 variables * 1 season * 2 (dataset + reference)
        assert dmi_instance.compute_regression.call_count == 4
        assert dmi_instance.compute_correlation.call_count == 4
        dmi_instance.compute_regression.assert_any_call(var="tprate", season="JJA", units="mm/day")
        dmi_instance.compute_regression.assert_any_call(var="tos", season="JJA", units=None)
        dmi_instance.save_netcdf.assert_any_call(
            dmi_instance.compute_regression.return_value,
            diagnostic="dmi",
            diagnostic_product="regression",
            outputdir=ANY,
            overwrite=ANY,
            extra_keys={"var": "tprate", "season": "JJA"},
        )

        mock_tc["PlotDMI"].assert_called_once()
        plot_dmi_instance = mock_tc["PlotDMI"].return_value
        plot_dmi_instance.plot_index.assert_called_once()
        # regression + correlation for each variable and season
        assert plot_dmi_instance.plot_maps.call_count == 4
        tprate_reg = plot_dmi_instance.plot_maps.call_args_list[2].kwargs
        assert tprate_reg["statistic"] == "regression"
        assert (tprate_reg["vmin"], tprate_reg["vmax"]) == (-2, 2)
        mock_tc["NAO"].assert_not_called()
        mock_tc["ENSO"].assert_not_called()

    def test_failing_teleconnection_does_not_stop_the_others(self, build_config, mock_cluster, mock_tc):
        """When NAO fails, it is skipped and ENSO is still computed and plotted."""
        mock_tc["NAO"].return_value.retrieve.side_effect = RuntimeError("boom")
        config_file = build_config({"teleconnections": {"NAO": BASE_TC["NAO"], "ENSO": BASE_TC["ENSO"]}})

        main(["--config", config_file, "--loglevel", "WARNING"])

        mock_tc["PlotNAO"].assert_not_called()
        mock_tc["PlotENSO"].return_value.plot_index.assert_called_once()

    def test_no_save_format_saves_netcdf_only(self, build_config, mock_cluster, mock_tc):
        """With an empty save_format, index and maps are still saved as NetCDF but no figure is produced."""
        config_file = build_config({"teleconnections": {"NAO": BASE_TC["NAO"]}}, output_overrides={"save_format": []})

        main(["--config", config_file, "--loglevel", "WARNING"])

        nao_instance = mock_tc["NAO"].return_value
        # months_window from the config is passed to compute_index
        nao_instance.compute_index.assert_called_with(overwrite=ANY, months_window=3)
        # 2 (dataset + reference) * (index + regression + correlation)
        assert nao_instance.save_netcdf.call_count == 6
        mock_tc["PlotNAO"].assert_not_called()
