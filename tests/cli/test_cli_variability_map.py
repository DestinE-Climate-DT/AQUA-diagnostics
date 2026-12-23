"""Tests for the VariabilityMap CLI (parse_arguments + main orchestration), with everything mocked."""

import pytest

from aqua.core.exceptions import NoDataError
from aqua.diagnostics.variability_map.cli_variability_map import main, parse_arguments

CLI_MODULE = "aqua.diagnostics.variability_map.cli_variability_map"

BASE_VM = {"run": True, "diagnostic_name": "ocean2d", "variables": ["zos"]}

pytestmark = [pytest.mark.aqua, pytest.mark.diagnostics]


def test_parse_arguments_cli_options():
    args = parse_arguments(["--model", "IFS", "--nworkers", "4"])
    assert args.model == "IFS"
    assert args.nworkers == 4


class TestMain:
    """main() with VariabilityMap and PlotVariabilityMap patched at the CLI module path."""

    @pytest.fixture
    def mocks(self, mocker):
        mock_diag_cls = mocker.patch(f"{CLI_MODULE}.VariabilityMap")
        return mock_diag_cls, mocker.patch(f"{CLI_MODULE}.PlotVariabilityMap")

    def test_disabled_skips_processing(self, build_config, mock_cluster, mocks):
        mock_diag_cls, mock_plot_cls = mocks
        main(["--config", build_config({"variabilitymap": {"run": False}})])
        mock_diag_cls.assert_not_called()
        mock_plot_cls.assert_not_called()

    def test_full_pipeline(self, build_config, mock_cluster, mocks):
        """Dataset and reference are computed, each one plotted, then their difference."""
        mock_diag_cls, mock_plot_cls = mocks
        main(["--config", build_config({"variabilitymap": BASE_VM}), "--model", "CLIModel"])
        models = [call.kwargs["model"] for call in mock_diag_cls.call_args_list]
        # The --model override applies to the dataset only, never to the reference
        assert models == ["CLIModel", "RefModel"]
        assert mock_diag_cls.call_args.kwargs["diagnostic_name"] == "ocean2d"
        assert mock_plot_cls.return_value.plot.call_count == 2
        mock_plot_cls.return_value.plot_diff.assert_called_once()

    def test_sub_region_is_selected_by_name(self, build_config, mock_cluster, mocks):
        """The maps and the difference are plotted on the globe, then on the region of the regions file."""
        mock_diag_cls, mock_plot_cls = mocks
        config = {**BASE_VM, "plot_params": {"sub_region": {"name": "agulhas"}}}
        main(["--config", build_config({"variabilitymap": config})])
        # The region is taken from the maps already computed
        assert mock_diag_cls.call_count == 2
        assert {call.kwargs["region"] for call in mock_diag_cls.return_value.select_region.call_args_list} == {"agulhas"}
        assert mock_plot_cls.return_value.plot.call_count == 4
        assert mock_plot_cls.return_value.plot_diff.call_count == 2

    def test_plot_settings_of_each_variable(self, build_config, mock_cluster, mocks):
        """plot_params.<var> updates the default settings, and the difference follows the contour setting."""
        _, mock_plot_cls = mocks
        plot_params = {"default": {"vmax": 1, "cmap": "viridis", "contour": True}, "tos": {"vmax": 5, "contour": False}}
        config = {**BASE_VM, "variables": ["zos", "tos"], "plot_params": plot_params}
        main(["--config", build_config({"variabilitymap": config})])

        # Model and reference of zos, then of tos
        maps = [call.kwargs for call in mock_plot_cls.return_value.plot.call_args_list]
        assert [(m["vmax"], m["contour"]) for m in maps] == [(1, True)] * 2 + [(5, False)] * 2
        assert {m["cmap"] for m in maps} == {"viridis"}
        differences = mock_plot_cls.return_value.plot_diff.call_args_list
        assert [call.kwargs["contour"] for call in differences] == [True, False]

    def test_preprocessing_of_each_variable(self, build_config, mock_cluster, mocks):
        """params.<var> updates params.default, and the reference is processed as the dataset."""
        mock_diag_cls, _ = mocks
        params = {"default": {"anomalies": True, "detrend": True}, "tos": {"detrend": False}}
        config = {**BASE_VM, "variables": ["zos", "tos", "sos"], "params": params}
        main(["--config", build_config({"variabilitymap": config})])

        # Dataset and reference of zos, of tos, then of sos
        options = [(call.kwargs["anomalies"], call.kwargs["detrend"]) for call in mock_diag_cls.call_args_list]
        assert options == [(True, True)] * 2 + [(True, False)] * 2 + [(True, True)] * 2

    def test_no_preprocessing_by_default(self, build_config, mock_cluster, mocks):
        mock_diag_cls, _ = mocks
        main(["--config", build_config({"variabilitymap": BASE_VM})])
        options = {(call.kwargs["anomalies"], call.kwargs["detrend"]) for call in mock_diag_cls.call_args_list}
        assert options == {(False, False)}

    def test_failure_skips_the_variable(self, build_config, mock_cluster, mocks):
        mock_diag_cls, mock_plot_cls = mocks
        mock_diag_cls.return_value.run.side_effect = NoDataError("missing")
        main(["--config", build_config({"variabilitymap": BASE_VM})])
        mock_plot_cls.return_value.plot.assert_not_called()

    def test_reference_failure_keeps_the_model_map(self, build_config, mock_cluster, mocks, mocker):
        mock_diag_cls, mock_plot_cls = mocks
        log_failure = mocker.patch(f"{CLI_MODULE}.DiagnosticCLI.log_failure")
        mock_diag_cls.return_value.run.side_effect = [None, NoDataError("missing reference")]
        main(["--config", build_config({"variabilitymap": BASE_VM})])
        mock_plot_cls.return_value.plot.assert_called_once()
        mock_plot_cls.return_value.plot_diff.assert_not_called()
        log_failure.assert_called_once()

    def test_plot_failure_does_not_stop_the_others(self, build_config, mock_cluster, mocks, mocker):
        mock_diag_cls, mock_plot_cls = mocks
        log_failure = mocker.patch(f"{CLI_MODULE}.DiagnosticCLI.log_failure")
        mock_plot_cls.return_value.plot.side_effect = RuntimeError("boom")
        main(["--config", build_config({"variabilitymap": {**BASE_VM, "variables": ["zos", "tos"]}})])
        # Dataset and reference of both variables, and their differences
        assert mock_plot_cls.return_value.plot.call_count == 4
        assert mock_plot_cls.return_value.plot_diff.call_count == 2
        assert log_failure.call_count == 4
