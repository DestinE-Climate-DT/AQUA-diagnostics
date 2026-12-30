"""Tests for the Histogram CLI (parse_arguments + main orchestration)."""

import pytest

from aqua.diagnostics.histogram.cli_histogram import main, parse_arguments

CLI_MODULE = "aqua.diagnostics.histogram.cli_histogram"

BASE_HIST = {
    "run": True,
    "variables": ["2t"],
    "formulae": [],
    "bins": 50,
    "weighted": True,
    "density": True,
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
    args = parse_arguments(["--model", "IFS", "--nworkers", "4"])
    assert args.model == "IFS"
    assert args.nworkers == 4
    assert args.catalog is None

    with pytest.raises(SystemExit):
        parse_arguments(["--help"])


# ======================================================================
# CLI execution flow (main)
# ======================================================================
class TestMainExecutionFlow:
    """Test main() execution flow with mocked Histogram and PlotHistogram."""

    @pytest.fixture
    def mock_hist(self, mocker):
        """
        Patch Histogram and PlotHistogram at the CLI module path.
        Returns (mock_hist_cls, mock_plot_cls).
        """
        mock_hist_cls = mocker.patch(f"{CLI_MODULE}.Histogram")
        mock_plot_cls = mocker.patch(f"{CLI_MODULE}.PlotHistogram")
        return mock_hist_cls, mock_plot_cls

    def test_diagnostic_disabled_skips_processing(self, build_config, mock_cluster, mock_hist):
        """When run=False, no Histogram instance should be created."""
        mock_hist_cls, mock_plot_cls = mock_hist
        config_file = build_config({"histogram": {"run": False}})

        main(["--config", config_file, "--loglevel", "WARNING"])

        mock_hist_cls.assert_not_called()
        mock_plot_cls.assert_not_called()

    def test_full_pipeline_with_variables_and_formulae(self, build_config, mock_cluster, mock_hist):
        """
        Verify the full execution flow: Histogram is created for each
        (variable, dataset/reference) pair, run() is called, and
        PlotHistogram.run is invoked once per variable.
        """
        mock_hist_cls, mock_plot_cls = mock_hist
        mock_hist_instance = mock_hist_cls.return_value
        config_file = build_config(
            {
                "histogram": {
                    **BASE_HIST,
                    "variables": ["2t"],
                    "formulae": ["net_toa"],
                },
            }
        )

        main(["--config", config_file, "--loglevel", "WARNING"])

        # 2 vars * (1 dataset + 1 reference) = 4 Histogram instantiations
        assert mock_hist_cls.call_count == 4
        assert mock_hist_instance.run.call_count == 4

        # First run is for the first dataset of '2t' (formula=False)
        first_run = mock_hist_instance.run.call_args_list[0]
        assert first_run.kwargs["var"] == "2t"
        assert first_run.kwargs["formula"] is False

        # Third run is for the first dataset of 'net_toa' (formula=True)
        third_run = mock_hist_instance.run.call_args_list[2]
        assert third_run.kwargs["var"] == "net_toa"
        assert third_run.kwargs["formula"] is True

        # PlotHistogram created once per variable
        assert mock_plot_cls.call_count == 2
        assert mock_plot_cls.return_value.run.call_count == 2

    def test_dict_variable_uses_embedded_config(self, build_config, mock_cluster, mock_hist):
        """When a variable is a dict (not a string), its fields flow into Histogram kwargs."""
        mock_hist_cls, _ = mock_hist
        config_file = build_config(
            {
                "histogram": {
                    **BASE_HIST,
                    "variables": [{"name": "2t", "units": "K", "long_name": "Temperature"}],
                },
            }
        )

        main(["--config", config_file, "--loglevel", "WARNING"])

        # dataset + reference call for the single variable
        assert mock_hist_cls.call_count == 2
        first_run = mock_hist_cls.return_value.run.call_args_list[0]
        assert first_run.kwargs["var"] == "2t"
        assert first_run.kwargs["units"] == "K"
        assert first_run.kwargs["long_name"] == "Temperature"

    def test_failing_dataset_is_skipped(self, build_config, mock_cluster, mock_hist):
        """A failing dataset is skipped: the other dataset and the reference are still plotted."""
        mock_hist_cls, mock_plot_cls = mock_hist
        # first dataset, second dataset, reference
        mock_hist_cls.return_value.run.side_effect = [RuntimeError("boom"), None, None]
        config_file = build_config(
            {"histogram": BASE_HIST},
            datasets=[
                {"catalog": "c1", "model": "M1", "exp": "e1", "source": "s1"},
                {"catalog": "c2", "model": "M2", "exp": "e2", "source": "s2"},
            ],
        )

        main(["--config", config_file, "--loglevel", "WARNING"])

        assert len(mock_plot_cls.call_args.kwargs["data"]) == 1
        assert mock_plot_cls.call_args.kwargs["ref_data"] is not None

    def test_failing_reference_is_left_out(self, build_config, mock_cluster, mock_hist):
        """A failing reference is left out: the dataset is plotted without it."""
        mock_hist_cls, mock_plot_cls = mock_hist
        # dataset, reference
        mock_hist_cls.return_value.run.side_effect = [None, RuntimeError("boom")]
        config_file = build_config({"histogram": BASE_HIST})

        main(["--config", config_file, "--loglevel", "WARNING"])

        assert mock_plot_cls.call_args.kwargs["ref_data"] is None
        mock_plot_cls.return_value.run.assert_called_once()

    def test_all_datasets_failing_skip_the_plot(self, build_config, mock_cluster, mock_hist):
        """When every dataset fails, the reference is not computed and nothing is plotted."""
        mock_hist_cls, mock_plot_cls = mock_hist
        mock_hist_cls.return_value.run.side_effect = RuntimeError("boom")
        config_file = build_config({"histogram": BASE_HIST})

        main(["--config", config_file, "--loglevel", "WARNING"])

        mock_hist_cls.return_value.run.assert_called_once()  # the dataset only, not the reference
        mock_plot_cls.assert_not_called()

    @pytest.mark.parametrize(
        "output, runs, saves, loads",
        [
            ({}, True, True, True),  # compute, save and plot from the file just written
            ({"save_netcdf": False}, True, False, False),  # compute and plot from memory only
            ({"plot_only": True}, False, None, True),  # no evaluation, plot from a previous file
        ],
    )
    def test_plot_only_and_save_netcdf(self, build_config, mock_cluster, mock_hist, output, runs, saves, loads):
        """plot_only skips the evaluation, save_netcdf only decides whether the results are written."""
        mock_hist_cls, mock_plot_cls = mock_hist
        mock_hist_instance = mock_hist_cls.return_value
        config_file = build_config({"histogram": BASE_HIST}, output_overrides=output)

        main(["--config", config_file, "--loglevel", "WARNING"])

        # 1 dataset + 1 reference
        assert mock_hist_instance.run.call_count == (2 if runs else 0)
        for call in mock_hist_instance.run.call_args_list:
            assert call.kwargs["save_netcdf"] is saves
        # Loading unsaved results would replace them with an older file on disk
        assert mock_hist_instance.load.call_count == (2 if loads else 0)
        for call in mock_hist_instance.load.call_args_list:
            # Only a plot only run expects the files: after a run the results are in memory anyway
            assert call.kwargs["expect_netcdf"] is output.get("plot_only", False)
        mock_plot_cls.assert_called_once()

    def test_plot_only_without_results(self, build_config, mock_cluster, mock_hist):
        """With no file to plot from, the plot is skipped instead of failing."""
        mock_hist_cls, mock_plot_cls = mock_hist
        mock_hist_cls.return_value.histogram_data = None
        config_file = build_config({"histogram": BASE_HIST}, output_overrides={"plot_only": True})

        main(["--config", config_file, "--loglevel", "WARNING"])

        mock_plot_cls.assert_not_called()
