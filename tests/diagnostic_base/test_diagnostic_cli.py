"""Tests for DiagnosticCLI base class."""

import io
import logging
import os
from types import SimpleNamespace

import pytest

from aqua.core.exceptions import NoDataError, NotEnoughDataError
from aqua.core.logger import CustomLogColors
from aqua.core.util import dump_yaml
from aqua.diagnostics.base.cli_base import DiagnosticCLI


@pytest.fixture
def mock_config_yaml(tmp_path):
    """Create a minimal mock YAML config file for testing."""
    config = {
        "datasets": [
            {
                "catalog": "test-catalog",
                "model": "TestModel",
                "exp": "test-exp",
                "source": "test-source",
                "reader_kwargs": {"chunks": {"time": 1}},
            }
        ],
        "references": [
            {
                "catalog": "ref-catalog",
                "model": "RefModel",
                "exp": "ref-exp",
                "source": "ref-source",
                "reader_kwargs": {"chunks": {"time": 1}},
            }
        ],
        "output": {
            "outputdir": os.path.join(str(tmp_path), "output"),
            "overwrite": False,
            "save_format": ["pdf"],
            "save_netcdf": True,
            "dpi": 150,
            # DEPRECATED
            # "create_catalog_entry": True,
        },
        "setup": {
            "loglevel": "DEBUG",
        },
    }

    config_file = os.path.join(str(tmp_path), "test_config.yaml")
    dump_yaml(outfile=config_file, cfg=config)
    return config_file


@pytest.fixture
def mock_args():
    """Create mock command-line arguments."""
    return SimpleNamespace(
        loglevel="INFO",
        catalog=None,
        model=None,
        exp=None,
        source=None,
        realization=None,
        config=None,
        nworkers=None,
        cluster=None,
        regrid=None,
        outputdir=None,
        startdate=None,
        enddate=None,
    )


@pytest.mark.aqua
class TestDiagnosticCLI:
    """Tests for DiagnosticCLI class."""

    def test_init_creates_instance(self, mock_args):
        """Test that DiagnosticCLI can be instantiated."""
        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        assert cli.args == mock_args
        assert cli.diagnostic_name == "test_diagnostic"
        assert cli.default_config == "config_test.yaml"
        assert cli.log_name == "Test_diagnostic CLI"
        assert cli.logger is None  # Not initialized yet

    def test_setup_logging(self, mock_args):
        """Test that _setup_logging initializes logger correctly."""
        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        cli._setup_logging()

        assert cli.logger is not None
        assert cli.loglevel == "INFO"

    def test_setup_logging_uses_config_loglevel(self, mock_args, mock_config_yaml):
        """Test that setup.loglevel from YAML is used when CLI loglevel is not set."""
        mock_args.config = str(mock_config_yaml)
        mock_args.loglevel = None

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")
        cli._load_config()
        cli._setup_logging()

        assert cli.loglevel == "DEBUG"

    def test_extract_options_from_config(self, mock_args, mock_config_yaml, tmp_path):
        """Test that _extract_options correctly extracts settings from config."""
        mock_args.config = str(mock_config_yaml)

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        # Load config, then setup logging
        cli._load_config()
        cli._setup_logging()
        cli._extract_options()

        # Verify extracted options match the mock config
        assert cli.outputdir == str(tmp_path / "output")
        assert cli.overwrite is False
        assert cli.save_format == ["pdf"]
        assert cli.save_netcdf is True
        assert cli.dpi == 150
        # DEPRECATED
        # assert cli.create_catalog_entry is True

    def test_load_config_merges_realization_into_first_dataset(self, mock_args, mock_config_yaml):
        """Test that realization is merged with the first dataset Reader kwargs."""
        mock_args.config = str(mock_config_yaml)
        mock_args.realization = "r1i1p1f1"

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")
        cli._load_config()

        assert cli.config_dict["datasets"][0]["reader_kwargs"] == {
            "chunks": {"time": 1},
            "realization": "r1i1p1f1",
        }
        assert cli.config_dict["references"][0]["reader_kwargs"] == {
            "chunks": {"time": 1},
        }

    def test_dataset_args_returns_correct_mapping(self, mock_args):
        """Test that dataset_args extracts correct dataset arguments."""
        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        # Set a regrid value
        cli.regrid = "r100"

        dataset = {
            "catalog": "my-catalog",
            "model": "MyModel",
            "exp": "historical",
            "source": "CMIP6",
            "startdate": "2000-01-01",
            "enddate": "2010-12-31",
        }

        result = cli.dataset_args(dataset)

        assert result["catalog"] == "my-catalog"
        assert result["model"] == "MyModel"
        assert result["exp"] == "historical"
        assert result["source"] == "CMIP6"
        assert result["regrid"] == "r100"
        assert result["startdate"] == "2000-01-01"
        assert result["enddate"] == "2010-12-31"
        assert "reader_kwargs" not in result

        result = cli.reference_args(dataset)

        assert result["catalog"] == "my-catalog"
        assert result["model"] == "MyModel"
        assert result["exp"] == "historical"
        assert result["source"] == "CMIP6"
        assert result["regrid"] is None  # reference doesn't have regrid specified
        assert result["startdate"] == "2000-01-01"  # Takes from dataset itself
        assert result["enddate"] == "2010-12-31"  # Takes from dataset itself
        assert "reader_kwargs" not in result

    def test_dataset_args_uses_defaults(self, mock_args):
        """Test that dataset_args uses defaults for missing keys."""
        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        cli.regrid = "r200"

        dataset = {"catalog": "my-catalog", "model": "MyModel", "exp": "historical", "source": "CMIP6"}

        result = cli.dataset_args(dataset)

        assert result["regrid"] == "r200"  # From cli.regrid
        assert result["startdate"] is None
        assert result["enddate"] is None

    def test_prepare_method_chaining(self, mock_args, mock_config_yaml):
        """Test that prepare() enables method chaining."""
        mock_args.config = str(mock_config_yaml)

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        result = cli.prepare()

        assert result is cli
        assert cli.logger is not None
        assert cli.config_dict is not None

    def test_prepare_with_overrides(self, mock_args, mock_config_yaml):
        """Test that prepare() applies overrides correctly."""
        mock_args.config = str(mock_config_yaml)

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        cli.prepare(save_format=["png"], dpi=600)

        assert cli.save_format == ["png"]  # Overridden
        assert cli.dpi == 600  # Overridden
        assert cli.save_netcdf is True  # Not overridden, from config

    def test_custom_log_name(self, mock_args):
        """Test that custom log_name is used."""
        cli = DiagnosticCLI(
            args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml", log_name="CustomLogger"
        )

        assert cli.log_name == "CustomLogger"

    def test_extract_options_with_regrid_from_args(self, mock_args, mock_config_yaml):
        """Test that regrid from CLI args is correctly extracted."""
        mock_args.config = str(mock_config_yaml)
        mock_args.regrid = "r250"

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        cli._load_config()
        cli._setup_logging()
        cli._extract_options()

        assert cli.regrid == "r250"

    def test_extract_options_with_outputdir_from_args(self, mock_args, mock_config_yaml, tmp_path):
        """Test that outputdir from CLI args overrides config."""
        mock_args.config = str(mock_config_yaml)
        custom_output = str(tmp_path / "custom_output")
        mock_args.outputdir = custom_output

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        cli._load_config()
        cli._setup_logging()
        cli._extract_options()

        # The outputdir from args should override the config
        assert cli.outputdir == custom_output

    def test_dataset_args_with_regrid_from_args(self, mock_args, mock_config_yaml):
        """Test that dataset_args uses regrid from CLI args."""
        mock_args.config = str(mock_config_yaml)
        mock_args.regrid = "r300"

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        cli._load_config()
        cli._setup_logging()
        cli._extract_options()

        dataset = {"catalog": "test-catalog", "model": "TestModel", "exp": "test-exp", "source": "test-source"}

        result = cli.dataset_args(dataset)

        # Should use regrid from args
        assert result["regrid"] == "r300"

    def test_dataset_args_with_startdate_enddate(self, mock_args):
        """Test that dataset_args correctly handles startdate and enddate."""
        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        dataset = {
            "catalog": "test-catalog",
            "model": "TestModel",
            "exp": "test-exp",
            "source": "test-source",
            "startdate": "2015-01-01",
            "enddate": "2020-12-31",
        }

        result = cli.dataset_args(dataset)

        assert result["startdate"] == "2015-01-01"
        assert result["enddate"] == "2020-12-31"

    def test_full_workflow_with_cli_args(self, mock_args, mock_config_yaml, tmp_path):
        """Test complete workflow with various CLI arguments passed."""
        # Setup CLI args with specific values
        mock_args.config = str(mock_config_yaml)
        mock_args.regrid = "r400"
        mock_args.realization = "r2i1p1f1"
        mock_args.outputdir = str(tmp_path / "test_output")
        mock_args.loglevel = "DEBUG"

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        # Run the full prepare workflow
        cli.prepare()

        # Verify all args are correctly applied
        assert cli.loglevel == "DEBUG"
        assert cli.regrid == "r400"
        assert cli.config_dict["datasets"][0]["reader_kwargs"] == {
            "chunks": {"time": 1},
            "realization": "r2i1p1f1",
        }
        assert cli.outputdir == str(tmp_path / "test_output")

        # Test dataset_args with the prepared CLI
        dataset = {
            "catalog": "test-catalog",
            "model": "TestModel",
            "exp": "test-exp",
            "source": "test-source",
            "startdate": "2018-06-01",
            "enddate": "2019-05-31",
        }

        result = cli.dataset_args(dataset)

        assert result["regrid"] == "r400"  # From args
        assert result["startdate"] == "2018-06-01"
        assert result["enddate"] == "2019-05-31"

    def test_dataset_regrid_override(self, mock_args, mock_config_yaml):
        """Test that dataset-specific regrid overrides CLI regrid."""
        mock_args.config = str(mock_config_yaml)
        mock_args.regrid = "r100"

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        cli._load_config()
        cli._setup_logging()
        cli._extract_options()

        # Dataset with its own regrid specification
        dataset = {
            "catalog": "test-catalog",
            "model": "TestModel",
            "exp": "test-exp",
            "source": "test-source",
            "regrid": "r500",  # Dataset-specific regrid
        }

        result = cli.dataset_args(dataset)

        # Dataset regrid should override CLI regrid
        assert result["regrid"] == "r500"

    def test_merge_config_with_cli_args(self, mock_args, mock_config_yaml):
        """Test that CLI args override first dataset in config."""
        mock_args.config = str(mock_config_yaml)
        mock_args.catalog = "override-catalog"
        mock_args.model = "OverrideModel"
        mock_args.exp = "override-exp"
        mock_args.source = "override-source"

        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")

        cli._load_config()
        cli._setup_logging()

        # Check that first dataset in config was overridden
        first_dataset = cli.config_dict["datasets"][0]
        assert first_dataset["catalog"] == "override-catalog"
        assert first_dataset["model"] == "OverrideModel"
        assert first_dataset["exp"] == "override-exp"
        assert first_dataset["source"] == "override-source"

    @pytest.mark.parametrize(
        "error, traceback",
        [
            (NoDataError("no data"), False),
            (NotEnoughDataError("too short"), False),
            (ValueError("boom"), True),
            (KeyError("boom"), True),
        ],
    )
    def test_log_failure(self, mock_args, error, traceback):
        """Every failure is an error: expected data errors without traceback, any other exception with its traceback."""
        cli = DiagnosticCLI(args=mock_args, diagnostic_name="test_diagnostic", default_config="config_test.yaml")
        cli._setup_logging()

        # Same formatter as the AQUA loggers, whose output is scanned by the aqua analysis report
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(CustomLogColors())
        cli.logger.addHandler(handler)
        try:
            try:
                raise error
            except Exception as e:
                cli.log_failure(e, "variable %s in region %s", "2t", "global")
        finally:
            cli.logger.removeHandler(handler)

        output = stream.getvalue()
        assert f"{'ERROR':<8} -> Skipping variable 2t in region global: {type(error).__name__}: {error}" in output
        assert ("Traceback (most recent call last):" in output) is traceback


def test_deprecated_rebuild_output_option():
    """`output.rebuild` is still read as `overwrite`, unless `overwrite` is set."""
    from aqua.diagnostics.base.util import get_overwrite

    assert get_overwrite({}) is True
    assert get_overwrite({"overwrite": False}) is False
    assert get_overwrite({"rebuild": False}) is False
    assert get_overwrite({"rebuild": False, "overwrite": True}) is True
