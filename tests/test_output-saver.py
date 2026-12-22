import os
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest
import xarray as xr

from aqua.core.default import DEFAULT_FIGURE_WIDTH
from aqua.core.util import figure_size
from aqua.diagnostics.base import OutputSaver
from tests.shared_constants import DPI, LOGLEVEL


# Fixture for OutputSaver instance
@pytest.fixture
def output_saver(tmp_path):
    def _factory(**overrides):
        default_args = {
            "diagnostic": "dummy",
            "model": "IFS-NEMO",
            "exp": "historical",
            "catalog": "ci",
            "outputdir": tmp_path,
            "loglevel": LOGLEVEL,
        }
        default_args.update(overrides)
        return OutputSaver(**default_args)

    return _factory


@pytest.fixture
def base_saver(output_saver):
    return output_saver()


@pytest.mark.aqua
def test_generate_name(base_saver, output_saver):
    """Test the generation of output filenames with and without additional parameters."""
    # Test filename generation without additional parameters

    filename = base_saver.generate_name(diagnostic_product="mean")
    assert filename == "dummy.mean.ci.IFS-NEMO.historical.r1"

    # Test with generic multimodel keyword
    extra_keys = {"var": "tprate"}
    saver = output_saver(model="multimodel")
    filename = saver.generate_name(diagnostic_product="mean", extra_keys=extra_keys)
    assert filename == "dummy.mean.multimodel.tprate"

    # Test with multiple references
    extra_keys = {"var": "tprate", "region": "indian_ocean"}
    saver = output_saver(model="IFS-NEMO", realization=2, model_ref=["ERA5", "CERES"])
    filename = saver.generate_name(diagnostic_product="mean", extra_keys=extra_keys)
    assert filename == "dummy.mean.ci.IFS-NEMO.historical.r2.multiref.tprate.indian_ocean"

    # Test with multiple models
    extra_keys = {"var": "tprate", "region": "indian_ocean"}
    saver = output_saver(catalog=["ci", "ci"], model=["IFS-NEMO", "ICON"], exp=["hist-1990", "hist-1990"], model_ref="ERA5")
    filename = saver.generate_name(diagnostic_product="mean", extra_keys=extra_keys)
    assert filename == "dummy.mean.multimodel.ERA5.tprate.indian_ocean"

    # Test with multiple models
    extra_keys = {"var": "tprate", "region": "indian_ocean"}
    saver = output_saver(catalog=["ci"], model=["IFS-NEMO"], exp=["historical"], model_ref=["ERA5"])
    filename = saver.generate_name(diagnostic_product="mean", extra_keys=extra_keys)
    assert filename == "dummy.mean.ci.IFS-NEMO.historical.r1.ERA5.tprate.indian_ocean"

    with pytest.raises(ValueError):
        # Test with invalid model type
        saver = output_saver(model=["IFS-NEMO", "ICON"])
        saver.generate_name(diagnostic_product="mean")

    with pytest.raises(ValueError):
        # Test with invalid model type
        saver = output_saver(model=["IFS-NEMO", "ICON"], catalog=["ci", "ci"], exp=["hist-1990"])
        saver.generate_name(diagnostic_product="mean")


@pytest.mark.aqua
def test_internal_function(base_saver):
    """Test internal functions of OutputSaver."""
    saver = base_saver

    # Test cases per unpack_list
    assert saver.unpack_list(["item"]) == "item"
    assert saver.unpack_list(["a", "b"]) == ["a", "b"]
    assert saver.unpack_list(None) is None
    assert saver.unpack_list([]) is None


@pytest.mark.aqua
def test_save_netcdf(base_saver, tmp_path):
    """Test saving a netCDF file."""
    # Create a simple xarray dataset
    data = xr.Dataset({"data": (("x", "y"), [[1, 2], [3, 4]])})

    extra_keys = {"var": "tprate"}
    base_saver.save_netcdf(dataset=data, diagnostic_product="mean", extra_keys=extra_keys)
    nc = os.path.join(tmp_path, "netcdf", "dummy.mean.ci.IFS-NEMO.historical.r1.tprate.nc")
    assert os.path.exists(nc)

    old_mtime = Path(nc).stat().st_mtime
    base_saver.save_netcdf(dataset=data, diagnostic_product="mean", overwrite=False)
    new_mtime = Path(nc).stat().st_mtime
    assert new_mtime == old_mtime


@pytest.mark.aqua
def test_load_netcdf_roundtrip(base_saver, tmp_path):
    """A Dataset written by save_netcdf is found again by load_netcdf with the same keys."""
    data = xr.Dataset({"data": (("x", "y"), [[1, 2], [3, 4]])})
    extra_keys = {"var": "tprate"}

    base_saver.save_netcdf(dataset=data, diagnostic_product="mean", extra_keys=extra_keys)
    loaded = base_saver.load_netcdf(diagnostic_product="mean", extra_keys=extra_keys)

    assert isinstance(loaded, xr.Dataset)
    xr.testing.assert_allclose(loaded["data"], data["data"])
    # Metadata written at save time is available again without re-running the diagnostic
    assert loaded.attrs["model"] == "IFS-NEMO"
    assert loaded.attrs["var"] == "tprate"


@pytest.mark.aqua
@pytest.mark.parametrize("std, prefix", [(False, "AQUA_"), (True, "AQUA_std_")])
def test_load_netcdf_date_match(base_saver, std, prefix):
    """Requested dates must match the file metadata, whatever the format; a standard deviation has its own dates."""
    data = xr.Dataset({"data": ("x", [1, 2])})
    metadata = {prefix + "startdate": "1991-01-01", prefix + "enddate": "1992-12-31T00:00:00"}
    base_saver.save_netcdf(dataset=data, diagnostic_product="mean", metadata=metadata)

    loaded = base_saver.load_netcdf(diagnostic_product="mean", startdate="19910101", enddate="1992-12-31", std=std)
    assert isinstance(loaded, xr.Dataset)

    assert base_saver.load_netcdf(diagnostic_product="mean", startdate="1992-01-01", std=std) is None
    assert base_saver.load_netcdf(diagnostic_product="mean", enddate="1991-12-31", std=std) is None
    assert base_saver.load_netcdf(diagnostic_product="mean", startdate="1991-01-01", std=not std) is None

    # Each boundary can be checked independently.
    assert isinstance(base_saver.load_netcdf(diagnostic_product="mean", startdate="1991-01-01", std=std), xr.Dataset)
    assert isinstance(base_saver.load_netcdf(diagnostic_product="mean", enddate="1992-12-31", std=std), xr.Dataset)


@pytest.mark.aqua
def test_load_netcdf_date_match_requires_metadata(base_saver):
    """A requested date cannot match a file that has no corresponding date metadata."""
    base_saver.save_netcdf(dataset=xr.Dataset({"data": ("x", [1, 2])}), diagnostic_product="mean")

    assert base_saver.load_netcdf(diagnostic_product="mean", startdate="1991-01-01") is None
    assert base_saver.load_netcdf(diagnostic_product="mean", enddate="1992-12-31") is None


@pytest.mark.aqua
def test_load_netcdf_date_match_on_variable(base_saver):
    """A file written from a DataArray, as LatLonProfiles does, keeps the dates on its variable: they are checked there."""
    filepath = base_saver._build_filepath(diagnostic_product="mean", file_format="nc")
    os.makedirs(os.path.dirname(filepath))
    xr.DataArray([1, 2], dims="x", name="data", attrs={"AQUA_startdate": "1991-01-01"}).to_netcdf(filepath)

    assert isinstance(base_saver.load_netcdf(diagnostic_product="mean", startdate="1991-01-01"), xr.Dataset)
    assert base_saver.load_netcdf(diagnostic_product="mean", startdate="1992-01-01") is None


@pytest.mark.aqua
def test_load_netcdf_missing_file(base_saver, tmp_path):
    """A missing file is not an error: None is returned and no output folder is created."""
    assert base_saver.load_netcdf(diagnostic_product="mean") is None
    assert not os.path.exists(os.path.join(tmp_path, "netcdf"))

    # Keys that do not match the ones used at save time address a different, non existing file
    base_saver.save_netcdf(
        dataset=xr.Dataset({"data": ("x", [1, 2])}), diagnostic_product="mean", extra_keys={"var": "tprate"}
    )
    assert base_saver.load_netcdf(diagnostic_product="mean", extra_keys={"var": "2t"}) is None


@pytest.mark.aqua
def test_load_netcdf_expect_netcdf(base_saver):
    """With expect_netcdf a missing or discarded file is an error, a successful load is not."""
    base_saver.save_netcdf(dataset=xr.Dataset({"data": ("x", [1, 2])}), diagnostic_product="mean")

    # AQUA loggers do not propagate, so caplog cannot see them: spy on the logger instead
    with patch.object(base_saver.logger, "error") as error:
        base_saver.load_netcdf(diagnostic_product="mean", expect_netcdf=True)
        error.assert_not_called()

        base_saver.load_netcdf(diagnostic_product="mean", startdate="1991-01-01", expect_netcdf=True)
        base_saver.load_netcdf(diagnostic_product="other", expect_netcdf=True)
        assert error.call_count == 2


@pytest.mark.aqua
def test_load_netcdf_as_dataarray(base_saver):
    """A DataArray saved with to_dataset() comes back with its attributes, as needed by the plot classes."""
    data = xr.DataArray([1.0, 2.0], dims=["lat"], name="tprate")
    data.attrs.update({"units": "mm/day", "AQUA_model": "IFS-NEMO", "AQUA_region": "tropics"})

    base_saver.save_netcdf(dataset=data.to_dataset(), diagnostic_product="mean")
    loaded = base_saver.load_netcdf(diagnostic_product="mean", as_dataarray=True)

    assert isinstance(loaded, xr.DataArray)
    assert loaded.name == "tprate"
    assert loaded.attrs["units"] == "mm/day"
    assert loaded.attrs["AQUA_model"] == "IFS-NEMO"
    assert loaded.attrs["AQUA_region"] == "tropics"

    # Keep the original positional argument order: diagnostic_product, extra_keys, as_dataarray.
    positional_loaded = base_saver.load_netcdf("mean", None, True)
    assert isinstance(positional_loaded, xr.DataArray)


@pytest.mark.aqua
def test_load_netcdf_as_dataarray_merges_dataset_attrs(base_saver):
    """Dataset level metadata is merged down into the DataArray, variable attributes win."""
    data = xr.Dataset({"tprate": ("lat", [1.0, 2.0])})
    data["tprate"].attrs.update({"units": "mm/day", "model": "variable-wins"})

    base_saver.save_netcdf(dataset=data, diagnostic_product="mean")
    loaded = base_saver.load_netcdf(diagnostic_product="mean", as_dataarray=True)

    # 'diagnostic' only exists at dataset level, 'model' exists on both
    assert loaded.attrs["diagnostic"] == "dummy"
    assert loaded.attrs["model"] == "variable-wins"
    assert loaded.attrs["units"] == "mm/day"


@pytest.mark.aqua
def test_load_netcdf_as_dataarray_multiple_variables(base_saver):
    """Asking for a DataArray from a multi variable file is a caller error, not a silent miss."""
    data = xr.Dataset({"tprate": ("lat", [1.0, 2.0]), "2t": ("lat", [3.0, 4.0])})
    base_saver.save_netcdf(dataset=data, diagnostic_product="mean")

    with pytest.raises(ValueError, match="expected a single data variable"):
        base_saver.load_netcdf(diagnostic_product="mean", as_dataarray=True)


@pytest.mark.aqua
def test_save_netcdf_rejects_dataarray(base_saver, tmp_path):
    """Only a Dataset can be saved: anything else is an error, and no output folder is created."""
    data = xr.DataArray([1.0, 2.0], dims=["lat"], name="tprate")

    with pytest.raises(TypeError, match="to_dataset"):
        base_saver.save_netcdf(dataset=data, diagnostic_product="mean")

    assert not os.path.exists(os.path.join(tmp_path, "netcdf"))


@pytest.mark.aqua
def test_save_netcdf_aqua_attrs_at_dataset_level(base_saver):
    """A plain to_dataset() is enough: the dates end up where load_netcdf looks for them."""
    data = xr.DataArray([1.0, 2.0], dims=["lat"], name="tprate")
    data.attrs.update({"units": "mm/day", "AQUA_startdate": "1991-01-01", "AQUA_enddate": "1992-12-31"})

    filepath = base_saver.save_netcdf(dataset=data.to_dataset(), diagnostic_product="mean")

    with xr.open_dataset(filepath) as saved:
        assert saved.attrs["AQUA_startdate"] == "1991-01-01"
        # Only the AQUA_ attributes move up: the units still belong to the variable alone
        assert "units" not in saved.attrs
        assert saved["tprate"].attrs["units"] == "mm/day"

    loaded = base_saver.load_netcdf(diagnostic_product="mean", as_dataarray=True, startdate="1991-01-01", enddate="1992-12-31")
    assert isinstance(loaded, xr.DataArray)
    assert base_saver.load_netcdf(diagnostic_product="mean", as_dataarray=True, startdate="1992-01-01") is None


@pytest.mark.aqua
def test_save_netcdf_several_variables_keep_their_attrs(base_saver):
    """With more variables the AQUA_ attributes can differ, so none of them is taken as valid for all."""
    data = xr.Dataset({"arctic": ("x", [1, 2]), "antarctic": ("x", [3, 4])})
    data["arctic"].attrs["AQUA_region"] = "Arctic"
    data["antarctic"].attrs["AQUA_region"] = "Antarctic"

    filepath = base_saver.save_netcdf(dataset=data, diagnostic_product="mean")

    with xr.open_dataset(filepath) as saved:
        assert "AQUA_region" not in saved.attrs
        assert saved["arctic"].attrs["AQUA_region"] == "Arctic"


@pytest.mark.aqua
def test_save_figure_single_and_multiple_formats(base_saver, tmp_path):
    """Test saving figures using save_figure with single and multiple formats."""

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    extra_keys = {"var": "tprate"}

    # Single format
    base_saver.save_figure(fig=fig, diagnostic_product="mean", extra_keys=extra_keys, extension="png", dpi=DPI)
    png = os.path.join(tmp_path, "png", "dummy.mean.ci.IFS-NEMO.historical.r1.tprate.png")
    assert os.path.exists(png)

    old_mtime = Path(png).stat().st_mtime
    base_saver.save_figure(
        fig=fig, diagnostic_product="mean", extra_keys=extra_keys, extension="png", dpi=DPI, overwrite=False
    )
    new_mtime = Path(png).stat().st_mtime
    assert new_mtime == old_mtime

    # Multiple formats
    base_saver.save_figure(fig=fig, diagnostic_product="mean", extra_keys=extra_keys, extension=["png", "pdf"], dpi=DPI)
    pdf = os.path.join(tmp_path, "pdf", "dummy.mean.ci.IFS-NEMO.historical.r1.tprate.pdf")
    assert os.path.exists(pdf)


@pytest.mark.aqua
def test_save_figure_fixed_width(base_saver, tmp_path):
    """Figures with the common width are saved exactly that wide, wider (with a warning) if the content sticks out."""
    fig, _ = plt.subplots(figsize=figure_size(0.5))
    base_saver.save_figure(fig=fig, diagnostic_product="width", extension="png", dpi=DPI)
    image = plt.imread(os.path.join(tmp_path, "png", "dummy.width.ci.IFS-NEMO.historical.r1.png"))
    assert image.shape[1] == pytest.approx(DEFAULT_FIGURE_WIDTH * DPI, abs=1)  # with "tight" it would be narrower

    fig.text(1.02, 0.5, "outside the figure")
    # AQUA loggers do not propagate, so caplog cannot see them: spy on the logger instead
    with patch.object(base_saver.logger, "warning") as warning:
        assert base_saver._fixed_width_bbox(fig).width > DEFAULT_FIGURE_WIDTH
    warning.assert_called_once()
    plt.close(fig)


# @pytest.mark.aqua
# def test_create_catalog_entry_new_entry(base_saver, tmp_path):
#     """Test creating a new catalog entry when none exists."""

#     mock_config_locator = MagicMock()
#     mock_config_locator.configdir = str(tmp_path)
#     mock_catalog_file = {"sources": {}}

#     with (
#         patch("aqua.diagnostics.base.output_saver.ConfigLocator", return_value=mock_config_locator),
#         patch("aqua.diagnostics.base.output_saver.load_yaml", return_value=mock_catalog_file),
#         patch("aqua.diagnostics.base.output_saver.dump_yaml") as mock_dump_yaml,
#         patch("aqua.diagnostics.base.output_saver.replace_intake_vars", return_value="/mocked/path/data.nc"),
#     ):
#         (tmp_path / "catalogs" / "ci" / "catalog" / "IFS-NEMO").mkdir(parents=True, exist_ok=True)

#         result = base_saver._create_catalog_entry("/test/path/data.nc", {"diagnostic_product": "mean"})

#         assert result["driver"] == "netcdf"
#         assert result["args"]["urlpath"] == "/mocked/path/data.nc"
#         mock_dump_yaml.assert_called_once()


# @pytest.mark.aqua
# def test_create_catalog_entry_existing_entry(base_saver, tmp_path, monkeypatch):
#     """Test updating an existing catalog entry."""

#     mock_config_locator = MagicMock()
#     mock_config_locator.configdir = str(tmp_path)
#     existing_catblock = {
#         "driver": "netcdf",
#         "description": "Existing",
#         "args": {"urlpath": "/old/path/data.nc", "chunks": {"time": 1}},
#         "metadata": {"source_grid_name": "lon-lat"},
#     }
#     mock_catalog_file = {"sources": {"aqua-dummy-mean": existing_catblock}}

#     with (
#         patch("aqua.diagnostics.base.output_saver.ConfigLocator", return_value=mock_config_locator),
#         patch("aqua.diagnostics.base.output_saver.load_yaml", return_value=mock_catalog_file),
#         patch("aqua.diagnostics.base.output_saver.dump_yaml") as mock_dump_yaml,
#         patch("aqua.diagnostics.base.output_saver.replace_intake_vars", return_value="/new/path/data.nc"),
#     ):
#         (tmp_path / "catalogs" / "ci" / "catalog" / "IFS-NEMO").mkdir(parents=True, exist_ok=True)

#         result = base_saver._create_catalog_entry("/test/path/data.nc", {"diagnostic_product": "mean"})

#         assert result["args"]["urlpath"] == "/new/path/data.nc"
#         assert result["args"]["xarray_kwargs"]["decode_times"] is True
#         assert result["args"]["chunks"] == {"time": 1}
#         mock_dump_yaml.assert_called_once()


# @pytest.mark.aqua
# def test_create_catalog_entry_with_variables(base_saver, tmp_path):
#     """Test creating catalog entry with jinja and wildcard variable replacements."""

#     mock_config_locator = MagicMock()
#     mock_config_locator.configdir = str(tmp_path)
#     mock_catalog_file = {"sources": {}}

#     with (
#         patch("aqua.diagnostics.base.output_saver.ConfigLocator", return_value=mock_config_locator),
#         patch("aqua.diagnostics.base.output_saver.load_yaml", return_value=mock_catalog_file),
#         patch("aqua.diagnostics.base.output_saver.dump_yaml") as mock_dump_yaml,
#         patch("aqua.diagnostics.base.output_saver.replace_urlpath_jinja") as mock_replace_jinja,
#         patch("aqua.diagnostics.base.output_saver.replace_urlpath_wildcard") as mock_replace_wildcard,
#         patch("aqua.diagnostics.base.output_saver.replace_intake_vars", return_value="/mocked/path/data.nc"),
#     ):
#         (tmp_path / "catalogs" / "ci" / "catalog" / "IFS-NEMO").mkdir(parents=True, exist_ok=True)

#         metadata = {"diagnostic_product": "mean", "region": "global", "realization": "r1"}
#         filepath = "/test/path/data.nc"

#         # Mock return values
#         mock_replace_jinja.return_value = {
#             "driver": "netcdf",
#             "description": "AQUA dummy data for mean",
#             "args": {"urlpath": "/mocked/path/data.nc", "chunks": {}},
#             "metadata": {"source_grid_name": False},
#         }
#         mock_replace_wildcard.return_value = mock_replace_jinja.return_value

#         _ = base_saver._create_catalog_entry(filepath, metadata, jinjalist=["region"], wildcardlist=["realization"])
#         # Verify replacements were called
#         assert mock_replace_jinja.call_count == 1
#         assert mock_replace_wildcard.call_count == 1
#         mock_dump_yaml.assert_called_once()


# @pytest.mark.aqua
# def test_create_catalog_entry_edge_cases(base_saver, tmp_path):
#     """Test edge cases: None metadata values, file operations, and entry naming."""

#     mock_config_locator = MagicMock()
#     mock_config_locator.configdir = str(tmp_path)
#     mock_catalog_file = {"sources": {}}

#     with (
#         patch("aqua.diagnostics.base.output_saver.ConfigLocator", return_value=mock_config_locator),
#         patch("aqua.diagnostics.base.output_saver.load_yaml", return_value=mock_catalog_file),
#         patch("aqua.diagnostics.base.output_saver.dump_yaml") as mock_dump_yaml,
#         patch("aqua.diagnostics.base.output_saver.replace_intake_vars", return_value="/mocked/path/data.nc"),
#     ):
#         (tmp_path / "catalogs" / "ci" / "catalog" / "IFS-NEMO").mkdir(parents=True, exist_ok=True)

#         # Test None metadata values
#         metadata = {"diagnostic_product": "mean", "region": None, "stat": None}
#         result = base_saver._create_catalog_entry("/test/path/data.nc", metadata, jinjalist=["region"],
#               wildcardlist=["stat"])
#         assert result["driver"] == "netcdf"

#         # Test entry naming for different products
#         for product, expected_name in [("mean", "aqua-dummy-mean"), ("std", "aqua-dummy-std")]:
#             metadata = {"diagnostic_product": product}
#             result = base_saver._create_catalog_entry("/test/path/data.nc", metadata)
#             assert expected_name in mock_catalog_file["sources"]

#         # Verify file operations
#         mock_dump_yaml.assert_called()
#         call_args = mock_dump_yaml.call_args
#         updated_catalog = call_args[1]["cfg"]
#         assert "aqua-dummy-mean" in updated_catalog["sources"]


@pytest.mark.aqua
def test_core_save(base_saver, tmp_path):
    """Test core save functionality."""
    result = base_saver._core_save("mean", "pdf")
    assert result.endswith(".pdf")

    with pytest.raises(ValueError, match="file_format must be one of"):
        base_saver._core_save("mean", "txt")


@pytest.mark.aqua
def test_generate_folder(base_saver, tmp_path):
    """Test folder generation."""
    result = base_saver.generate_folder("pdf")
    assert result == str(tmp_path / "pdf")
    assert os.path.exists(result)


@pytest.mark.aqua
def test_generate_path(base_saver, tmp_path):
    """Test full path generation."""
    result = base_saver.generate_path("pdf", "mean")
    expected = os.path.join(str(tmp_path / "pdf"), "dummy.mean.ci.IFS-NEMO.historical.r1.pdf")
    assert result == expected


@pytest.mark.aqua
def test_create_metadata(base_saver):
    """Test metadata creation and merging."""
    result = base_saver.create_metadata("mean")
    assert result["diagnostic"] == "dummy"
    assert result["catalog"] == "ci"

    # Test with extra keys and list handling
    extra_keys = {"var": ["tprate", "temp"], "region": "global"}
    result = base_saver.create_metadata("mean", extra_keys=extra_keys)
    assert result["var"] == "tprate,temp"
    assert result["region"] == "global"


@pytest.mark.aqua
def test_verify_arguments(base_saver):
    """Test argument validation logic."""
    assert base_saver._verify_arguments(["catalog", "model", "exp"]) is True

    # Test list validation
    saver = base_saver
    saver.catalog, saver.model, saver.exp = ["cat1", "cat2"], ["mod1", "mod2"], ["exp1", "exp2"]
    assert saver._verify_arguments(["catalog", "model", "exp"]) is True

    # Test mixed types error
    saver.catalog = "single"
    with pytest.raises(ValueError, match="must be either all strings or all lists"):
        saver._verify_arguments(["catalog", "model", "exp"])


# @pytest.mark.aqua
# def test_save_netcdf_with_catalog(base_saver, tmp_path, monkeypatch):
#     """Test saving NetCDF with catalog entry creation."""
#     from unittest.mock import patch

#     data = xr.Dataset({"data": (("x",), [1, 2, 3])})

#     with patch.object(base_saver, "_create_catalog_entry") as mock_create_catalog:
#         result = base_saver.save_netcdf(
#             dataset=data,
#             diagnostic_product="mean",
#             create_catalog_entry=True,
#             dict_catalog_entry={"jinjalist": ["region"], "wildcardlist": ["var"]},
#         )

#         mock_create_catalog.assert_called_once()
#         call_args = mock_create_catalog.call_args[1]
#         assert call_args["jinjalist"] == ["region"]
#         assert call_args["wildcardlist"] == ["var"]
#         assert os.path.exists(result)
