from unittest.mock import patch

import pandas as pd
import pytest
import xarray as xr

from aqua.diagnostics.base import Diagnostic
from tests.shared_constants import LOGLEVEL

loglevel = LOGLEVEL


@pytest.mark.aqua
def test_class_diagnostic(tmp_path):
    """
    Test for the Diagnostic class
    """
    catalog = None
    model = "ERA5"
    exp = "era5-hpz3"
    source = "monthly"
    var = "tcc"
    regrid = "r100"
    startdate = "19900101"
    enddate = "19910101"
    std_startdate = "19900601"
    std_enddate = "19900901"

    diag = Diagnostic(
        catalog=catalog,
        model=model,
        exp=exp,
        source=source,
        regrid=regrid,
        startdate=startdate,
        enddate=enddate,
        std_startdate=std_startdate,
        std_enddate=std_enddate,
        loglevel=loglevel,
    )

    assert diag.model == model
    assert diag.exp == exp
    assert diag.source == source
    assert diag.regrid == regrid
    assert diag.data is None
    assert diag.std_data is None

    diag.retrieve(var=var)

    assert diag.catalog == "ci"
    assert diag.data is not None
    assert diag.std_data is not None

    # Windows respect requested bounds
    assert pd.Timestamp(diag.data.time.values[0]) >= pd.Timestamp(startdate)
    assert pd.Timestamp(diag.data.time.values[-1]) <= pd.Timestamp(enddate)
    assert pd.Timestamp(diag.std_data.time.values[0]) >= pd.Timestamp(std_startdate)
    assert pd.Timestamp(diag.std_data.time.values[-1]) <= pd.Timestamp(std_enddate)

    assert "AQUA_startdate" in diag.data.attrs
    assert "AQUA_enddate" in diag.data.attrs
    assert "AQUA_std_startdate" in diag.std_data.attrs
    assert "AQUA_std_enddate" in diag.std_data.attrs

    # save_netcdf still works
    data_sel = diag.data.isel(time=0)
    diag.save_netcdf(data=data_sel, diagnostic="test", diagnostic_product="save", outputdir=tmp_path, overwrite=True)
    assert tmp_path.joinpath("netcdf/test.save.ci.ERA5.era5-hpz3.r1.nc").exists()


@pytest.mark.aqua
def test_retrieve_clip_to_bounds():
    """Out-of-range startdate/enddate are clipped to the catalog's effective bounds."""
    diag = Diagnostic(
        model="ERA5",
        exp="era5-hpz3",
        source="monthly",
        regrid="r100",
        startdate="18000101",
        enddate="21000101",
        loglevel=loglevel,
    )
    diag.retrieve(var="tcc")

    assert pd.Timestamp(diag.startdate) > pd.Timestamp("18000101")
    assert pd.Timestamp(diag.enddate) < pd.Timestamp("21000101")


@pytest.mark.aqua
def test_retrieve_without_std():
    """Without std window, std_data stays None and no AQUA_std_* attrs are attached."""
    diag = Diagnostic(
        model="ERA5",
        exp="era5-hpz3",
        source="monthly",
        regrid="r100",
        startdate="19900101",
        enddate="19910101",
        loglevel=loglevel,
    )
    diag.retrieve(var="tcc")

    assert diag.std_data is None
    assert "AQUA_std_startdate" not in diag.data.attrs
    assert "AQUA_std_enddate" not in diag.data.attrs


@pytest.mark.aqua
def test_load_netcdf_without_retrieve(tmp_path):
    """A fresh Diagnostic reads back what a previous run wrote, without retrieving any data.

    This is the plot only path: no Reader is instantiated, so the catalog is resolved from the
    triplet and the realization falls back to the default, as they were when the file was written.
    """
    producer = Diagnostic(
        model="ERA5",
        exp="era5-hpz3",
        source="monthly",
        regrid="r100",
        startdate="19900101",
        enddate="19910101",
        loglevel=loglevel,
    )
    producer.retrieve(var="tcc")
    producer.save_netcdf(data=producer.data.isel(time=0), diagnostic="test", diagnostic_product="save", outputdir=tmp_path)

    consumer = Diagnostic(model="ERA5", exp="era5-hpz3", source="monthly", loglevel=loglevel)
    assert consumer.catalog is None

    loaded = consumer.load_netcdf(diagnostic="test", diagnostic_product="save", outputdir=tmp_path, as_dataarray=True)

    assert consumer.catalog == "ci"
    # The attributes the plot classes rely on survive the round trip
    assert loaded.attrs["AQUA_model"] == "ERA5"
    assert loaded.attrs["AQUA_exp"] == "era5-hpz3"
    assert consumer.load_netcdf(diagnostic="test", diagnostic_product="never-computed", outputdir=tmp_path) is None


@pytest.mark.aqua
def test_resolve_catalog():
    """The catalog taking part in the filenames is found from the triplet, with no data access."""
    diag = Diagnostic(model="ERA5", exp="era5-hpz3", source="monthly", loglevel=loglevel)
    diag._resolve_catalog()
    assert diag.catalog == "ci"

    unknown = Diagnostic(model="ERA5", exp="not-an-experiment", source="monthly", loglevel=loglevel)
    with pytest.raises(KeyError, match="Cannot find"):
        unknown._resolve_catalog()


@pytest.mark.aqua
def test_save_netcdf_names_anonymous_dataarray(tmp_path):
    """A DataArray that lost its name has it restored before writing the file, with a warning."""
    diag = Diagnostic(model="ERA5", exp="era5-hpz3", source="monthly", catalog="ci", loglevel=loglevel)
    data = xr.DataArray([1.0, 2.0], dims=["lat"], attrs={"short_name": "tcc"})
    assert data.name is None

    # AQUA loggers do not propagate, so caplog cannot see them: spy on the logger instead
    with patch.object(diag.logger, "warning") as warning:
        diag.save_netcdf(data=data, diagnostic="test", diagnostic_product="save", outputdir=tmp_path)

    # The fallback is not silent, so that the diagnostic missing the name can be found and fixed
    warning.assert_called_once()

    # The name is fixed on the object as well, not only on its copy on disk
    assert data.name == "tcc"
    loaded = diag.load_netcdf(diagnostic="test", diagnostic_product="save", outputdir=tmp_path)
    assert "tcc" in loaded.data_vars

    # With no metadata to restore it from, the diagnostic has to name its data
    with pytest.raises(ValueError, match="unnamed"):
        diag.save_netcdf(data=xr.DataArray([1.0]), diagnostic="test", diagnostic_product="save", outputdir=tmp_path)


@pytest.mark.aqua
@pytest.mark.parametrize("region", ["tropics", "io"])
def test_select_region_without_retrieve(region):
    """A Diagnostic with no Reader selects a region exactly as one that retrieved the data.

    This is the plot only path, where results loaded from disk are cut into regions afterwards.
    """
    producer = Diagnostic(
        model="ERA5",
        exp="era5-hpz3",
        source="monthly",
        regrid="r100",
        startdate="19900101",
        enddate="19900301",
        loglevel=loglevel,
    )
    producer.retrieve(var="tcc")
    expected = producer.select_region(data=producer.data, region=region)

    consumer = Diagnostic(model="ERA5", exp="era5-hpz3", source="monthly", loglevel=loglevel)
    assert consumer.reader is None
    result = consumer.select_region(data=producer.data, region=region)

    assert result["region"] == expected["region"]
    assert result["data"].attrs["AQUA_region"] == expected["region"]
    # history holds a per-second timestamp of the area selection: the two calls may fall in different seconds
    result_data, expected_data = result["data"].copy(), expected["data"].copy()
    for data in (result_data, expected_data):
        data.attrs.pop("history", None)
    xr.testing.assert_identical(result_data, expected_data)
