"""
OutputSaver class for saving diagnostic outputs
in various formats (netcdf, pdf, png) for basic
AQUA diagnostics.
"""

import math
import os
from typing import Optional, Union

import xarray as xr
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from aqua.core.default import DEFAULT_FIGURE_WIDTH
from aqua.core.logger import log_configure, log_history
from aqua.core.util import (
    create_folder,
    format_realization,
    time_to_string,
    to_list,
    update_metadata,
)
from aqua.core.util.string import clean_filename
from aqua.diagnostics.base.metadata import add_figure_metadata

from .defaults import SAVE_FORMAT

# Formats the OutputSaver can write. These are the allowed ones, while SAVE_FORMAT is the default selection.
VECTORIAL_FORMAT = ["pdf", "svg"]
FIGURE_FORMAT = VECTORIAL_FORMAT + ["png"]
FILE_FORMAT = FIGURE_FORMAT + ["nc"]


class OutputSaver:
    """
    Class to manage saving outputs, including NetCDF, PDF, SVG and PNG files, with
    customized naming based on provided parameters and metadata.
    """

    def __init__(
        self,
        diagnostic: str,
        catalog: Optional[Union[str, list]] = None,
        model: Optional[Union[str, list]] = None,
        exp: Optional[Union[str, list]] = None,
        realization: Optional[Union[str, list]] = None,
        catalog_ref: Optional[Union[str, list]] = None,
        model_ref: Optional[Union[str, list]] = None,
        exp_ref: Optional[Union[str, list]] = None,
        outputdir: str = ".",
        loglevel: str = "WARNING",
    ):
        """
        Initialize the OutputSaver with diagnostic parameters and output directory.
        All the catalog, model, and experiment can be both a string or a list of strings.

        Args:
            diagnostic (str): Name of the diagnostic.
            catalog (str, list, optional): Catalog name.
            model (str, list, optional): Model name.
            exp (str, list, optional): Experiment name.
            realization (str, list, optional): Realization name, can be a string or a integer.
                                         'r' is appended if it is an integer.
            catalog_ref (str, list, optional): Reference catalog name.
            model_ref (str, list, optional): Reference model name.
            exp_ref (str, list, optional): Reference experiment name.
            outputdir (str, optional): Output directory. Defaults to current directory.
            loglevel (str, optional): Logging level. Defaults to 'WARNING'.
        """
        self.loglevel = loglevel
        self.logger = log_configure(log_level=self.loglevel, log_name="OutputSaver")

        self.diagnostic = diagnostic

        # Unpack single element list so that we can handle both single strings and lists
        self.catalog = self.unpack_list(catalog)
        self.model = self.unpack_list(model)
        self.exp = self.unpack_list(exp)
        self.catalog_ref = self.unpack_list(catalog_ref)
        self.model_ref = self.unpack_list(model_ref)
        self.exp_ref = self.unpack_list(exp_ref)

        # Format realization to ensure it is a string or list of strings
        self.realization = format_realization(realization)

        # Verify that catalog, model, and exp are either all strings or all lists of the same length
        self._verify_arguments(["catalog", "model", "exp"])
        self._verify_arguments(["catalog_ref", "model_ref", "exp_ref"])

        self.logger.debug(
            "Complete initialization with parameters: %s",
            {
                "diagnostic": self.diagnostic,
                "catalog": self.catalog,
                "model": self.model,
                "exp": self.exp,
                "realization": self.realization,
                "catalog_ref": self.catalog_ref,
                "model_ref": self.model_ref,
                "exp_ref": self.exp_ref,
            },
        )

        self.outputdir = outputdir

    @staticmethod
    def unpack_list(value: Optional[Union[str, list]]) -> Optional[Union[str, list]]:
        """
        Unpack a value that can be a string, list, or None.

        Args:
            value: The value to unpack. Can be string, list, or None.

        Returns:
            - If value is a single-item list and special is None: returns the single item
            - Otherwise: returns value as-is

        """
        if isinstance(value, list):
            if len(value) == 1:
                return value[0]
            if len(value) == 0:
                return None
        return value

    def _verify_arguments(self, attr_names):
        """
        Verify that the given attributes on obj are lists of the same length.

        Args:
            obj: The object to inspect.
            attr_names (list of str): Names of attributes to verify.

        Raises:
            ValueError if attributes are not all lists or lengths differ.
        """
        values = [getattr(self, name, None) for name in attr_names]

        # all strings, no problem
        if all(isinstance(value, (str, type(None))) for value in values):
            return True

        # all list, verify lengths
        if all(isinstance(value, (list, type(None))) for value in values):
            list_values = [v for v in values if isinstance(v, list)]
            first_len = len(list_values[0])

            if all(len(v) == first_len for v in list_values):
                return True
            raise ValueError(f"Attributes {attr_names} are lists of different lengths.")

        # mixed case, does not work
        self.logger.debug("Attributes values: %s", values)
        raise ValueError(f"Attributes {attr_names} must be either all strings or all lists of the same length.")

    def generate_name(self, diagnostic_product: str, extra_keys: Optional[dict] = None) -> str:
        """
        Generate a filename based on provided parameters and additional user-defined keywords

        Args:
            diagnostic_product (str, optional): Product of the diagnostic analysis.
            extra_keys (dict, optional): Dictionary of additional keys to include in the filename.

        Returns:
            str: A string representing the generated filename.
        """

        if not self.catalog or not self.model or not self.exp:
            raise ValueError("Catalog, model, and exp must be specified to generate a filename.")

        # handle multimodel/multiref case
        model_value = "multimodel" if isinstance(self.model, list) and len(self.model) > 1 else self.model
        model_ref_value = "multiref" if isinstance(self.model_ref, list) and len(self.model_ref) > 1 else self.model_ref

        # build dictionary
        parts_dict = {
            "diagnostic": self.diagnostic,
            "diagnostic_product": diagnostic_product,
            "catalog": self.catalog if model_value != "multimodel" else None,
            "model": model_value,
            "exp": self.exp if model_value != "multimodel" else None,
            "realization": self.realization if model_value != "multimodel" else None,
            "catalog_ref": self.catalog_ref if model_ref_value != "multiref" else None,
            "model_ref": model_ref_value,
            "exp_ref": self.exp_ref if model_ref_value != "multiref" else None,
        }

        # Add additional filename keys if provided
        if extra_keys:
            parts_dict.update(extra_keys)

        # Remove None values and check selected parts
        parts = [
            clean_filename(str(value))
            if key not in ["catalog", "model", "exp", "catalog_ref", "model_ref", "exp_ref"]
            else value
            for key, value in parts_dict.items()
            if value is not None
        ]

        # Join all parts
        filename = ".".join(parts)

        self.logger.debug("Generated filename: %s", filename)
        return filename

    def _build_filepath(self, diagnostic_product: str, file_format: str, extra_keys: Optional[dict] = None):
        """
        Build the path of an output file without touching the filesystem.

        Args:
            diagnostic_product (str): Product of the diagnostic analysis.
            file_format (str): 'pdf', 'svg', 'png' or 'nc'.
            extra_keys (dict, optional): Dictionary of additional keys to include in the filename.

        Returns:
            str: The full path of the file.
        """

        if file_format not in FILE_FORMAT:
            raise ValueError(f"file_format must be one of {FILE_FORMAT}, got '{file_format}'")

        filename = self.generate_name(diagnostic_product=diagnostic_product, extra_keys=extra_keys) + f".{file_format}"
        dir_format = "netcdf" if file_format == "nc" else file_format
        return os.path.join(self.outputdir, dir_format, filename)

    def _core_save(self, diagnostic_product: str, file_format: str, extra_keys: Optional[dict] = None):
        """
        Core method to handle the common logic for saving files, including checking if the file exists.
        """

        filepath = self._build_filepath(diagnostic_product=diagnostic_product, file_format=file_format, extra_keys=extra_keys)
        create_folder(folder=str(os.path.dirname(filepath)), loglevel=self.loglevel)
        return filepath

    def save_netcdf(
        self,
        dataset: xr.Dataset,
        diagnostic_product: str,
        overwrite: bool = True,
        extra_keys: Optional[dict] = None,
        metadata: Optional[dict] = None,
        # DEPRECATED
        # create_catalog_entry: bool = False,
        dict_catalog_entry: Optional[dict] = None,
    ):
        """
        Save an xarray Dataset as a NetCDF file with a generated filename.

        The AQUA_* attributes of a Dataset with a single variable are copied at dataset level,
        where load_netcdf looks for the dates, so that a plain to_dataset() is enough to save a DataArray.

        Args:
            dataset (xr.Dataset): The xarray Dataset to save.
            diagnostic_product (str): Product of the diagnostic analysis.
            overwrite (bool, optional): Whether to overwrite the output file if it already exists. Defaults to True.
            extra_keys (dict, optional): Dictionary of additional keys to include in the filename.
            metadata (dict, optional): Additional metadata to include in the NetCDF file.
            dict_catalog_entry (dict, optional): List of jinja and wildcard variables. Default is none.

        Raises:
            TypeError: If dataset is not an xarray Dataset.
        """
        if not isinstance(dataset, xr.Dataset):
            raise TypeError(
                f"save_netcdf accepts only an xarray Dataset, got {type(dataset).__name__}: "
                "save it through Diagnostic.save_netcdf, which converts a DataArray, or with data.load().to_dataset()"
            )

        filepath = self._core_save(diagnostic_product=diagnostic_product, file_format="nc", extra_keys=extra_keys)

        if not overwrite and os.path.exists(filepath):
            self.logger.info("File already exists and overwrite=False, skipping: %s", filepath)
            return filepath

        metadata = self.create_metadata(diagnostic_product=diagnostic_product, extra_keys=extra_keys, metadata=metadata)

        # If metadata contains a history attribute, log the history
        if "history" in metadata:
            log_history(data=dataset, msg=metadata["history"])
            # Remove the history attribute from the metadata dictionary
            metadata.pop("history")

        # define a default list of jinja and wildcard variables if not provided
        if not dict_catalog_entry:
            dict_catalog_entry = {"jinjalist": ["freq", "stat", "region", "realization"], "wildcardlist": ["var"]}

        # to_dataset() leaves the attributes on the variable. With more variables they can differ, as the
        # region in the sea ice files, so it is up to the diagnostic to set what holds for the whole Dataset.
        if len(dataset.data_vars) == 1:
            variable_attrs = next(iter(dataset.data_vars.values())).attrs
            for key, value in variable_attrs.items():
                if key.startswith("AQUA_"):
                    dataset.attrs.setdefault(key, value)

        dataset.attrs.update(metadata)

        if dataset.chunks:
            self.logger.debug("Loading data in memory")
            dataset.load()
        self.logger.debug("Writing to netcdf %s", filepath)

        dataset.to_netcdf(filepath)

        # DEPRECATED
        # # create catalog entry for netcdf file
        # if create_catalog_entry:
        #     self._create_catalog_entry(
        #         metadata=metadata,
        #         filepath=filepath,
        #         jinjalist=dict_catalog_entry.get("jinjalist", None),
        #         wildcardlist=dict_catalog_entry.get("wildcardlist", None),
        #     )

        self.logger.info("Saved NetCDF: %s", filepath)
        return filepath

    def load_netcdf(
        self,
        diagnostic_product: str,
        extra_keys: Optional[dict] = None,
        as_dataarray: bool = False,
        startdate: Optional[str] = None,
        enddate: Optional[str] = None,
        expect_netcdf: bool = False,
        std: bool = False,
    ):
        """
        Load a NetCDF file previously written by save_netcdf.

        The filename is built exactly as save_netcdf builds it. A missing file is not an error:
        None is returned. The file is read eagerly and closed, so that it can then be overwritten.
        If startdate or enddate is provided, the corresponding attribute of the file, at dataset level
        or on its single variable, must match the requested date. If it does not, or the attribute
        is missing, None is returned.

        Args:
            diagnostic_product (str): Product of the diagnostic analysis.
            extra_keys (dict, optional): Dictionary of additional keys included in the filename.
                Must match the ones used when saving, otherwise the file will not be found.
            as_dataarray (bool, optional): If True, return the single data variable of the file as a
                DataArray, merging the dataset attributes into it. Use it when the diagnostic works on
                a DataArray. Defaults to False, which returns the Dataset as it is on disk.
            startdate (str, optional): Start date to match against the file's AQUA_startdate metadata.
            enddate (str, optional): End date to match against the file's AQUA_enddate metadata.
            expect_netcdf (bool, optional): If True a missing file is logged as an error instead of info.
            std (bool, optional): If True, the file holds a standard deviation and the dates are matched
                against AQUA_std_startdate and AQUA_std_enddate instead. Defaults to False.

        Returns:
            xr.Dataset, xr.DataArray or None: The data read from disk, None if the file does not exist.

        Raises:
            ValueError: If as_dataarray is True but the file does not hold exactly one data variable.
        """
        filepath = self._build_filepath(diagnostic_product=diagnostic_product, file_format="nc", extra_keys=extra_keys)
        loginfo = self.logger.error if expect_netcdf else self.logger.info
        logwarning = self.logger.error if expect_netcdf else self.logger.warning

        if not os.path.exists(filepath):
            loginfo("No NetCDF file to load at: %s", filepath)
            return None

        # Read eagerly and close: the caller is allowed to overwrite this same file afterwards.
        with xr.open_dataset(filepath) as dataset:
            data = dataset.load()

        self.logger.info("Loaded NetCDF: %s", filepath)

        # A file written from a DataArray keeps the dates on its single variable, not on the Dataset
        attrs = dict(data.attrs)
        if len(data.data_vars) == 1:
            name = list(data.data_vars)[0]
            attrs = {**data[name].attrs, **attrs}

        # A standard deviation has its own period, stored in its own attributes
        if std:
            requested_dates = {"AQUA_std_startdate": startdate, "AQUA_std_enddate": enddate}
        else:
            requested_dates = {"AQUA_startdate": startdate, "AQUA_enddate": enddate}

        # Check only the requested dates, normalized on both sides: not all diagnostics write the same format
        for key, requested in requested_dates.items():
            if requested is None:
                continue
            file_date = attrs.get(key)
            if file_date is None or time_to_string(requested) != time_to_string(file_date):
                logwarning("Requested %s %s does not match the file's %s. Returning None.", key, requested, file_date)
                return None

        if not as_dataarray:
            return data

        if len(data.data_vars) != 1:
            raise ValueError(
                f"Cannot load {filepath} as a DataArray: expected a single data variable, found {list(data.data_vars)}"
            )

        name = list(data.data_vars)[0]
        dataarray = data[name]
        # save_netcdf writes its metadata at dataset level, while the plot classes read it from the DataArray.
        # The variable attributes win, since they are the more specific ones.
        dataarray.attrs = {**data.attrs, **dataarray.attrs}
        return dataarray

    def generate_folder(self, extension: str = "pdf"):
        """
        Generate a folder for saving output files based on the specified format.

        Args:
            extension (str): The extension of the output files (e.g., 'pdf', 'svg', 'png', 'netcdf').

        Returns:
            str: The path to the generated folder.
        """
        folder = os.path.join(self.outputdir, extension)
        create_folder(folder=str(folder), loglevel=self.loglevel)
        return folder

    def generate_path(self, extension: str, diagnostic_product: str, extra_keys: dict = None) -> str:
        """
        Generate a full file path for saving output files based on the provided parameters.
        Simplified wrapper around `generate_name` and `generate_folder` to include the output directory.
        """
        filename = self.generate_name(diagnostic_product=diagnostic_product, extra_keys=extra_keys)
        folder = self.generate_folder(extension=extension)
        return os.path.join(folder, filename + "." + extension)

    def _save_figure_format(
        self,
        fig: Figure,
        diagnostic_product: str,
        file_format: str,
        overwrite: bool = True,
        extra_keys: Optional[dict] = None,
        metadata: Optional[dict] = None,
        dpi: Optional[int] = None,
        bbox_inches: Union[str, Bbox] = "tight",
    ):
        """
        Internal method to save a Matplotlib figure in a single format with common logic for PDF, SVG and PNG.

        Args:
            fig (plt.Figure): The Matplotlib figure to save.
            diagnostic_product (str): Product of the diagnostic analysis.
            file_format (str): 'pdf', 'svg' or 'png'.
            overwrite (bool): Whether to overwrite existing files.
            extra_keys (dict): Extra keys for filename generation.
            metadata (dict): Metadata to embed.
            dpi (int): DPI setting for raster formats like PNG.
            bbox_inches (str or Bbox): Region of the figure to save, passed to savefig. Default is 'tight'.
        """

        filepath = self._core_save(diagnostic_product=diagnostic_product, file_format=file_format, extra_keys=extra_keys)

        if not overwrite and os.path.exists(filepath):
            self.logger.info("File already exists and overwrite=False, skipping: %s", filepath)
            return filepath

        save_kwargs = {"format": file_format, "bbox_inches": bbox_inches}
        if file_format == "png" and dpi is not None:
            save_kwargs["dpi"] = dpi

        fig.savefig(filepath, **save_kwargs)

        metadata = self.create_metadata(diagnostic_product=diagnostic_product, extra_keys=extra_keys, metadata=metadata)

        add_figure_metadata(filepath, metadata, file_format, loglevel=self.loglevel)

        self.logger.info("Saved %s: %s", file_format.upper(), filepath)
        return filepath

    def save_figure(
        self,
        fig: Figure,
        diagnostic_product: str,
        extra_keys: Optional[dict] = None,
        metadata: Optional[dict] = None,
        extension: Union[str, list] = SAVE_FORMAT,
        overwrite: bool = True,
        dpi: int = 300,
    ):
        """
        Save a matplotlib figure in the specified format(s).

        This method handles the format selection logic and delegates to
        save_vectorial() and/or save_raster() as needed.

        Args:
            fig: Matplotlib figure to save.
            diagnostic_product (str): Name of the diagnostic product.
            extra_keys (dict): Dictionary of additional keys for filename generation.
            metadata (dict): Dictionary of metadata to embed in the file.
            extension (str or list): Format(s) to save the figure in (e.g. 'png', 'pdf', 'svg').
            overwrite (bool): Whether to overwrite if file exists.
            dpi (int): Resolution for PNG output (ignored for PDF).
        """
        extensions = to_list(extension)

        if not set(extensions).issubset(FIGURE_FORMAT):
            raise ValueError(f"format must be one of {FIGURE_FORMAT}, got '{extensions}'")

        # Figures with the common width are saved exactly that wide; any other figure is cropped as before
        if math.isclose(fig.get_figwidth(), DEFAULT_FIGURE_WIDTH, abs_tol=0.01):
            bbox = self._fixed_width_bbox(fig, diagnostic_product)
        else:
            bbox = "tight"
        for ext in extensions:
            ext = ext.lower().lstrip(".")
            if ext in VECTORIAL_FORMAT:
                self._save_figure_format(fig, diagnostic_product, ext, overwrite, extra_keys, metadata, bbox_inches=bbox)
            else:
                self._save_figure_format(fig, diagnostic_product, ext, overwrite, extra_keys, metadata, dpi, bbox_inches=bbox)

    def _fixed_width_bbox(self, fig: Figure, diagnostic_product: str = None) -> Bbox:
        """
        Region to save, in inches: cropped to the content vertically, as bbox_inches='tight', but as wide as the figure.
        Content sticking out of the figure sides is still saved, making the image wider (with a warning).
        """
        fig.draw_without_rendering()  # apply the layout engine before measuring the content
        content = fig.get_tightbbox()
        width = fig.get_figwidth()
        pad = rcParams["savefig.pad_inches"]
        x0, x1 = min(0, content.x0), max(width, content.x1)
        if x1 - x0 > width:
            self.logger.warning("%s: content exceeds the figure width by %.2f in", diagnostic_product, x1 - x0 - width)
        return Bbox.from_extents(x0, content.y0 - pad, x1, content.y1 + pad)

    def create_metadata(
        self, diagnostic_product: str, extra_keys: Optional[dict] = None, metadata: Optional[dict] = None
    ) -> dict:
        """
        Create metadata dictionary for a plot or output file.

        Args:
            diagnostic_product (str): Product of the diagnostic analysis.
            extra_keys (dict, optional): Dictionary of additional keys to include in the filename.
            metadata (dict, optional): Additional metadata to include in the PNG file.
        """
        base_metadata = {
            "diagnostic": self.diagnostic,
            "diagnostic_product": diagnostic_product,
            "catalog": self.catalog,
            "model": self.model,
            "exp": self.exp,
            "realization": self.realization,
            "catalog_ref": self.catalog_ref,
            "model_ref": self.model_ref,
            "exp_ref": self.exp_ref,
        }

        # Remove None values
        base_metadata = {k: v for k, v in base_metadata.items() if v is not None}

        # Process extra keys safely
        if extra_keys:
            processed_extra_keys = {
                key: ",".join(map(str, value)) if isinstance(value, list) else str(value) for key, value in extra_keys.items()
            }
            base_metadata.update(processed_extra_keys)

        # Merge with provided metadata, ensuring second argument is always a dict
        if metadata is None:
            metadata = {}
        metadata = update_metadata(base_metadata, metadata)
        self.logger.debug("Available metadata: %s", metadata)
        return metadata

    # def _create_catalog_entry(self, filepath, metadata, jinjalist=None, wildcardlist=None):
    #     """
    #     Creates an entry in the catalog

    #     Args:
    #         filepath (str): The file path where the data is stored.
    #         metadata (dict): Metadata dictionary containing information about the diagnostic.
    #         jinjalist (list, optional): List of Jinja variables to replace in the URL path.
    #         wildcardlist (list, optional): List of wildcard variables to replace in the URL path.

    #     Returns:
    #         dict: The updated catalog entry block.
    #     """
    #     self.logger.info("Creating catalog entry for %s", filepath)
    #     configdir = ConfigLocator(logger=self.logger).configdir
    #     # find the catalog of the experiment and load it
    #     catalogfile = os.path.join(configdir, "catalogs", self.catalog, "catalog", self.model, self.exp + ".yaml")

    #     # The following block must be locked because else two diagnostics may attempt
    #     # to modify the same file at the same time

    #     self.logger.debug("Locking catalog file %s", catalogfile)
    #     with SafeFileLock(catalogfile + ".lock", loglevel=self.loglevel):
    #         cat_file = load_yaml(catalogfile)
    #         # Remove None values
    #         urlpath = replace_intake_vars(catalog=self.catalog, path=filepath)

    #         entry_name = f"aqua-{self.diagnostic}-{metadata.get('diagnostic_product')}"
    #         if entry_name in cat_file["sources"]:
    #             catblock = cat_file["sources"][entry_name]
    #         else:
    #             catblock = None

    #         if catblock is None:
    #             # if the entry is not there, define the block to be uploaded into the catalog
    #             catblock = {
    #                 "driver": "netcdf",
    #                 "description":
    #                   f"AQUA diagnostic {self.diagnostic} data for product {metadata.get('diagnostic_product')}",
    #                 "args": {
    #                     "urlpath": urlpath,
    #                     "chunks": {},
    #                 },
    #                 "metadata": {
    #                     "source_grid_name": False,
    #                 },
    #             }
    #         else:
    #             # if the entry is there, we just update the urlpath
    #             catblock["args"]["urlpath"] = urlpath

    #             catblock["args"]["xarray_kwargs"] = {
    #                 "decode_times": True,
    #             }
    #         # These variables are replaced from the url as {{ variable }}
    #         if jinjalist:
    #             for key in jinjalist:
    #                 value = metadata.get(key)
    #                 if value is not None:
    #                     self.logger.debug("Replacing jinja variable %s with value %s in urlpath", key, value)
    #                     catblock = replace_urlpath_jinja(catblock, value, key)

    #         if wildcardlist:
    #             for key in wildcardlist:
    #                 value = metadata.get(key)
    #                 if value is not None:
    #                     self.logger.debug("Replacing wildcard variable %s with value %s in urlpath", key, value)
    #                     catblock = replace_urlpath_wildcard(catblock, value)

    #         self.logger.info("Final urlpath: %s", catblock["args"]["urlpath"])

    #         cat_file["sources"][entry_name] = catblock

    #         # dump the update file
    #         dump_yaml(outfile=catalogfile, cfg=cat_file)

    #     self.logger.debug("Releasing catalog file %s", catalogfile)
    #     return catblock  # using this in the tests
