import matplotlib as plt
from metpy.units import units as metpy_units

from aqua.core.graphics import boxplot
from aqua.core.logger import log_configure
from aqua.core.util import extract_attrs, get_realizations, time_to_string, to_list, unit_to_latex
from aqua.diagnostics.base import SAVE_FORMAT, OutputSaver


class PlotBoxplots:
    def __init__(self, diagnostic="boxplots", save_format=SAVE_FORMAT, dpi=300, outputdir="./", loglevel="WARNING"):
        """
        Initialize the PlotBoxplots class.

        Args:
            diagnostic (str): Name of the diagnostic.
            save_format (str, list): Format(s) to save the figure in (e.g. 'png', 'pdf', 'svg').
            dpi (int): Resolution of saved figures.
            outputdir (str): Output directory for saved plots.
            loglevel (str): Logging level.
        """
        self.diagnostic = diagnostic
        self.format_to_save = save_format
        self.dpi = dpi
        self.outputdir = outputdir
        self.loglevel = loglevel
        self.logger = log_configure(log_level=loglevel, log_name="Boxplots")

    def _save_figure(self, fig, data, data_ref, var, description=None):
        """
        Handles the saving of a figure using OutputSaver.

        Args:
            fig (matplotlib.Figure): The figure to save.
            data (xarray.Dataset or list of xarray.Dataset): Input dataset(s) containing the fldmeans of the variables to plot.
            data_ref (xarray.Dataset or list of xarray.Dataset, optional): Reference dataset(s) for comparison.
            var (str): Variable name.
            description (str): Description of the figure.
        """
        catalog = extract_attrs(data, "AQUA_catalog")
        model = extract_attrs(data, "AQUA_model")
        exp = extract_attrs(data, "AQUA_exp")
        startdates = extract_attrs(data, "AQUA_startdate")
        enddates = extract_attrs(data, "AQUA_enddate")

        model_ref = extract_attrs(data_ref, "AQUA_model")
        exp_ref = extract_attrs(data_ref, "AQUA_exp")
        startdates_ref = extract_attrs(data_ref, "AQUA_startdate")
        enddates_ref = extract_attrs(data_ref, "AQUA_enddate")

        self.logger.info(f"catalogs: {catalog}, models: {model}, experiments: {exp}")
        self.logger.info(f"ref catalogs: {extract_attrs(data_ref, 'catalog')}, models: {model_ref}, experiments: {exp_ref}")

        self.realizations = get_realizations(data)

        outputsaver = OutputSaver(
            diagnostic=self.diagnostic,
            catalog=catalog,
            model=model,
            exp=exp,
            model_ref=model_ref,
            exp_ref=exp_ref,
            realization=self.realizations,
            outputdir=self.outputdir,
            loglevel=self.loglevel,
        )

        all_models = model + (model_ref or [])
        all_exps = exp + (exp_ref or [])
        all_startdates = startdates + (startdates_ref or [])
        all_enddates = enddates + (enddates_ref or [])
        dataset_info = ", ".join(
            f"{m} {e} (from {time_to_string(s, format='%Y-%m')} to {time_to_string(en, format='%Y-%m')})"
            for m, e, s, en in zip(all_models, all_exps, all_startdates, all_enddates)
        )
        if not description:
            description = f"Boxplots of {dataset_info}."

        if self.anomalies:
            ref_name = extract_attrs(data_ref[self.ref_number], "AQUA_model")
            description += (
                f" Anomalies with respect to {ref_name} mean values are shown. "
                "The dashed line represents the mean value, the solid line the median value, "
                "and the number indicates the absolute mean value."
            )
        metadata = {"Description": description}
        extra_keys = {"var": "_".join(var) if isinstance(var, list) else var}

        outputsaver.save_figure(
            fig,
            diagnostic_product="boxplot",
            extra_keys=extra_keys,
            metadata=metadata,
            extension=self.format_to_save,
            dpi=self.dpi,
        )

    def _units_label(self, data, variables):
        """
        Return the units shared by the variables to plot, in LaTeX, for the y-axis label.

        Units are compared in base units as in ``aqua.core.graphics.boxplot``,
        so that e.g. 'W m-2' and 'W/m2' count as the same.

        Args:
            data (xarray.Dataset): Dataset containing the fldmeans of the variables.
            variables (list of str): Variable names, possibly with a leading '-'.

        Returns:
            str or None: Units in LaTeX, or None if they are missing or differ between variables.
        """
        names = [v.lstrip("-") for v in to_list(variables)]
        units_str = [data[v].attrs.get("units") for v in names if v in data]
        if not units_str or not all(units_str):
            return None
        try:
            base_units = {metpy_units(u).to_base_units() for u in units_str}
        except Exception as e:  # units string metpy cannot parse
            self.logger.debug("Cannot parse units %s: %s", units_str, e)
            return None
        if len(base_units) != 1:
            self.logger.warning("Variables %s have different units %s, y-axis label has no units", names, units_str)
            return None
        return unit_to_latex(units_str[0])

    def plot_boxplots(self, data, data_ref=None, var=None, anomalies=False, add_mean_line=False, ref_number=0, title=None):
        """
        Plot boxplots for specified variables in the dataset.

        Args:
            data (xarray.Dataset or list of xarray.Dataset): Input dataset(s) containing the fldmeans of the variables to plot.
            data_ref (xarray.Dataset or list of xarray.Dataset, optional): Reference dataset(s) for comparison.
            var (str or list of str): Variable name(s) to plot. If None, uses all variables in the dataset.
            anomalies (bool): Whether to plot anomalies instead of absolute values.
            add_mean_line (bool): Whether to add dashed lines for means.
            ref_number (int): Position of reference dataset in data_ref list to use when plotting anomalies.
            title (str, optional): Title for the plot. If None, a default title will be generated.
        """

        self.ref_number = ref_number
        self.anomalies = anomalies
        data = to_list(data)
        data_ref = to_list(data_ref) if data_ref is not None else []

        fldmeans = data + data_ref if data_ref else data
        model_names = extract_attrs(data, "AQUA_model")
        exp_names = extract_attrs(data, "AQUA_exp")
        model_names_ref = extract_attrs(data_ref, "AQUA_model") if data_ref else []
        exp_names_ref = extract_attrs(data_ref, "AQUA_exp") if data_ref else []
        model_names_plot = extract_attrs(fldmeans, "AQUA_model")
        exp_names_plot = extract_attrs(fldmeans, "AQUA_exp")  # noqa: F841

        base_vars = []
        long_names = []
        for v in to_list(var):
            base_var = v.lstrip("-")
            base_vars.append(base_var)
            long_name = extract_attrs(fldmeans[0][base_var], "long_name")
            long_names.append(long_name or base_var)

        # Read units before computing anomalies: arithmetic drops the variable attributes
        units_label = self._units_label(fldmeans[0], var)

        # Compute anomalies relative to reference

        abs_means = []
        for ds in fldmeans:
            mean_ds = ds.load().mean(dim="time")
            means_dict = {v: mean_ds[v].item() for v in mean_ds.data_vars}
            abs_means.append(means_dict)

        if self.anomalies and data_ref:
            self.logger.info(
                f"Computing anomalies relative to reference dataset{extract_attrs(data_ref[self.ref_number], 'AQUA_model')}"
            )
            ref = data_ref[self.ref_number]
            fldmeans = [ds - ref.mean("time") for ds in fldmeans]

        if not title:
            # List every dataset (model exp) after "for:" on a new line
            datasets = [f"{m} {e}" for m, e in zip(model_names, exp_names)]
            datasets += [f"{m} {e}" for m, e in zip(model_names_ref, exp_names_ref)]
            title = "Boxplot\nfor: " + ", ".join(datasets)

        # Plot boxplot
        fig, ax = boxplot(
            fldmeans=fldmeans,
            model_names=model_names_plot,
            variables=var,
            variable_names=long_names,
            title=title,
            add_mean_line=add_mean_line,
            loglevel=self.loglevel,
        )

        if self.anomalies and data_ref:
            ylabel = "Anomalies with respect to observation mean"
            ax.set_ylabel(f"{ylabel} [{units_label}]" if units_label else ylabel)

            if add_mean_line:
                # Annotate absolute median values on the boxplots
                n_vars = len(base_vars)
                n_datasets = len(abs_means)

                for dataset_idx in range(n_datasets):
                    for var_idx, v in enumerate(var):
                        box_index = dataset_idx * n_vars + var_idx
                        try:
                            patch = [p for p in ax.patches if isinstance(p, plt.patches.PathPatch)][box_index]
                        except IndexError:
                            continue

                        # centre of the box (the mean of its vertices is not: the path repeats the first corner)
                        extents = patch.get_path().get_extents()
                        x = (extents.x0 + extents.x1) / 2
                        base_var = v.lstrip("-")

                        means_dict = abs_means[dataset_idx]
                        if base_var in means_dict:
                            abs_val = means_dict[base_var]  # absolute mean value
                            anom_val = fldmeans[dataset_idx][base_var].mean(dim="time")
                            if v.startswith("-"):
                                anom_val = -anom_val

                            ax.text(
                                x,
                                anom_val,
                                f"{abs_val:.2f}",
                                ha="center",
                                va="bottom",
                                color="black",
                                fontsize="small",
                                fontweight="semibold",
                            )

        if self.format_to_save:
            self._save_figure(fig=fig, data=data, data_ref=data_ref, var=var)
