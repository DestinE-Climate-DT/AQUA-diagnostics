"""Command-line interface for Boxplots diagnostic."""

import argparse
import sys

from aqua.core.exceptions import NotEnoughDataError
from aqua.diagnostics import Boxplots, PlotBoxplots
from aqua.diagnostics.base import DiagnosticCLI, template_parse_arguments

# default tool name
TOOLNAME = "Boxplots"
TOOLNAME_KEY = TOOLNAME.lower()


def parse_arguments(arguments):
    """Parse command-line arguments for Boxplots diagnostic.

    Args:
        args (list): list of command-line arguments to parse.
    """
    parser = argparse.ArgumentParser(description=f"{TOOLNAME} CLI")
    parser = template_parse_arguments(parser)
    return parser.parse_args(arguments)


def main(argv=None):
    """Run the Boxplots diagnostic CLI.

    Args:
        argv (list, optional): command-line arguments. Defaults to sys.argv[1:].
    """
    args = parse_arguments(argv if argv is not None else sys.argv[1:])

    # Initialize CLI handler
    cli = DiagnosticCLI(
        args,
        diagnostic_name=TOOLNAME_KEY,
        default_config="config_radiation-boxplots.yaml",
    )

    # Prepare CLI (load config, setup logging, etc.)
    cli.prepare()

    # Open Dask cluster if needed
    cli.open_dask_cluster()

    # Retrieve tool-specific configuration
    tool_dict = cli.config_dict["diagnostics"].get(TOOLNAME_KEY, {})

    # Boxplots diagnostic
    if tool_dict and tool_dict.get("run", False):
        cli.logger.info(f"{TOOLNAME_KEY} diagnostic is enabled.")

        diagnostic_name = tool_dict.get("diagnostic_name", TOOLNAME_KEY)
        datasets = cli.config_dict["datasets"]
        references = cli.config_dict.get("references", [])
        variable_groups = tool_dict.get("variables", [])

        for group in variable_groups:
            variables = group.get("vars", [])
            # 'units' is a compute option (unit conversion in Boxplots.run), not a plot option
            units = group.get("units")
            plot_kwargs = {k: v for k, v in group.items() if k not in ("vars", "units")}

            cli.logger.info("Running %s for %s (units: %s) with options %s", TOOLNAME_KEY, variables, units, plot_kwargs)

            fldmeans = []
            for dataset in datasets:
                dataset_args = cli.dataset_args(dataset)

                boxplots = Boxplots(
                    **dataset_args,
                    diagnostic=diagnostic_name,
                    save_netcdf=cli.save_netcdf,
                    outputdir=cli.outputdir,
                    loglevel=cli.loglevel,
                )
                try:
                    boxplots.run(
                        var=variables,
                        units=units,
                        reader_kwargs=dataset.get("reader_kwargs") or {},
                    )
                except NotEnoughDataError:
                    cli.logger.error(
                        "Skipping %s (%s, %s): not enough data", dataset["model"], dataset["exp"], dataset["source"]
                    )
                    continue
                except Exception as e:
                    cli.logger.error(
                        "Unexpected error for %s (%s, %s): %s", dataset["model"], dataset["exp"], dataset["source"], e
                    )
                    continue
                fldmeans.append(boxplots.fldmeans)

            fldmeans_ref = []
            for reference in references:
                reference_args = cli.reference_args(reference)

                boxplots_ref = Boxplots(
                    **reference_args,
                    diagnostic=diagnostic_name,
                    save_netcdf=cli.save_netcdf,
                    outputdir=cli.outputdir,
                    loglevel=cli.loglevel,
                )
                try:
                    boxplots_ref.run(var=variables, units=units, reader_kwargs=reference.get("reader_kwargs") or {})
                except NotEnoughDataError:
                    cli.logger.error(
                        "Skipping reference %s (%s, %s): not enough data",
                        reference["model"],
                        reference["exp"],
                        reference["source"],
                    )
                    continue
                except Exception as e:
                    cli.logger.error(
                        "Unexpected error for reference %s (%s, %s): %s",
                        reference["model"],
                        reference["exp"],
                        reference["source"],
                        e,
                    )
                    continue
                fldmeans_ref.append(boxplots_ref.fldmeans)

            model_exp_list = [f"{entry['model']} ({entry['exp']})" for entry in datasets]
            ref_exp_list = [f"{entry['model']} ({entry['exp']})" for entry in references]
            model_exp_list_unique = list(dict.fromkeys(model_exp_list))
            ref_exp_list_unique = list(dict.fromkeys(ref_exp_list))

            if set(variables) == {"-snlwrf", "snswrf", "slhtf", "ishf"}:
                title = (
                    "Boxplots of Surface Radiation Fluxes for "
                    + ", ".join(model_exp_list_unique)
                    + "\nrelative to "
                    + ", ".join(ref_exp_list_unique)
                )
            elif set(variables) == {"-tnlwrf", "tnswrf"}:
                title = (
                    "Boxplots of TOA Radiation Fluxes for "
                    + ", ".join(model_exp_list_unique)
                    + "\nrelative to "
                    + ", ".join(ref_exp_list_unique)
                )
            else:
                title = None

            if not fldmeans:
                cli.logger.warning("No datasets available for variables %s. Skipping plot.", variables)
                continue

            plot = PlotBoxplots(
                diagnostic=diagnostic_name,
                save_format=cli.save_format,
                dpi=cli.dpi,
                outputdir=cli.outputdir,
                loglevel=cli.loglevel,
            )
            plot.plot_boxplots(data=fldmeans, data_ref=fldmeans_ref, var=variables, title=title, **plot_kwargs)

    cli.close_dask_cluster()

    cli.logger.info("Boxplots diagnostic completed.")


if __name__ == "__main__":
    main()
