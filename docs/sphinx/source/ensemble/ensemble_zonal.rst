.. _ensemble_zonal:

Ensemble Zonal diagnostic
=========================

Description
-----------

The **EnsembleZonal** diagnostic provides tools to compute and visualize ensemble statistics of zonal-mean level-latitude cross-sections:

- Compute ensemble mean and standard deviation for zonal-mean cross-sections.
- Generate contour plots showing ensemble statistics as functions of latitude and depth/level.

Classes
-------

There is one class for the analysis and one for plotting:

* **EnsembleZonal**: computes ensemble mean and standard deviation for zonal-mean level-latitude cross-sections.
  Results are saved as class attributes and as NetCDF files.

* **PlotEnsembleZonal**: provides methods for plotting zonal cross-sections of ensemble mean and standard deviation.

File structure
--------------

* The diagnostic is located in the ``aqua/diagnostics/ensemble`` directory, which contains both the source code and the command-line interface (CLI) scripts.
* Template configuration files are available in the ``aqua/diagnostics/templates/collections/config-ensemble_zonalmean.yaml`` directory.
* Notebooks are available in the ``notebooks/diagnostics/ensemble`` directory and contain examples of how to use the diagnostic.

Input variables and datasets
----------------------------

Before using the diagnostic, input data must be loaded and merged using the ``Reader`` class via
``aqua.diagnostics.ensemble.util.reader_retrieve_and_merge``. The final merged dataset will contain all the requested ensemble members with appropriate metadata.
Alternatively, data can be provided as a list of NetCDF file paths and merged with ``merge_from_data_files``.
The merged dataset must contain all ensemble members concatenated along a dimension named ``ensemble``.

Typical variables used in this diagnostic include:

* ``so`` (sea water practical salinity)

Example: loading and merging a zonal ``Lev-Lat`` ensemble into an ``xarray.Dataset``:

.. code-block:: python

   import glob
   from aqua.diagnostics import merge_from_data_files

   file_list = glob.glob(
       '/path/to/LevLat/*.nc'
   )
   file_list.sort()

   ens_dataset = merge_from_data_files(
       variable='so',
       model_names=['IFS-FESOM', 'IFS-NEMO'],
       data_path_list=file_list,
       loglevel="WARNING",
       ens_dim="ensemble",
   )

Example: loading via the AQUA Reader

.. code-block:: python

   from aqua.diagnostics import reader_retrieve_and_merge

   ens_dataset = reader_retrieve_and_merge(
       variable='so',
       catalog_list=['nextgems4', 'climatedt-phase1'],
       model_list=['IFS-FESOM', 'IFS-NEMO'],
       exp_list=['historical-1990', 'historical-1990'],
       source_list=['aqua-atmglobalmean', 'aqua-atmglobalmean'],
       loglevel="WARNING",
       ens_dim="ensemble",
   )

Basic usage
-----------

The basic usage of this diagnostic is explained with a working example in the notebook.
The basic structure of the analysis is the following:

.. code-block:: python

    from aqua.diagnostics import EnsembleZonal, PlotEnsembleZonal

    zonal_ens = EnsembleZonal(
        var='so',
        dataset=ens_dataset,
    )
    zonal_ens.run()

    ens_zm_plot = PlotEnsembleZonal(
        model_list=['IFS-NEMO', 'IFS-FESOM'],
    )

    # Plot Mean Zonal Map
    ens_zm_plot.plot(
        var='so',
        dataset=zonal_ens.dataset_mean,
        data_name='ensemble_zonal_mean',
        save_format=['png', 'pdf'],
        title='Mean of Ensemble of Zonal-average of so',
        cbar_label='Time-mean sea water practical salinity g kg**-1/year',
    )

    # Plot STD Zonal Map
    ens_zm_plot.plot(
        var='so',
        dataset=zonal_ens.dataset_std,
        data_name='ensemble_zonal_std',
        title='Standard deviation of Ensemble of Zonal-average of so',
        cbar_label='Time-mean sea water practical salinity g kg**-1/year',
    )

.. note::

    If not specified otherwise, plots will be saved using ``SAVE_FORMAT`` (PNG, PDF, and SVG)
    in the current working directory. The plotting function automatically infers the vertical coordinate names.

CLI usage
---------

The diagnostic can be run from the command-line interface (CLI) by running the following command:

.. code-block:: bash

    python -m aqua.diagnostics.ensemble.cli_zonal_ensemble --config <path_to_config_file>

Additionally, the CLI can be run with the following optional arguments:

- ``--config``, ``-c``: Path to the configuration file.
- ``--nworkers``, ``-n``: Number of workers to use for parallel processing.
- ``--cluster``: Cluster to use for parallel processing.
- ``--loglevel``, ``-l``: Logging level. Default is ``WARNING``.
- ``--catalog``: Catalog to use for the analysis.
- ``--model``: Model to analyse.
- ``--exp``: Experiment to analyse.
- ``--source``: Source to analyse.
- ``--outputdir``: Output directory for the plots.
- ``--startdate``: Start date for the analysis.
- ``--enddate``: End date for the analysis.

Output
------

The diagnostic produces the following outputs:

* Contour plot of ensemble mean as a function of latitude and depth/level
* Contour plot of ensemble standard deviation as a function of latitude and depth/level

Plots are saved in PDF, PNG, and SVG format by default (see ``SAVE_FORMAT``). Data outputs are saved as NetCDF files.

Extra attention needs to be paid in case of single model ensemble analysis. In this case, the ``outputdir`` should be the path where the realization data exists. For example, if the realizations are in ``/work/IFS-NEMO/`` as ``r1``, ``r2`` and so on, the ``outputdir`` must be passed as ``/work/IFS-NEMO/ensemble/ensemble/``. Then the ensemble output directory will have an ``ensemble`` directory with all the ensemble output inside it.

Configuration file structure
----------------------------

The configuration file is a YAML file that contains details on the dataset to analyse, the output directory, and the diagnostic settings.

* ``ensemble``: a block (nested in the ``diagnostics`` block) containing options for the Ensemble Zonal diagnostic.
  Variable-specific parameters override the defaults.

    * ``run``: enable/disable the diagnostic.
    * ``diagnostic_name``: name of the diagnostic (e.g., ``EnsembleZonal``).
    * ``variable``: list of variables to analyse.
    * ``region``: region to analyse (e.g., ``atlantic``).
    * ``plot_params``: Nested dictionaries defining aesthetics like ``figure_size``, ``title_mean``, ``title_std``, and ``cbar_label``.

Example Plots
-------------

All plots can be reproduced using the notebooks in the ``notebooks`` directory on LUMI HPC.

.. figure:: figures/avg_so_LevLon_mean.png
    :align: center
    :width: 100%

    Ensemble-Zonal mean for average Time-mean sea water practical salinity.

.. figure:: figures/avg_so_LevLon_STD.png
    :align: center
    :width: 100%

    Ensemble-Zonal standard deviation for average Time-mean sea water practical salinity.

Available demo notebooks
------------------------

Notebooks are stored in the ``notebooks/diagnostics/ensemble`` directory and contain usage examples.

* `ensemble_zonalaverage.ipynb <https://github.com/DestinE-Climate-DT/AQUA-diagnostics/tree/main/notebooks/diagnostics/ensemble/ensemble_zonalaverage.ipynb>`_

Authors and contributors
------------------------

This diagnostic is authored and maintained by Maqsood Mubarak Rajput (`@maqsoodrajput <https://github.com/maqsoodrajput>`_, `maqsoodmubarak.rajput@awi.de <mailto:maqsoodmubarak.rajput@awi.de>`_).
Contributions are welcome — please open an issue or a pull request.
For questions or suggestions, contact the AQUA team or the maintainers.

Atmosphere 3D collection
------------------------

In ``aqua analysis ensemble``, the ``atmosphere3d`` collection reads ``config-atmosphere3d-plev.j2``, the configuration of the biases diagnostic.
Its ``biases`` block has ``vertical: true``, so the ensemble computes the zonal means of its variables instead of maps.
The settings of the ensemble plots are in the ``ensemble_plot`` block:

.. code-block:: yaml

    biases:
      run: true
      diagnostic_name: 'atmosphere3d'
      variables: ['t', 'u', 'v', 'q']
      params:
        default:
          vertical: true
      ensemble_plot:
        default:
          ylim: [100000, 100]
          ylabel: 'Pressure (Pa)'
          cmap: 'RdBu_r'        # ensemble mean
          cmap_std: 'viridis'   # ensemble STD

A ``zonal`` block with the same keys can be used in a configuration file of its own.

The zonal mean of the ``annual_climatology`` output of each realization is computed first, then ``EnsembleZonal`` computes the statistics.
Figures of the ensemble mean and standard deviation are produced and, if the reference is available, of the bias of the ensemble mean.
The bias of the ensemble mean is drawn as the vertical bias of the biases diagnostic (logarithmic pressure axis, ensemble mean as contours, ``vmin_v`` and ``vmax_v`` of its ``plot_params``).

.. figure:: figures/ensemble_zonal_t_bias.png
   :align: center
   :width: 80%

   Difference between the ensemble mean zonal temperature of three IFS-NEMO members and ERA5.
