.. _ensemble_seaice:

Ensemble Sea Ice diagnostic
===========================

Description
-----------

The sea ice ensemble computes the ensemble mean and standard deviation of the monthly climatologies of sea ice fraction and thickness, for each hemisphere.

Classes
-------

The diagnostic has no dedicated classes: ``EnsembleMaps`` and ``PlotEnsembleMaps`` are used as they are for the statistics, since they preserve the ``month`` dimension.
The differences from the other maps are handled as follows:

* The input files hold one variable per hemisphere, such as ``sea_ice_fraction_arctic``, so each hemisphere is processed on its own.
* The figures show selected months with ``PlotEnsembleMaps.plot_seasonal()`` and its ``dim``, ``panels`` and ``extent`` arguments.
* The reference depends on the method and the hemisphere, so it is set in the configuration of the diagnostic.
* The reference covers one hemisphere only: the difference is computed on the latitudes it shares with the model.

File structure
--------------

* The orchestration is in ``run_seaice_maps`` in ``aqua/diagnostics/ensemble/cli_ensemble.py``.
* An example is available in the ``notebooks/diagnostics/ensemble/ensemble_seaice.ipynb`` notebook.

Input variables and datasets
----------------------------

The input is the ``bias`` output of the sea ice diagnostic.
Its filename contains the source the realization was produced from, which may differ from the ``--source`` given to ``aqua analysis ensemble``, so that part of the filename is matched with a wildcard.

Basic usage
-----------

.. code-block:: python

    from aqua.diagnostics import EnsembleMaps, PlotEnsembleMaps, merge_from_data_files

    variable = 'sea_ice_fraction_arctic'
    dataset = merge_from_data_files(variable=variable, data_path_list=file_list)

    ens = EnsembleMaps(
        var=variable,
        dataset=dataset,
        diagnostic_product='EnsembleSeaIceMaps',
        region='arctic',
    )
    ens.run()

    plot = PlotEnsembleMaps(diagnostic_product='EnsembleSeaIceMaps', region='arctic')
    plot.plot_seasonal(
        var=variable,
        dataset=ens.dataset_mean,
        dim='month',
        panels=[3, 9],
        titles=['March', 'September'],
        proj='nh_polar_stereo',
        extent=[-180, 180, 50, 90],
        figsize=(10, 5),
        data_name='ensemble_mean',
    )

Configuration
-------------

In ``aqua analysis ensemble``, the ``seaice`` collection reads the configurations of the sea ice diagnostic,
``config-seaice-concentration.j2`` (``fraction``) and ``config-seaice-thickness.j2`` (``thickness``), and uses their ``seaice_2d_bias`` block.
As in the sea ice diagnostic, each reference is used for its ``use_for_method`` and for the regions of its ``domain``.
The settings of the ensemble plots are in the ``ensemble_plot`` block, by region (projection and extent) and by method (colour limits):

.. code-block:: yaml

    seaice_2d_bias:
      run: true
      methods: ["fraction"]
      regions: ['arctic', 'antarctic']
      months: [3, 9]
      references:
        - <<: *ref_osi_nh       # domain: "nh"
          use_for_method: "fraction"
        - <<: *ref_osi_sh       # domain: "sh"
          use_for_method: "fraction"
      ensemble_plot:
        arctic:
          projection: 'nh_polar_stereo'
          extent: [-180, 180, 50, 90]
        antarctic:
          projection: 'sh_polar_stereo'
          extent: [-180, 180, -90, -50]
        fraction:
          vmin_ensemble: 0          # ensemble mean
          vmax_ensemble: 1
          vmax_std_ensemble: 0.2    # ensemble STD
          cmap_ensemble: 'Blues_r'
          cmap_std_ensemble: 'viridis'
          cbar_label: 'Sea ice fraction'

Output
------

For each method and hemisphere: NetCDF files with the ensemble mean and standard deviation of all the months, and figures of the mean, the standard deviation and the bias for the selected months.
The bias of the ensemble mean is drawn by the sea ice diagnostic itself (``PlotEnsembleSeaIce``): reference, ensemble mean and their difference for each month,
with its projection and colour scales, so that it compares directly with the bias of each member.

Example plot
------------

.. figure:: figures/ensemble_seaice_fraction_arctic_bias.png
   :align: center
   :width: 100%

   Difference between the ensemble mean sea ice fraction of three IFS-NEMO members and OSI-SAF, in March and September.

Authors and contributors
------------------------

This diagnostic is authored and maintained by Maqsood Mubarak Rajput (`@maqsoodrajput <https://github.com/maqsoodrajput>`_, `maqsoodmubarak.rajput@awi.de <mailto:maqsoodmubarak.rajput@awi.de>`_).
Contributions are welcome — please open an issue or a pull request.
For questions or suggestions, contact the AQUA team or the maintainers.
