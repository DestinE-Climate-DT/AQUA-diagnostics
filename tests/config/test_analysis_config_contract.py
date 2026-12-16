"""Contract tests for the analysis orchestration configuration."""

from pathlib import Path

import pytest
from jinja2 import Environment, StrictUndefined
from ruamel.yaml import YAML

from aqua.core.util import load_yaml

pytestmark = [pytest.mark.aqua, pytest.mark.diagnostics]

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTICS_ROOT = REPO_ROOT / "aqua" / "diagnostics"
ANALYSIS_DIR = DIAGNOSTICS_ROOT / "config" / "analysis"
ANALYSIS_CONFIG = ANALYSIS_DIR / "config.aqua-analysis.yaml"
ANALYSIS_CONFIGS = [
    ANALYSIS_CONFIG,
    ANALYSIS_DIR / "config.aqua-analysis-legacy.yaml",
    ANALYSIS_DIR / "config.aqua-analysis-ensemble.yaml",
]
EXPERIMENT_KIND_CONFIG = DIAGNOSTICS_ROOT / "config" / "analysis" / "climatedt-experiment-kind.yaml"
JINJA_COLLECTIONS_DIR = DIAGNOSTICS_ROOT / "config" / "collections" / "jinja"
LEGACY_COLLECTIONS_DIR = DIAGNOSTICS_ROOT / "config" / "collections" / "legacy"


@pytest.fixture(params=ANALYSIS_CONFIGS, ids=lambda path: path.name)
def analysis_config(request):
    return load_yaml(str(request.param))


def _flatten_run_groups(run_groups):
    return [diagnostic_group for run_group in run_groups for diagnostic_group in run_group]


def _as_list(value):
    if isinstance(value, list):
        return value
    return [value]


# Project name of aqua-diagnostics: its entry point name in the aqua.plugins group
PROJECT = "diagnostics"


def _resolve_config_path(path_value):
    """Map ``${AQUA_CONFIG}/<folder>/${AQUA_PROJECT}/<file>`` to the repository, None for other paths."""
    prefix = "${AQUA_CONFIG}/"
    if not isinstance(path_value, str) or not path_value.startswith(prefix):
        return None
    folder, project, relative_path = path_value[len(prefix) :].split("/", 2)
    if project.replace("${AQUA_PROJECT}", PROJECT) != PROJECT:
        return Path(path_value)  # no project level: reported as missing
    return DIAGNOSTICS_ROOT / "config" / folder / relative_path


def test_analysis_config_run_groups_reference_existing_diagnostics(analysis_config):
    """Entries in run groups must exist under diagnostics."""
    cfg = analysis_config
    run_groups = _flatten_run_groups(cfg["run"])
    diagnostics = cfg["diagnostics"]

    missing_groups = sorted(group for group in set(run_groups) if group not in diagnostics)
    assert not missing_groups, f"Run groups reference undefined diagnostics sections: {missing_groups}."


def test_analysis_config_diagnostics_reference_known_cli_entries(analysis_config):
    """Each diagnostic entry must reference a known CLI alias."""
    cfg = analysis_config
    cli_aliases = set(cfg["cli"])

    missing_cli_aliases = []
    for diagnostic_group, diagnostic_entries in cfg["diagnostics"].items():
        for cli_alias in diagnostic_entries:
            if cli_alias not in cli_aliases:
                missing_cli_aliases.append((diagnostic_group, cli_alias))

    assert not missing_cli_aliases, f"Diagnostics reference unknown cli aliases: {missing_cli_aliases}."


def test_analysis_config_cli_paths_exist(analysis_config):
    """CLI aliases must point to existing diagnostic CLI scripts."""
    cfg = analysis_config

    missing_paths = []
    for cli_alias, relative_cli_path in cfg["cli"].items():
        cli_path = DIAGNOSTICS_ROOT / relative_cli_path
        if not cli_path.is_file():
            missing_paths.append((cli_alias, str(relative_cli_path)))

    assert not missing_paths, f"CLI aliases point to missing scripts: {missing_paths}."


def test_analysis_config_collection_files_exist(analysis_config):
    """Collection config references in diagnostics must exist in the project folder."""
    cfg = analysis_config

    missing_collection_files = []
    for diagnostic_group, diagnostic_entries in cfg["diagnostics"].items():
        for cli_alias, options in diagnostic_entries.items():
            config_option = options.get("config")
            if config_option is None:
                continue

            for config_path in _as_list(config_option):
                resolved_path = _resolve_config_path(config_path)
                if resolved_path is not None and not resolved_path.is_file():
                    missing_collection_files.append((diagnostic_group, cli_alias, str(config_path)))

    assert not missing_collection_files, f"Diagnostics reference missing collection config files: {missing_collection_files}."


def test_analysis_config_experiment_kind_exists():
    """The experiment kind file is read from the analysis folder of the project."""
    experiment_kind = load_yaml(str(ANALYSIS_CONFIG))["job"]["experiment_kind"]
    assert _resolve_config_path(experiment_kind) == EXPERIMENT_KIND_CONFIG
    assert EXPERIMENT_KIND_CONFIG.is_file()


def test_analysis_config_with_templates_sets_experiment_kind(analysis_config):
    """Without ``job.experiment_kind`` the ``.j2`` configs are passed to the tools unrendered."""
    templates = [
        config_path
        for diagnostic_entries in analysis_config["diagnostics"].values()
        for options in diagnostic_entries.values()
        for config_path in _as_list(options.get("config"))
        if isinstance(config_path, str) and config_path.endswith(".j2")
    ]
    if templates:
        assert analysis_config["job"].get("experiment_kind"), f"Templates used without experiment_kind: {templates}."


# TODO(aqua-core #2834): this local renderer exists only because the CI-pinned aqua-core (from PyPI)
# does not yet expose load_yaml(strict=...). Once the pinned aqua-core ships #2834, remove this block
# and the jinja2/ruamel imports, and render via the real production function:
#     rendered = load_yaml(str(template), definitions=kind_definitions, strict=True)
# Mirror of aqua-core's strict jinja env (StrictUndefined + trim/lstrip/keep):
_STRICT_JINJA_ENV = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)


# Kind resolution: use the production code from aqua-core when available.
# TODO(aqua-core #3266): drop the fallback mirror once the pinned aqua-core ships resolve_experiment_kind.
try:
    from aqua.core.analysis import resolve_experiment_kind
except ImportError:

    def _deep_merge(base, override):
        """Recursively merge ``override`` on top of ``base`` without modifying the inputs."""
        merged = dict(base)
        for key, value in (override or {}).items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = _deep_merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    def resolve_experiment_kind(kinds, kind):
        """Mirror of ``aqua.core.analysis.resolve_experiment_kind`` for older aqua-core."""
        if kind not in kinds:
            raise KeyError(f"Experiment kind '{kind}' not found.")
        resolved = _deep_merge(kinds["default"], kinds[kind])
        if "kind" in resolved:
            raise ValueError("'kind' is a reserved key in the experiment kind file.")
        resolved["kind"] = kind
        return resolved


def _resolved_experiment_kinds():
    """Resolve every kind of the experiment kind file, as passed to the templates by ``aqua analysis``."""
    experiment_kinds = load_yaml(str(EXPERIMENT_KIND_CONFIG))
    return {name: resolve_experiment_kind(experiment_kinds, name) for name in experiment_kinds}


def _render_template_strict(template_path, definitions):
    """Render a jinja template with StrictUndefined and parse the result as YAML."""
    rendered = _STRICT_JINJA_ENV.from_string(template_path.read_text()).render(definitions)
    return YAML(typ="rt").load(rendered)


def test_jinja_collection_templates_render_with_experiment_kinds():
    """Every jinja collection template must render to a valid config for all experiment kinds.

    Mirrors production (``load_yaml(strict=True)``): a variable missing from the kind raises
    ``UndefinedError``, only logged, which silently skips the collection at runtime. Guards
    render-ability and YAML validity, not the rendered values.
    """
    experiment_kinds = _resolved_experiment_kinds()
    templates = sorted(JINJA_COLLECTIONS_DIR.glob("**/*.j2"))
    assert templates, f"No jinja templates found under {JINJA_COLLECTIONS_DIR}."

    render_failures = []
    for template in templates:
        relative_template = template.relative_to(JINJA_COLLECTIONS_DIR)
        for kind_name, kind_definitions in experiment_kinds.items():
            label = f"{relative_template} [{kind_name}]"
            # Catch broadly: both UndefinedError and YAML parse errors are silent failures at runtime.
            try:
                rendered = _render_template_strict(template, kind_definitions)
            except Exception as error:
                render_failures.append(f"{label}: {type(error).__name__}: {error}")
                continue
            if not isinstance(rendered, dict):
                render_failures.append(f"{label}: rendered to {type(rendered).__name__}, not a mapping")

    assert not render_failures, "Jinja templates failed to render to a valid config:\n" + "\n".join(render_failures)


def _assert_same_keys(resolved, default, label):
    """Recursively check that ``resolved`` has exactly the keys of ``default``."""
    assert resolved.keys() == default.keys(), label
    for key, value in default.items():
        if isinstance(value, dict):
            _assert_same_keys(resolved[key], value, f"{label}.{key}")


def test_experiment_kinds_define_same_keys_as_default():
    """Overrides must not introduce keys unknown to ``default`` (typos would be silently unused)."""
    default = load_yaml(str(EXPERIMENT_KIND_CONFIG))["default"]
    for kind_name, resolved in _resolved_experiment_kinds().items():
        assert resolved.pop("kind") == kind_name
        _assert_same_keys(resolved, default, kind_name)


def test_sea_ice_concentration_reference_per_kind():
    """Storylines use OSI-SAF AMSR, HighResMIP ERA5 (back to 1950), the other kinds OSI-SAF SSMIS."""
    expected_exp = {"storyline": "osi-saf-amsr", "highresmip-hist-cmip6": "era5", "highresmip-hist-cmip7": "era5"}
    for kind_name, resolved in _resolved_experiment_kinds().items():
        for slot in ("seaice_concentration_nh", "seaice_concentration_sh"):
            assert resolved["references"][slot]["exp"] == expected_exp.get(kind_name, "osi-saf-ssmis"), f"{kind_name}.{slot}"


@pytest.mark.parametrize("kind_name", ["highresmip-hist-cmip6", "highresmip-hist-cmip7"])
def test_highresmip_references_cover_1950(kind_name):
    """HighResMIP kinds start in 1950 and replace the satellite-era references with ERA5."""
    resolved = _resolved_experiment_kinds()[kind_name]
    references = resolved["references"]
    satellite_slots = (
        "ocean2d_sst",
        "radiation_toa_radiative",
        "radiation_surface_radiative",
        "seaice_concentration_nh",
        "seaice_concentration_sh",
        "water_cycle_precipitation",
        "climate_metrics_gregory_toa",
        "europe_precipitation",
        "europe_sst",
    )
    for slot in satellite_slots:
        assert references[slot] == resolved["sources"]["era5"], slot
    for block in ("standard", "radiation", "timeseries"):
        dates = resolved["period"][block]
        assert dates["startdate"] == dates["std_startdate"] == "1950-01-01", block


def test_references_point_to_sources():
    """Every reference slot of every kind must be one of the datasets listed in ``sources``."""
    for kind_name, resolved in _resolved_experiment_kinds().items():
        sources = list(resolved["sources"].values())
        for slot, dataset in resolved["references"].items():
            assert dataset in sources, f"{kind_name}.{slot}"


def test_reference_slots_used_by_templates():
    """Every reference slot must be read by at least one template (no stale slots)."""
    template_text = "".join(template.read_text() for template in JINJA_COLLECTIONS_DIR.glob("**/*.j2"))
    default = load_yaml(str(EXPERIMENT_KIND_CONFIG))["default"]
    unused = [slot for slot in default["references"] if f"references.{slot}." not in template_text]
    assert not unused, f"Reference slots not used by any template: {unused}."


@pytest.mark.parametrize("collection", ["radiation_toa", "radiation_surface"])
def test_boxplots_skip_duplicate_reference(collection):
    """Boxplots list the satellite reference only when it differs from the atmosphere one (ERA5)."""
    template = JINJA_COLLECTIONS_DIR / collection / f"config-{collection}-boxplots.j2"
    for kind_name, resolved in _resolved_experiment_kinds().items():
        references = _render_template_strict(template, resolved)["references"]
        expected = 1 if kind_name.startswith("highresmip") else 2
        assert len(references) == expected, kind_name
        assert references[0]["exp"] == "era5", kind_name


@pytest.mark.parametrize(
    "ensemble_template, analysis_template",
    [
        ("atmosphere2d/config-atmosphere2d-berkeley-ensemble.j2", "atmosphere2d/config-atmosphere2d-temperature.j2"),
        ("atmosphere3d/config-atmosphere3d-ensemble.j2", "atmosphere3d/config-atmosphere3d-plev.j2"),
        ("ocean2d/config-ocean2d-ensemble.j2", "ocean2d/config-ocean2d-sst.j2"),
        ("water_cycle/config-water_cycle-ensemble.j2", "water_cycle/config-water_cycle-precipitation.j2"),
    ],
)
def test_ensemble_reference_matches_analysis_reference(ensemble_template, analysis_template):
    """The ensemble finds the reference files by name: a different reference than the analysis would skip it."""
    for kind_name, resolved in _resolved_experiment_kinds().items():
        ensemble_ref = _render_template_strict(JINJA_COLLECTIONS_DIR / ensemble_template, resolved)["references"][0]
        analysis_ref = _render_template_strict(JINJA_COLLECTIONS_DIR / analysis_template, resolved)["references"][0]
        for key in ("catalog", "model", "exp"):
            assert ensemble_ref[key] == analysis_ref[key], f"{ensemble_template} [{kind_name}]: {key}"


def test_legacy_collections_match_default_jinja_rendering():
    """Every jinja template has a legacy file with the same name that is its rendering with the ``default`` kind.

    Legacy files are the explicit version of the default jinja case: if this fails after changing a template
    or the ``default`` kind, regenerate the legacy file by rendering the template with the ``default`` kind.
    """
    default_kind = _resolved_experiment_kinds()["default"]
    mismatches = []
    for template in sorted(JINJA_COLLECTIONS_DIR.glob("**/*.j2")):
        legacy = LEGACY_COLLECTIONS_DIR / template.parent.name / f"{template.stem}.yaml"
        if not legacy.is_file():
            mismatches.append(f"{legacy.relative_to(DIAGNOSTICS_ROOT)}: missing")
            continue
        rendered = _STRICT_JINJA_ENV.from_string(template.read_text()).render(default_kind)
        if YAML(typ="safe").load(legacy.read_text()) != YAML(typ="safe").load(rendered):
            mismatches.append(f"{legacy.relative_to(DIAGNOSTICS_ROOT)}: differs from {template.name} rendered with 'default'")
    assert not mismatches, "Legacy files out of sync with the jinja templates:\n" + "\n".join(mismatches)


def test_output_settings_are_centralised():
    """Every template reads the shared output settings from the kind, only ``outputdir`` is local."""
    output_keys = load_yaml(str(EXPERIMENT_KIND_CONFIG))["default"]["output"]
    assert set(output_keys) == {"rebuild", "save_netcdf", "save_format", "dpi"}
    missing = [
        f"{template.name}: output.{key}"
        for template in sorted(JINJA_COLLECTIONS_DIR.glob("**/*.j2"))
        for key in output_keys
        if f"output.{key}" not in template.read_text()
    ]
    assert not missing, f"Templates not reading the centralised output settings: {missing}"
