"""Lazy imports (PEP 810, Python >= 3.15): ``__lazy_modules__`` in ``aqua.diagnostics``."""

import subprocess
import sys

import pytest

pytestmark = [
    pytest.mark.aqua,
    pytest.mark.diagnostics,
    pytest.mark.skipif(sys.version_info < (3, 15), reason="lazy imports need Python 3.15"),
]

CODE = """
import sys
{statement}
print(sorted({{'aqua.core.reader', 'aqua.diagnostics.base', 'aqua.diagnostics.biases', 'ecmean'}} & set(sys.modules)))
"""


def _loaded(statement):
    code = CODE.format(statement=statement)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()


def test_package_import_is_light():
    """The package, loaded by the ``aqua`` console as a plugin, does not import the tools."""
    assert _loaded("import aqua.diagnostics; aqua.diagnostics.get_install_dirs()") == "[]"


def test_public_names_are_bound_when_used():
    """A tool is imported on first use, without the other ones."""
    assert _loaded("import aqua.diagnostics; aqua.diagnostics.Timeseries") == "['aqua.core.reader', 'aqua.diagnostics.base']"
