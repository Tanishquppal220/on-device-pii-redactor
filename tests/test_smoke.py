"""Baseline smoke tests for the pii_redactor package."""

import sys

import pii_redactor


def test_package_metadata_and_python_version() -> None:
    assert pii_redactor.__version__ == "0.1.0"
    assert sys.version_info[:2] == (3, 12)
