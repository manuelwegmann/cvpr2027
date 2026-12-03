"""Shared fixtures for tests/."""

import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)


@pytest.fixture
def tb():
    """The CPU test double of a backbone (tests/_fixtures/tiny_backbone.py)."""
    from _fixtures import tiny_backbone
    return tiny_backbone
