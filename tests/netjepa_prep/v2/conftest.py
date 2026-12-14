"""Fixtures for the preprocessing-v2 tests."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_harness import make_pipeline  # noqa: E402


@pytest.fixture
def pipeline(tmp_path):
    return make_pipeline(tmp_path)
