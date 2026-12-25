import sys
from pathlib import Path

import pytest

# Tests import shared fakes from each other (``from test_browse_agent import ...``).
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _offline_defaults(monkeypatch, tmp_path):
    """Tests never write run logs into the repo by default."""
    monkeypatch.setenv("BROWSE_RUNS_DIR", str(tmp_path / "runs"))
